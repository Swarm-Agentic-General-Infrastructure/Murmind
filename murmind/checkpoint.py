"""Checkpoints: save everything that decides a world's future, restore it, and fork from it.

A checkpoint holds state, not code. The world is rebuilt by the same code that built it (the same
agents, sensors, extensions, fields, observers and skills, in the same order), and the checkpoint
is then restored into it in place:

    world.save("t600.mckpt")                  # or blob = world.snapshot()
    ...                                       # later, possibly in another process:
    world = build()                           # the same construction code
    world.restore("t600.mckpt")               # tick, GPU state, host state; the run goes on as if never stopped

Running 2T ticks in one go, or T ticks, save, restore in a fresh process and T more, gives bitwise
identical states, metrics and recordings. Forking: restore the same checkpoint several times with
a different seed each (`world.restore(src, seed=s)`, which calls `world.reseed(s)`), for
counterfactual experiments and fast resets in reinforcement learning.

What is saved
- Every GPU array the world owns, found by walking it: the core state (position, velocity,
  heading, desired velocity, skill, parameters, status, neighbor lists, alive, obstacles, the
  device tick counter, spatial grids), the attributes (also those added during the run, e.g. by
  a skill's inputs), the fields (also writable ones, with their grid), the sensors (outputs, valid
  flags, update counters, internal state such as odometry error, gyro bias and radio delay lines),
  the objects and the agents' grips, and the arrays of extensions (e.g. the ecology's demand, the
  regions' membership, delivery counters and the deliveries not yet collected from the device).
- Host state: tick, last sensing tick, skills in use, obstacle switches, events, the seed and
  each sensor's noise seed; the object storage (capacity, grid cell; objects added or removed
  during the run, storage grown); the state of time-varying fields (`update.state_dict`, e.g. the
  Ornstein-Uhlenbeck modes and random generator of `random_resources`); the presets, composite
  skills, learned skills (with their policies and ids) and playbooks registered at run time, in
  registration order (code skills must be registered by the rebuilding code; their names and ids
  are checked).
- Any extension or observer with `state_dict()` / `load_state_dict(d)` (Regions: the collected
  delivery log; Lifecycle: its random generator, birth counts; Cognition: event and wake
  bookkeeping, memory, plans, the skills offered at each agent's latest wake, playbooks read, the
  channel, the decision log's open records and the records it keeps in memory, and requests in
  flight). An extension may also have `load_layout(d)`, called before the arrays are copied in, to
  size arrays it allocates during the run.
- Attached components: murmind objects with state_dict / load_state_dict that an extension or
  observer reaches through its callbacks, lists and dicts, e.g. the SkillLibraries behind
  `Cognition(offer=libs.offer)` and `libs.attach(lifecycle)` (libraries, idle counts, lineage
  evidence, the pool, the generation, its random generator, the operators' state and the transfer
  events not yet recorded), and the SkillTransfer of `Cognition(transfer=...)` (skill uses, send
  times, skills received since the last wake, its random generator); skill messages in transit or
  arrived are part of the channel's state.
- `extra`: user objects whose state matters, name -> numpy Generator or an object with
  state_dict / load_state_dict (e.g. a host-side controller, the random generator a mock model
  draws from, or a SkillLibraries / SkillLibrary that no extension reaches).

Restoring makes the registered presets, composites, learned skills and playbooks those of the checkpoint, in its
order: ones it lacks are registered, ones registered after it are removed (the registry is
global to the process, so this also holds when a process forks one checkpoint several times).

Model requests in flight: a mock gateway is a deterministic simulation, so its queue and the
answers it has computed are saved and the run continues bitwise. A backend in fast mode
(ThreadedBackend, RemoteGateway or FunctionBackend with a latency model) lands each answer at a
declared latency: saving waits until every request in flight has its answer, and the requests,
answers, least latencies and the latency model's random generator are saved, so the run continues
bitwise for a model that answers the same input the same way. A backend paced to wall time cannot
be saved with requests in flight, because when their answers land depends on the server: then
`in_flight="error"` (default) refuses to save, and `in_flight="drop"` forgets them and wakes those
agents again after the restore (the run then differs from an uninterrupted one).

Not saved: recorders and log files (outputs; attach new ones after restoring), compiled kernels
and CUDA graphs (rebuilt), Python callables (prompts, reproduction rules, field updates), wall
clock measurements (backend stall and wall latencies), and host objects that no extension or
observer reaches (pass them in `extra`).

File format (`.mckpt`, a zip): meta.json (format, version, tick, world config, the host state as
JSON with references to arrays) and arrays/<path>.npy (compressed).
"""

from __future__ import annotations

import inspect
import io
import json
import zipfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import warp as wp

FORMAT = "murmind-checkpoint"
VERSION = 2  # 2: objects layout, sensor seeds, playbooks, attached components, fast-mode backends


class CheckpointError(RuntimeError):
    pass


# ---- encoding: JSON with numpy arrays on the side ----------------------------------------------
class _Encoder:
    def __init__(self, arrays: dict):
        self.arrays = arrays

    def __call__(self, x, path: str):
        if isinstance(x, wp.array):
            x = x.numpy()
        if isinstance(x, np.ndarray):
            self.arrays[path] = np.ascontiguousarray(x)
            return {"__array__": path}
        if isinstance(x, np.generic):
            return x.item()
        if isinstance(x, dict):
            if all(isinstance(k, str) for k in x):
                return {k: self(v, f"{path}/{k}") for k, v in x.items()}
            return {"__items__": [[self(k, path), self(v, f"{path}/{i}")] for i, (k, v) in enumerate(x.items())]}
        if isinstance(x, (list, tuple)):
            return [self(v, f"{path}/{i}") for i, v in enumerate(x)]
        if x is None or isinstance(x, (bool, int, float, str)):
            return x
        raise CheckpointError(f"cannot save {type(x).__name__} at {path}")


def _decode(x, arrays):
    if isinstance(x, dict):
        if "__array__" in x:
            return arrays[x["__array__"]]
        if "__items__" in x:
            return {_decode(k, arrays): _decode(v, arrays) for k, v in x["__items__"]}
        return {k: _decode(v, arrays) for k, v in x.items()}
    if isinstance(x, list):
        return [_decode(v, arrays) for v in x]
    return x


def rng_state(rng: np.random.Generator) -> dict:
    return rng.bit_generator.state


def set_rng_state(rng: np.random.Generator, state: dict) -> None:
    rng.bit_generator.state = state


# ---- finding the GPU arrays ---------------------------------------------------------------------
_WORLD_SKIP = ("attr", "fields", "sensors", "_extensions", "_observers", "env", "cfg", "metrics", "_graph_ops")


def _walk(obj, prefix: str, out: dict, seen: tuple, depth: int = 0, skip=()) -> None:
    """Every wp.array reachable from obj through attributes, dicts, lists and murmind objects."""
    if id(obj) in seen[0] or depth > 3:
        return
    seen[0].add(id(obj))
    for k, v in vars(obj).items():
        if k in skip:
            continue
        _visit(v, f"{prefix}/{k}", out, seen, depth)


def _visit(v, path: str, out: dict, seen: tuple, depth: int) -> None:
    if isinstance(v, wp.array):
        if v.ptr is not None and v.ptr not in seen[1]:  # an array shared by several owners is saved once
            seen[1].add(v.ptr)
            out[path] = v
    elif isinstance(v, dict):
        for k, x in v.items():
            if isinstance(k, (str, int)):
                _visit(x, f"{path}/{k}", out, seen, depth)
    elif isinstance(v, (list, tuple)):
        for i, x in enumerate(v):
            _visit(x, f"{path}/{i}", out, seen, depth)
    elif type(v).__module__.startswith("murmind") and hasattr(v, "__dict__") and not isinstance(v, type):
        _walk(v, path, out, seen, depth + 1)


def _stateful(objs) -> list[tuple[str, object]]:
    """Objects with state_dict, keyed by position among them and class name."""
    out = [o for o in objs if hasattr(o, "state_dict") and hasattr(o, "load_state_dict")]
    return [(f"{i}:{type(o).__name__}", o) for i, o in enumerate(out)]


def _components(world) -> list[tuple[str, str, object]]:
    """(group, key, object) for everything with state_dict / load_state_dict whose state is saved: extensions and
    observers, then murmind objects they reach through their callbacks and lists (one level deep, each object once),
    e.g. the SkillLibraries behind Cognition(offer=libs.offer) and libs.attach(lifecycle)."""
    out = [("extensions", k, o) for k, o in _stateful(world._extensions)] + \
          [("observers", k, o) for k, o in _stateful(world._observers)]
    seen = {id(o) for o in [*world._extensions, *world._observers, world]}
    found: list[tuple[str, object]] = []

    def visit(v, path: str, depth: int) -> None:
        if depth > 2 or v is None or isinstance(v, (str, bytes, int, float, bool, np.ndarray, wp.array)):
            return
        if inspect.ismethod(v):
            v = v.__self__
        elif inspect.isfunction(v):
            for name, cell in zip(v.__code__.co_freevars, v.__closure__ or ()):
                try:
                    visit(cell.cell_contents, f"{path}/{name}", depth + 1)
                except ValueError:  # an empty cell
                    pass
            return
        if isinstance(v, (list, tuple)):
            for i, x in enumerate(v):
                visit(x, f"{path}/{i}", depth + 1)
            return
        if isinstance(v, dict):
            for k, x in v.items():
                if isinstance(k, (str, int)):
                    visit(x, f"{path}/{k}", depth + 1)
            return
        if id(v) in seen or not type(v).__module__.startswith("murmind"):
            return
        if hasattr(v, "state_dict") and hasattr(v, "load_state_dict") and not isinstance(v, type):
            seen.add(id(v))
            found.append((path, v))

    for group, objs in (("ext", world._extensions), ("obs", world._observers)):
        for i, o in enumerate(objs):
            for k, v in vars(o).items():
                if k not in ("world", "channel"):  # the channel is part of the cognition state
                    visit(v, f"{group}/{i}:{type(o).__name__}/{k}", 0)
    return out + [("attached", k, o) for k, o in found]


def gpu_arrays(world) -> dict[str, wp.array]:
    """path -> array for every GPU array the world, its attributes, fields, sensors and extensions own."""
    out: dict[str, wp.array] = {}
    seen = (set(), set())  # objects visited, array addresses saved
    for name, a in world.attr.items():
        _visit(a, f"attr/{name}", out, seen, 0)
    for name, f in world.fields.items():
        _visit(f.data, f"field/{name}", out, seen, 0)
    _walk(world, "world", out, seen, skip=_WORLD_SKIP)
    for name, s in world.sensors.items():
        _walk(s, f"sensor/{name}", out, seen, skip=("world",))
    for i, ext in enumerate(world._extensions):
        _walk(ext, f"ext/{i}:{type(ext).__name__}", out, seen)
    return out


def _call(fn, **opts):
    params = inspect.signature(fn).parameters
    return fn(**{k: v for k, v in opts.items() if k in params})


# ---- saving -----------------------------------------------------------------------------------
def state(world, extra: dict | None = None, in_flight: str = "error") -> tuple[dict, dict[str, np.ndarray]]:
    """(meta, arrays) describing everything that decides the world's future."""
    from murmind import skillkit

    if in_flight not in ("error", "drop"):
        raise ValueError("in_flight must be 'error' or 'drop'")
    world.sync()
    arrays: dict[str, np.ndarray] = {}
    enc = _Encoder(arrays)
    gpu = {}
    for path, a in gpu_arrays(world).items():
        arrays["gpu/" + path] = a.numpy()
        gpu[path] = {"shape": list(a.shape), "dtype": getattr(a.dtype, "__name__", str(a.dtype))}
    host = {
        "tick": world.tick, "last_sense_tick": world.last_sense_tick, "seed": world.cfg.seed,
        "skills_in_use": [int(s) for s in world.skills_in_use], "events": enc(world.events, "host/events"),
        "env_active": enc(np.asarray(world.env.active), "host/env_active"), "res_scale": world.res_scale,
        "fields": {}, "extensions": {}, "observers": {}, "extra": {},
    }
    for name, f in world.fields.items():
        d = {"origin": list(map(float, f.grid.origin)), "cell": float(f.grid.cell), "shape": list(f.grid.shape)}
        if f.update is not None and hasattr(f.update, "state_dict"):
            d["update"] = enc(f.update.state_dict(), f"host/field/{name}")
        host["fields"][name] = d
    if world.objects is not None:
        host["objects"] = {**world.objects.layout(), "config": asdict(world.objects.cfg)}
    host["sensor_seeds"] = {name: int(s.seed) for name, s in world.sensors.items()}
    opts = {"in_flight": in_flight}
    host["attached"] = {}
    for group, key, o in _components(world):
        host[group][key] = enc(_call(o.state_dict, **opts), f"host/{group[:3]}/{key}")
    for name, o in (extra or {}).items():
        s = rng_state(o) if isinstance(o, np.random.Generator) else o.state_dict()
        host["extra"][name] = enc(s, f"host/extra/{name}")
    skills = []
    for name, s in skillkit.REGISTRY.items():
        if isinstance(s, skillkit.Composite) or s.base is not None:
            skills.append({"name": name, "kind": s.kind, "def": enc(skillkit.to_dict(name), f"host/skill/{name}")})
        elif s.learned is not None:
            skills.append({"name": name, "kind": "learned", "id": s.id, "def": enc(skillkit.to_dict(name), f"host/skill/{name}")})
        else:
            skills.append({"name": name, "kind": "code", "id": s.id})
    for name in skillkit.PLAYBOOKS:
        skills.append({"name": name, "kind": "playbook", "def": enc(skillkit.to_dict(name), f"host/playbook/{name}")})
    meta = {"format": FORMAT, "version": VERSION, "n_agents": world.n, "tick": world.tick, "time": world.time,
            "world": asdict(world.cfg), "gpu": gpu, "host": host, "skills": skills}
    return meta, arrays


def _npy(a: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, a, allow_pickle=False)
    return buf.getvalue()


def _write(meta: dict, arrays: dict, f) -> None:
    with zipfile.ZipFile(f, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        zf.writestr("meta.json", json.dumps(meta, default=float))
        for k, a in arrays.items():
            zf.writestr(f"arrays/{k}.npy", _npy(a))


def save(world, path: str | Path, extra: dict | None = None, in_flight: str = "error") -> None:
    meta, arrays = state(world, extra, in_flight)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        _write(meta, arrays, f)
    tmp.replace(path)


def snapshot(world, extra: dict | None = None, in_flight: str = "error") -> bytes:
    buf = io.BytesIO()
    _write(*state(world, extra, in_flight), buf)
    return buf.getvalue()


def read(src) -> tuple[dict, dict[str, np.ndarray]]:
    """(meta, arrays) of a checkpoint file, bytes, or an in-memory (meta, arrays) pair."""
    if isinstance(src, tuple):
        return src
    f = io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else open(src, "rb")
    with f, zipfile.ZipFile(f) as zf:
        meta = json.loads(zf.read("meta.json"))
        if meta.get("format") != FORMAT:
            raise CheckpointError("not a Murmind checkpoint")
        if meta["version"] > VERSION:
            raise CheckpointError(f"checkpoint version {meta['version']} is newer than this reader ({VERSION})")
        arrays = {}
        for n in zf.namelist():
            if n.startswith("arrays/") and n.endswith(".npy"):
                arrays[n[len("arrays/"):-len(".npy")]] = np.load(io.BytesIO(zf.read(n)), allow_pickle=False)
    return meta, arrays


# ---- restoring --------------------------------------------------------------------------------
def _set_path(world, path: str, a: np.ndarray, old: wp.array) -> None:
    """Replace a world-level array whose shape changed (e.g. parameter rows widened by a new skill)."""
    kind, _, name = path.partition("/")
    if kind != "world" or "/" in name:
        raise CheckpointError(f"{path}: shape {tuple(old.shape)} in this world, {a.shape} in the checkpoint")
    setattr(world, name, wp.array(a, dtype=old.dtype, device=old.device))


def restore(world, src, extra: dict | None = None, strict: bool = True, seed: int | None = None) -> dict:
    """Restore a checkpoint (path, bytes or (meta, arrays)) into a world built the same way; returns its meta."""
    from murmind import skillkit

    meta, arrays = read(src)
    if meta["n_agents"] != world.n:
        raise CheckpointError(f"checkpoint has {meta['n_agents']} agents, this world {world.n}")
    host = meta["host"]
    world.sync()
    _restore_skills(meta, arrays)
    # objects: storage capacity and grid as when saved (objects added during the run, storage grown)
    ob = host.get("objects")
    if ob is not None:
        if world.objects is None:
            from murmind import manipulation  # noqa: F401  (registers the manipulation skills)
            from murmind.objects import ObjectConfig, Objects

            world.objects = Objects(world, ObjectConfig(**ob["config"]))
        world.objects.load_layout(ob)
    elif world.objects is not None and not any(k.startswith("world/objects/") for k in meta["gpu"]):
        world.objects = None  # objects added after the checkpoint was taken
    comps = {(g, k): o for g, k, o in _components(world)}
    for group in ("extensions", "observers", "attached"):  # arrays an extension sizes at run time
        for key, d in host.get(group, {}).items():
            o = comps.get((group, key))
            if o is not None and hasattr(o, "load_layout"):
                o.load_layout(_decode(d, arrays))
    # obstacles first: the repulsion field may change shape
    active = np.asarray(_decode(host["env_active"], arrays), bool)
    if world.n_boxes and not np.array_equal(active, world.env.active):
        world.env.active[:] = active
        world._build_repulsion()
    for name, d in host["fields"].items():
        f = world.fields.get(name)
        if f is None:
            if strict:
                raise CheckpointError(f"field {name!r} is not in this world")
            continue
        if list(f.grid.shape) != d["shape"] or list(map(float, f.grid.origin)) != d["origin"] or float(f.grid.cell) != d["cell"]:
            from murmind.fields import FieldGrid

            f.replace(FieldGrid(tuple(d["origin"]), d["cell"], tuple(d["shape"])), arrays[f"gpu/field/{name}"])
    # attributes added during the run (e.g. bound by a skill's inputs when it first ran)
    for path, g in meta["gpu"].items():
        kind, _, name = path.partition("/")
        if kind == "attr" and "/" not in name and name not in world.attr:
            try:
                world.add_attribute(name)
            except KeyError:  # not registered: added with an explicit type
                world.add_attribute(name, getattr(wp, g["dtype"]), shape=tuple(g["shape"][1:]))
    # GPU arrays, copied in place (CUDA graphs that use them stay valid)
    cur = gpu_arrays(world)
    saved = set(meta["gpu"])
    if strict and (saved != set(cur)):
        raise CheckpointError(f"this world is built differently: missing here {sorted(saved - set(cur))}, "
                              f"not in the checkpoint {sorted(set(cur) - saved)}")
    for path in saved & set(cur):
        a, dst = arrays["gpu/" + path], cur[path]
        if tuple(dst.shape) + tuple(getattr(dst.dtype, "_shape_", ())) != a.shape:
            _set_path(world, path, a, dst)
        else:
            dst.assign(a)
    world.tick = int(host["tick"])
    world.last_sense_tick = int(host["last_sense_tick"])
    world.skills_in_use = list(host["skills_in_use"])
    world.events[:] = _decode(host["events"], arrays)
    world.res_scale = host["res_scale"]
    world.cfg.seed = host["seed"]
    world._tick_dev_value = None  # the device tick is reloaded before the next graph launch
    for name, s in world.sensors.items():
        s._cache.clear()
        if name in host.get("sensor_seeds", {}):
            s.seed = int(host["sensor_seeds"][name])
    for name, d in host["fields"].items():
        f = world.fields.get(name)
        if f is not None and "update" in d:
            f.update.load_state_dict(_decode(d["update"], arrays))
    for group in ("extensions", "observers", "attached"):
        for key, d in host.get(group, {}).items():
            o = comps.get((group, key))
            if o is None:
                if strict:
                    raise CheckpointError(f"{'attached component' if group == 'attached' else group[:-1]} {key} "
                                          "is not in this world")
                continue
            o.load_state_dict(_decode(d, arrays))
    for name, d in host["extra"].items():
        o = (extra or {}).get(name)
        if o is None:
            if strict:
                raise CheckpointError(f"the checkpoint has extra state {name!r}; pass it in `extra`")
            continue
        (set_rng_state(o, _decode(d, arrays)) if isinstance(o, np.random.Generator) else o.load_state_dict(_decode(d, arrays)))
    world.sync()
    if seed is not None:
        world.reseed(seed)
    return meta


def _restore_skills(meta: dict, arrays: dict) -> None:
    """Make the registered presets, composites and playbooks those of the checkpoint, in its order: missing or changed
    ones are registered, ones registered since are removed. Code skills must already be registered with the same ids."""
    from murmind import skillkit

    saved = meta["skills"]
    names = {s["name"] for s in saved}
    for s in saved:
        if s["kind"] == "code":
            cur = skillkit.REGISTRY.get(s["name"])
            if cur is None or getattr(cur, "id", None) != s["id"]:
                raise CheckpointError(f"code skill {s['name']!r} (id {s['id']}) is not registered with that id; "
                                      "register the same skills in the same order before restoring")
    if meta["version"] >= 2:  # version 1 did not save playbooks: keep the registry's extra entries then
        for name in reversed(list(skillkit.PLAYBOOKS)):
            if name not in names:
                skillkit.unregister(name)
        for name in reversed(list(skillkit.REGISTRY)):
            s = skillkit.REGISTRY[name]
            if name not in names and (isinstance(s, skillkit.Composite) or s.base is not None or s.learned is not None):
                skillkit.unregister(name, force=True)
    defs = [(s, _decode(s["def"], arrays)) for s in saved if s["kind"] != "code"]
    for s, d in skillkit.dependency_order(defs, key=lambda x: x[1]):
        name = s["name"]
        if (name not in skillkit.REGISTRY and name not in skillkit.PLAYBOOKS) or skillkit.to_dict(name) != d:
            if name in skillkit.PLAYBOOKS:
                skillkit.unregister(name)
            if s["kind"] == "learned":
                from murmind import learned

                cur = skillkit.REGISTRY.get(name)
                if cur is not None and cur.id != s["id"]:
                    skillkit.unregister(name, force=True)
                learned.from_dict(d, id=s["id"])
                continue
            skillkit.from_dict(d)
    # registration order is the order models are offered skills in
    order = [s["name"] for s in saved if s["kind"] != "playbook"]
    for reg, keys in ((skillkit.REGISTRY, order), (skillkit.PLAYBOOKS, [s["name"] for s in saved if s["kind"] == "playbook"])):
        if [k for k in reg if k in set(keys)] != [k for k in keys if k in reg]:
            items = dict(reg)
            first = [k for k in keys if k in items]
            rest = [k for k in items if k not in set(keys)]
            reg.clear()
            reg.update({k: items[k] for k in first + rest})


def fork(build, src, seeds, extra=None):
    """Worlds started from the same checkpoint with different seeds: `build()` makes a fresh world each time."""
    for s in seeds:
        w = build()
        restore(w, src, extra, seed=s)
        yield w


# ---- cognitive layer --------------------------------------------------------------------------
# Cognition, its local channel, its decision log and mock gateways keep their state on the host;
# requests in flight are tickets shared by several of them, saved once in a table.
_COG_ARRAYS = ("ctrl", "ev_kind", "last_wake", "assign_tick", "reported", "deadline", "next_on_timeout", "count_at_wake",
               "retries", "hb", "max_speed")
_COG_DICTS = ("ev_info", "errors", "refs", "stats")


def _call_dict(c) -> dict:
    from murmind.cognition import _Step

    d = {"skill": c.skill, "args": c.args, "timeout": c.timeout, "on_timeout": getattr(c, "on_timeout", None),
         "step": isinstance(c, _Step)}
    for k in ("units", "call", "block"):  # steps of nested composites, the composite call a logged step belongs to, a gene's block
        if getattr(c, k, None) is not None:
            d[k] = c.__dict__[k]
    return d


def _call_obj(d: dict):
    from murmind.agents import SkillCall
    from murmind.cognition import _Step

    c = _Step(d["skill"], d["args"], d["timeout"], d["on_timeout"]) if d["step"] else SkillCall(d["skill"], d["args"], d["timeout"])
    if d.get("units"):
        c.units = tuple(tuple(u) for u in d["units"])
    if d.get("call") is not None:
        c.call = d["call"]
    if d.get("block") is not None:
        c.block = d["block"]
    return c


class _Tickets:
    def __init__(self):
        self.index: dict[int, int] = {}
        self.rows: list = []

    def ref(self, t) -> int | None:
        if t is None:
            return None
        if id(t) not in self.index:
            self.index[id(t)] = len(self.rows)
            self.rows.append(t)
        return self.index[id(t)]

    def dump(self) -> list[dict]:
        out = []
        for t in self.rows:
            d = {"request": asdict(t.request), "done": t.done, "text": t.text, "output_tokens": t.output_tokens,
                 "latency": t.latency, "finish_time": t.finish_time, "source": t.source}
            for k in ("bound", "wall_latency", "logprobs", "cached_tokens"):  # fast mode: least latency, the server's wall time
                if getattr(t, k, None) is not None:
                    d[k] = getattr(t, k)
            out.append(d)
        return out

    @staticmethod
    def load(rows: list[dict]) -> list:
        from murmind.inference import Request, Ticket

        out = []
        for d in rows:
            t = Ticket(Request(**d["request"]))
            t.done, t.text, t.output_tokens = d["done"], d["text"], d["output_tokens"]
            t.latency, t.finish_time, t.source = d["latency"], d["finish_time"], d["source"]
            for k in ("bound", "wall_latency", "logprobs", "cached_tokens"):
                if k in d:
                    setattr(t, k, d[k])
            out.append(t)
        return out


def _saveable(g) -> bool:
    from murmind.inference import Gateway

    return isinstance(g, Gateway)


def _fast(g) -> bool:
    """A backend in fast mode (murmind.inference.ThreadedBackend with a latency model): its requests in flight are
    saved once their answers are in, since an answer lands at a declared latency, not when the server returns it."""
    from murmind.inference import ThreadedBackend

    return isinstance(g, ThreadedBackend) and g.latency is not None


def _wait_answers(g) -> None:
    """Fast mode: wait until every request in flight has its answer (the run would wait for it before it lands)."""
    for t in list(g.waiting):
        f = getattr(t, "future", None)
        if f is not None:
            f.result()


def cognition_state(cog, in_flight: str = "error") -> dict:
    tk = _Tickets()
    gws = [g for g in cog._backends if _saveable(g)]
    fast = [g for g in cog._backends if _fast(g)]
    for g in fast:
        _wait_answers(g)
    held = {id(t) for g in gws for t in [*g.queue, *g.in_flight]} | {id(t) for g in fast for t in g.waiting}
    pending, dropped = {}, []
    for a, (p, ev, refs, prompt) in cog.pending.items():
        t = p.ticket
        if not (t.done or id(t) in held):
            if in_flight == "error":
                raise CheckpointError(f"agent {a} waits for a model answer from a backend whose requests cannot be saved "
                                      "(save when none are in flight, or with in_flight='drop')")
            dropped.append(int(a))
            continue
        pending[a] = {"ticket": tk.ref(t), "event": [int(ev.kind), ev.time, ev.info], "refs": refs, "prompt": prompt}
    d = {k: getattr(cog, k) for k in _COG_ARRAYS + _COG_DICTS}
    d["calls"] = cog.calls
    d.update({
        "n_controllers": len(cog.controllers), "pending": pending, "dropped": dropped,
        "current": {a: [s, list(p)] for a, (s, p) in cog.current.items()},
        "updates": {a: [s, list(p)] for a, (s, p) in cog._updates.items()},
        "plans": {a: [[_call_dict(c), r] for c, r in v] for a, v in cog.plans.items()},
        "memory": {a: m for a, m in enumerate(cog.memory) if m},
        "gateways": [{"index": i, "queue": [tk.ref(t) for t in g.queue], "in_flight": [tk.ref(t) for t in g.in_flight],
                      "free_at": g.free_at, "stats": asdict(g.stats)} for i, g in enumerate(cog._backends) if _saveable(g)],
        "offered": {a: [list(x), list(y)] for a, (x, y) in cog.offered.items()},
    })
    if fast:
        d["fast"] = []
        for i, g in enumerate(cog._backends):
            if _fast(g):
                with g.lock:
                    arrived = {id(t) for t in g.arrived}
                lat = g.latency
                d["fast"].append({"index": i, "waiting": [tk.ref(t) for t in g.waiting],
                                  "arrived": [tk.ref(t) for t in g.waiting if id(t) in arrived], "stats": asdict(g.stats),
                                  "latency": lat.state_dict() if hasattr(lat, "state_dict") else None})
    for k in ("s_status", "s_count", "s_alive"):  # s_alive: who was alive at the last check (deaths since are buried)
        if hasattr(cog, k):
            d[k] = getattr(cog, k)
    if getattr(cog, "offered_playbooks", None) or getattr(cog, "read", None):
        d["playbooks"] = {"offered": cog.offered_playbooks, "read": cog.read}
    if cog.units or cog.cut or cog.skipped:  # nested composite steps of running plans
        d["units"] = {"held": {a: [[u, *v] for u, v in h.items()] for a, h in cog.units.items()}, "cut": cog.cut,
                      "skipped": cog.skipped}
    if getattr(cog, "genes", None) is not None and (cog.genes.stack or cog.genes.cond.keys):  # genes running (murmind.genes)
        d["genes"] = cog.genes.save_state()
    ch = cog.channel
    if ch is not None:
        if not hasattr(ch, "state_dict"):
            raise CheckpointError(f"the channel {type(ch).__name__} has no state_dict / load_state_dict")
        d["channel"] = ch.state_dict()
    log = cog.log
    if log is not None and hasattr(log, "open_id"):
        live = {id(t) for t in tk.rows} | held
        d["log"] = {"next_id": log.next_id, "seen_models": [list(k) for k in log.seen_models],
                    **{k: getattr(log, k) for k in ("open_id", "open_step", "open_tick", "open_t0", "open_deadline", "seen_tick")},
                    "open_start": log.open_start, "open_runs": {a: list(v) for a, v in log.open_runs.items()},
                    "plan": {a: [rid, step, [[_call_dict(c), comp] for c, comp in calls]] for a, (rid, step, calls) in log.plan.items()},
                    "woke": {a: [obs, tk.ref(t) if t is not None and (t.done or id(t) in live) else None]
                             for a, (obs, t) in log.woke.items()}}
        if getattr(log, "born", None):
            d["log"]["born"] = log.born
        if getattr(log, "woke_playbooks", None):
            d["log"]["woke_playbooks"] = {a: [list(x), list(y)] for a, (x, y) in log.woke_playbooks.items()}
        if log.rows is not None:  # records kept in memory are state (e.g. SkillLibraries.observe reads them)
            d["log"]["rows"] = log.rows
    d["tickets"] = tk.dump()
    return d


def load_cognition_state(cog, d: dict) -> None:
    import time
    from concurrent.futures import Future

    from murmind.agents import Event, EventKind
    from murmind.inference import GatewayStats, PendingDecision

    if d["n_controllers"] != len(cog.controllers):
        raise CheckpointError(f"checkpoint has {d['n_controllers']} controllers, this Cognition {len(cog.controllers)}")
    tickets = _Tickets.load(d["tickets"])
    for k in _COG_ARRAYS:
        setattr(cog, k, np.array(d[k], dtype=getattr(cog, k).dtype))
    for k in _COG_DICTS:
        setattr(cog, k, d[k])
    if "calls" in d:
        cog.calls = np.array(d["calls"], dtype=np.int64)
    cog.ids = np.nonzero(cog.ctrl >= 0)[0]
    cog.current = {int(a): (int(s), list(p)) for a, (s, p) in d["current"].items()}
    cog._updates = {int(a): (int(s), list(p)) for a, (s, p) in d["updates"].items()}
    cog.plans = {int(a): [(_call_obj(c), r) for c, r in v] for a, v in d["plans"].items()}
    cog.memory = [{} for _ in range(cog.world.n)]
    for a, m in d["memory"].items():
        cog.memory[int(a)] = m
    for k in ("s_status", "s_count", "s_alive"):
        if k in d:
            setattr(cog, k, np.array(d[k]))
        elif hasattr(cog, k):
            delattr(cog, k)
    pb = d.get("playbooks") or {}
    cog.offered_playbooks = {int(a): list(v) for a, v in pb.get("offered", {}).items()}
    cog.read = {int(a): dict(v) for a, v in pb.get("read", {}).items()}
    if d.get("genes") is not None:
        from murmind.genes import Runner

        cog.genes = Runner(cog)
        cog.genes.load_state(d["genes"])
    un = d.get("units") or {}
    cog.units = {int(a): {int(u): [float(t), on] for u, t, on in h} for a, h in un.get("held", {}).items()}
    cog.cut = {int(a): int(u) for a, u in un.get("cut", {}).items()}
    cog.skipped = {int(a): int(k) for a, k in un.get("skipped", {}).items()}
    if "offered" in d:
        cog.offered = {int(a): (list(x), list(y)) for a, (x, y) in d["offered"].items()}
    cog._full = None
    cog.pending = {}
    for a, p in d["pending"].items():
        a = int(a)
        kind, t, info = p["event"]
        parse = cog.controllers[cog.ctrl[a]].parse
        cog.pending[a] = (PendingDecision(tickets[p["ticket"]], parse), Event(EventKind(kind), t, info), p["refs"], p["prompt"])
    if d["dropped"]:
        cog._raise(np.array(d["dropped"], int), EventKind.START, {"reason": "restored"})
    for gd in d["gateways"]:
        g = cog._backends[gd["index"]]
        g.queue = [tickets[i] for i in gd["queue"]]
        g.in_flight = [tickets[i] for i in gd["in_flight"]]
        g.free_at = np.array(gd["free_at"], float)
        g.stats = GatewayStats(**gd["stats"])
    for fd in d.get("fast", []):
        g = cog._backends[fd["index"]]
        now = time.perf_counter()
        for k in fd["waiting"]:
            t = tickets[k]
            f = Future()
            f.set_result(None)
            t.future, t.wall_submit = f, now
        g.waiting = [tickets[k] for k in fd["waiting"]]
        g.arrived = [tickets[k] for k in fd["arrived"]]
        g.futures = []
        g.stats = GatewayStats(**fd["stats"])
        if fd["latency"] is not None and hasattr(getattr(g, "latency", None), "load_state_dict"):
            g.latency.load_state_dict(fd["latency"])
    ch = cog.channel
    if ch is not None and "channel" in d:
        ch.load_state_dict(d["channel"])
    log = cog.log
    if log is not None and "log" in d:
        L = d["log"]
        log.next_id = L["next_id"]
        log.seen_models = {tuple(k) for k in L["seen_models"]}
        for k in ("open_id", "open_step", "open_tick", "open_t0", "open_deadline", "seen_tick"):
            setattr(log, k, np.array(L[k], dtype=getattr(log, k).dtype))
        log.open_start = {int(a): v for a, v in L["open_start"].items()}
        log.open_runs = {int(a): tuple(v) for a, v in L["open_runs"].items()}
        log.plan = {int(a): (rid, step, [(_call_obj(c), comp) for c, comp in calls]) for a, (rid, step, calls) in L["plan"].items()}
        log.woke = {int(a): (obs, tickets[t] if t is not None else None) for a, (obs, t) in L["woke"].items()}
        log.woke_playbooks = {int(a): (x, y) for a, (x, y) in L.get("woke_playbooks", {}).items()}
        log.born = {int(a): float(t) for a, t in L.get("born", {}).items()}
        if "rows" in L and log.rows is not None:
            log.rows[:] = L["rows"]
