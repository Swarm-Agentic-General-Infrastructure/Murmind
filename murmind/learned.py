"""Learned skills: a trained policy as a skill executor.

A learned skill is a registered skill like any other (skillkit): it has declared parameters, a tool
description, an id and a kernel, and rules, RL policies and model controllers call it by name. What
it does each skill period is computed by a trained policy from the agent's own local observation:

    policy = Policy.init(["neighbors:4", "self:nbr_count", "self:vel_body"], world, hidden=(16,))
    ...                                                       # train it, e.g. in murmind.rl.SwarmEnv
    learned_skill("gather", policy, params={"speed": Param(0.1, "max_speed", 0.5, "speed"),
                                            "count": Param(1, 8, 3, "int")},
                  scale="$speed", termination=[{"when": "self:nbr_count", "op": ">=", "value": "$count"}],
                  description="Move toward nearby robots until you see at least `count` of them.")

Policy: a small multilayer perceptron, observation -> (forward, left) in [-1, 1] (tanh outputs).
The observation is normalized with the policy's mean and std, hidden layers use tanh or relu.
The skill drives with (forward, left) * scale in the body frame, its length clipped to scale;
`scale` is a number (m/s) or "$<param>". A policy is saved as one JSON file (Policy.save / load:
observation keys and widths, layer sizes, weights as base64 float32), and it is stored inline in
skill libraries (skillkit.save_library) and checkpoints, so both are self-contained.

Observation features (`Features`), per agent, concatenated in the order given. All are local: the
agent's own state in its body frame, its neighbor list, what its sensors report and the fields
where it is. The same Warp code computes them for training (Features.read, murmind.rl) and inside
the skill's kernel, so a policy sees at run time what it saw in training.

    "self:vel_body"        own velocity in the body frame (forward, left)                         2
    "self:speed"           own speed                                                              1
    "self:nbr_count"       number of neighbors in the neighbor list                               1
    "neighbors:<k>"        the k nearest neighbors' positions relative to the agent, body frame,  2k
                           nearest first, zeros where there are fewer
    "objects:<k>:<range>"  the k nearest objects whose centers are within range: relative         3k
                           position in the body frame and 1 (zeros where there are fewer)
    "field:<name>"         the scalar field's value where the agent is                            1
    "field_grad:<name>"    its gradient in the body frame (value per meter)                       2
    "sensor:<s>.<out>"     a sensor output of the agent (or .valid)                               its width
    "attr:<name>"          an agent attribute (scalar or a row of floats or ints)                 its width
    "param:<name>"         a parameter of the learned skill (e.g. a target the caller sets)        1

Termination: conditions on scalar features (a width-1 feature, or "key[j]" for entry j), checked
every skill period: {"when": key, "op": one of >= > <= < == !=, "value": number or "$param",
"status": "done" (default) or "failed"}. The skill reports DONE or FAILED when a condition holds
(failed ones win); otherwise RUNNING, until its caller moves on (e.g. a model call's timeout).

Executors. "warp" (default): the policy runs inside the skill's kernel, one thread per agent, with
the weights as a device array; all agents running the skill are evaluated in that one launch, which
is part of the world's CUDA graph. "batch": a BatchController evaluates all agents running the skill
in one call between skill periods (`BatchExecutor`, an observer of the world): any object with
`act(obs_batch, mask) -> actions` (N, 2) in [-1, 1], e.g. the Policy itself (numpy) or a PyTorch
module wrapped for it. Its actions are applied in the next skill period (one period of inference
latency) and kept in the world attribute "policy_act_<skill>", so checkpoints carry them.

Training: observe the policy's features in murmind.rl.SwarmEnv (`obs=[policy.features(params)]`),
drive with action "velocity" and `policy.forward(obs) * scale`, and register the skill when
training is done. A SwarmEnv reset restores its start checkpoint, and a checkpoint holds the
registered learned skills with their weights, so a skill registered before the environment was made
returns to the weights it had then at every reset. `Policy.set_weights` changes a registered
skill's weights in place for worlds that are running it.
"""

from __future__ import annotations

import base64
import hashlib
import json
import linecache
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import warp as wp

from murmind import skillkit
from murmind.fields import FieldView, field_gradient, field_sample
from murmind.skillkit import DONE, FAILED, RUNNING, Param, SkillContext, SkillError

FORMAT = "murmind-mlp"
ACTIVATIONS = ("tanh", "relu")
OPS = (">=", ">", "<=", "<", "==", "!=")
EXECUTORS = ("warp", "batch")
_SIMPLE = {"self:vel_body": 2, "self:speed": 1, "self:nbr_count": 1}


# ---- observation features -------------------------------------------------------------------------
def feature_kind(key: str) -> str:
    """The kind of an observation feature key; SkillError for keys outside the local vocabulary."""
    if key in _SIMPLE:
        return key
    kind, _, arg = key.partition(":")
    if kind == "neighbors" and arg.isdigit() and int(arg) > 0:
        return kind
    if kind == "objects":
        k, _, r = arg.partition(":")
        try:
            ok = k.isdigit() and int(k) > 0 and math.isfinite(float(r)) and float(r) > 0
        except ValueError:
            ok = False
        if ok:
            return kind
        raise SkillError(f"{key!r}: use objects:<k>:<range>, e.g. objects:3:5.0")
    if kind in ("field", "field_grad", "attr", "param") and arg:
        return kind
    if kind == "sensor" and "." in arg:
        return kind
    raise SkillError(f"unknown observation feature {key!r}; features: self:vel_body, self:speed, self:nbr_count, "
                     "neighbors:<k>, objects:<k>:<range>, field:<name>, field_grad:<name>, sensor:<s>.<out>, attr:<name>, "
                     "param:<name>")


def _array_of(world, key: str):
    kind, _, arg = key.partition(":")
    if kind == "sensor":
        return skillkit._sensor(world, arg)
    if arg not in world.attr:
        raise KeyError(f"no attribute {arg!r} on this world")
    return world.attr[arg]


def _dtype_name(dt) -> str:
    if dt in (wp.float32, float):
        return "float"
    if dt in (wp.int32, int):
        return "int"
    raise SkillError(f"observation arrays must hold floats or ints, not {getattr(dt, '__name__', dt)}")


def resolve(keys: list, world) -> tuple[list[int], dict]:
    """Widths of the features and the array types of sensor and attribute features ({key: [dtype, ndim]})."""
    widths, types = [], {}
    for key in keys:
        kind = feature_kind(key)
        if kind in _SIMPLE:
            widths.append(_SIMPLE[kind])
        elif kind == "neighbors":
            widths.append(2 * int(key.split(":")[1]))
        elif kind == "objects":
            widths.append(3 * int(key.split(":")[1]))
        elif kind == "field_grad":
            widths.append(2)
        elif kind in ("field", "param"):
            widths.append(1)
        else:
            a = _array_of(world, key)
            if a.ndim not in (1, 2):
                raise SkillError(f"{key!r}: only (N,) and (N, k) arrays can be observed")
            types[key] = [_dtype_name(a.dtype), a.ndim]
            widths.append(1 if a.ndim == 1 else int(a.shape[1]))
    return widths, types


class Features:
    """Local observation features (see the module docstring) compiled to Warp: `read(world, ids)` -> (len(ids), D)."""

    def __init__(self, keys: list, params: dict | None = None, widths: list | None = None, types: dict | None = None):
        self.keys = list(keys)
        for k in self.keys:
            if feature_kind(k) == "objects":
                from murmind import manipulation  # noqa: F401  (registers the "objects" input)
        self.params = dict(params or {})  # name -> Param, in the skill's declaration order
        for k in self.keys:
            if feature_kind(k) == "param" and k.split(":", 1)[1] not in self.params:
                raise SkillError(f"{k!r}: the skill declares no parameter {k.split(':', 1)[1]!r}")
        self.widths, self.types = widths, dict(types or {})
        self._kernel = None
        self._pv = None  # default parameter values for read()

    def bind(self, world) -> Features:
        if self.widths is None:
            self.widths, self.types = resolve(self.keys, world)
        return self

    @property
    def dim(self) -> int:
        return int(sum(self.widths))

    def offset(self, key: str) -> tuple[int, int]:
        """(offset, width) of a feature, or of one entry of it with "key[j]"."""
        m = re.fullmatch(r"(.+)\[(\d+)\]", key)
        base, j = (m.group(1), int(m.group(2))) if m else (key, None)
        if base not in self.keys:
            raise SkillError(f"{key!r} is not one of the observation features")
        k = self.keys.index(base)
        o = int(sum(self.widths[:k]))
        if j is None:
            return o, self.widths[k]
        if j >= self.widths[k]:
            raise SkillError(f"{key!r}: the feature has {self.widths[k]} entries")
        return o + j, 1

    def inputs(self) -> list[str]:
        """The skill inputs the features need ("field:<name>", "sensor:...", "attr:...", "objects")."""
        out = []
        for k in self.keys:
            kind, _, arg = k.partition(":")
            x = {"field": f"field:{arg}", "field_grad": f"field:{arg}", "sensor": k, "attr": k,
                 "objects": "objects"}.get(kind)
            if x is not None and x not in out:
                out.append(x)
        return out

    def input_type(self, x: str):
        if x.startswith("field:"):
            return FieldView
        if x == "objects":
            from murmind.objects import ObjectsView

            return ObjectsView
        dt, nd = self.types[x]
        t = float if dt == "float" else int
        return wp.array(dtype=t) if nd == 1 else wp.array2d(dtype=t)

    def source(self, fname: str) -> tuple[str, dict]:
        """Warp source of `fname(i, ctx, [pv,] in0, ...) -> vector(D)` and its namespace."""
        D, ins = self.dim, self.inputs()
        ns = {"wp": wp, "SkillContext": SkillContext, "field_sample": field_sample, "field_gradient": field_gradient,
              f"V{D}": wp.types.vector(length=D, dtype=float)}
        P = len(self.params)
        sig = "i: int, ctx: SkillContext"
        if P:
            ns[f"V{P}"] = wp.types.vector(length=P, dtype=float)
            sig += f", pv: V{P}"
        for n, x in enumerate(ins):
            ns[f"T{n}"] = self.input_type(x)
            sig += f", in{n}: T{n}"
        L = [f"def {fname}({sig}):", f"    x = V{D}()", "    h = ctx.heading[i]", "    p = ctx.pos[i]",
             "    v = ctx.vel[i]"]
        o = 0
        pnames = list(self.params)
        for f, (key, w) in enumerate(zip(self.keys, self.widths)):
            kind, _, arg = key.partition(":")
            if key == "self:vel_body":
                L += [f"    x[{o}] = v[0] * h[0] + v[1] * h[1]", f"    x[{o + 1}] = -v[0] * h[1] + v[1] * h[0]"]
            elif key == "self:speed":
                L += [f"    x[{o}] = wp.sqrt(v[0] * v[0] + v[1] * v[1])"]
            elif key == "self:nbr_count":
                L += [f"    x[{o}] = float(ctx.nbr_count[i])"]
            elif kind == "neighbors":
                L += [f"    for m in range({w // 2}):",
                      "        if m < ctx.nbr_count[i] and m < ctx.capacity:",
                      "            d = ctx.pos[ctx.nbr[i * ctx.capacity + m]] - p",
                      f"            x[{o} + 2 * m] = d[0] * h[0] + d[1] * h[1]",
                      f"            x[{o} + 2 * m + 1] = -d[0] * h[1] + d[1] * h[0]"]
            elif kind == "objects":
                k, r = int(arg.split(":")[0]), float(arg.split(":")[1])
                n = ins.index("objects")
                ns[f"VD{k}"], ns[f"VI{k}"] = wp.types.vector(length=k, dtype=float), wp.types.vector(length=k, dtype=int)
                L += [f"    bd{f} = VD{k}()", f"    bj{f} = VI{k}()",
                      f"    for s in range({k}):", f"        bd{f}[s] = {r!r}", f"        bj{f}[s] = -1",
                      f"    for j in range(in{n}.n):",
                      f"        if in{n}.alive[j] != 0:",
                      f"            dj = wp.length(in{n}.pos[j] - p)",
                      f"            if dj < bd{f}[{k - 1}]:",
                      f"                q{f} = int({k - 1})",
                      f"                while q{f} > 0 and bd{f}[q{f} - 1] > dj:",
                      f"                    bd{f}[q{f}] = bd{f}[q{f} - 1]",
                      f"                    bj{f}[q{f}] = bj{f}[q{f} - 1]",
                      f"                    q{f} -= 1",
                      f"                bd{f}[q{f}] = dj",
                      f"                bj{f}[q{f}] = j",
                      f"    for s in range({k}):",
                      f"        if bj{f}[s] >= 0:",
                      f"            d = in{n}.pos[bj{f}[s]] - p",
                      f"            x[{o} + 3 * s] = d[0] * h[0] + d[1] * h[1]",
                      f"            x[{o} + 3 * s + 1] = -d[0] * h[1] + d[1] * h[0]",
                      f"            x[{o} + 3 * s + 2] = 1.0"]
            elif kind == "field":
                L += [f"    x[{o}] = field_sample(in{ins.index('field:' + arg)}, p)"]
            elif kind == "field_grad":
                L += [f"    g{f} = field_gradient(in{ins.index('field:' + arg)}, p)",
                      f"    x[{o}] = g{f}[0] * h[0] + g{f}[1] * h[1]", f"    x[{o + 1}] = -g{f}[0] * h[1] + g{f}[1] * h[0]"]
            elif kind == "param":
                L += [f"    x[{o}] = pv[{pnames.index(arg)}]"]
            else:  # sensor, attr
                n = ins.index(key)
                if self.types[key][1] == 1:
                    L += [f"    x[{o}] = float(in{n}[i])"]
                else:
                    L += [f"    for c in range({w}):", f"        x[{o} + c] = float(in{n}[i, c])"]
            o += w
        L += ["    return x", ""]
        return "\n".join(L), ns

    def param_vector(self, row_expr) -> str:
        """Source building the parameter vector from a row accessor, e.g. 'params[i, {c}]' or 'p.{name}'."""
        P = len(self.params)
        return f"V{P}(" + ", ".join("float(" + row_expr.format(c=c, name=k) + ")" for c, k in enumerate(self.params)) + ")"

    def kernel(self):
        """The standalone kernel: out[t] = features of agent ids[t], parameters from params[ids[t]]."""
        if self._kernel is not None:
            return self._kernel
        D = self.dim
        name = "obs_" + hashlib.sha1(json.dumps([self.keys, self.widths, self.types, list(self.params)]).encode()).hexdigest()[:12]
        src, ns = self.source(f"{name}_fn")
        ins = self.inputs()
        sig = "".join(f", in{n}: T{n}" for n in range(len(ins)))
        args = ", pv" if self.params else ""
        args += "".join(f", in{n}" for n in range(len(ins)))
        src += (f"def {name}(ctx: SkillContext, ids: wp.array(dtype=int), params: wp.array2d(dtype=float), "
                f"out: wp.array2d(dtype=float){sig}):\n"
                "    t = wp.tid()\n    i = ids[t]\n"
                + (f"    pv = {self.param_vector('params[t, {c}]')}\n" if self.params else "")
                + f"    x = {name}_fn(i, ctx{args})\n"
                f"    for c in range({D}):\n        out[t, c] = x[c]\n")
        _exec(src, ns, f"<murmind features {name}>")
        ns[f"{name}_fn"] = wp.func(ns[f"{name}_fn"])
        self._kernel = wp.kernel(ns[name], enable_backward=False, module="unique")
        return self._kernel

    def default_params(self) -> np.ndarray:
        return np.array([skillkit._default(p) for p in self.params.values()], np.float32)

    def read(self, world, ids=None, params=None) -> np.ndarray:
        """Features of agents `ids` (default all), (len(ids), D). `params`: parameter values for "param:" features,
        (len(ids), P) or (P,), default the declared defaults."""
        self.bind(world)
        ids = np.arange(world.n) if ids is None else np.asarray(ids)
        m, d = len(ids), world.cfg.device
        P = max(1, len(self.params))
        pv = np.zeros((m, P), np.float32)
        if self.params:
            pv[:] = self.default_params() if params is None else np.asarray(params, np.float32)
        out = wp.zeros((m, max(1, self.dim)), dtype=float, device=d)
        if m == 0:
            return out.numpy()[:, : self.dim]
        ins = [skillkit.INPUTS[x.partition(":")[0]].bind(world, x.partition(":")[2]) for x in self.inputs()]
        wp.launch(self.kernel(), dim=m, inputs=[_context(world), wp.array(ids.astype(np.int32), dtype=int, device=d),
                                                  wp.array(pv, dtype=float, device=d), out, *ins], device=d)
        return out.numpy()[:, : self.dim]


def _context(world):
    c = world.cfg
    ctx = SkillContext()
    ctx.pos, ctx.vel, ctx.heading = world.pos, world.vel, world.heading
    ctx.nbr, ctx.nbr_dist, ctx.nbr_count, ctx.capacity = world.nbr, world.nbr_dist, world.nbr_count, c.neighbor_capacity
    ctx.half_size, ctx.seed, ctx.tick, ctx.dt = c.half_size, 0, world._tick_zero, 1.0 / c.skill_hz
    return ctx


def _exec(src: str, ns: dict, filename: str) -> None:
    linecache.cache[filename] = (len(src), None, src.splitlines(True), filename)  # Warp reads the source back
    exec(compile(src, filename, "exec"), ns)


# ---- policy -------------------------------------------------------------------------------------------
@dataclass
class Policy:
    """A multilayer perceptron from local features to (forward, left) in [-1, 1]. `flat` holds, in this order, the
    observation mean, 1 / std, then per layer its weights (out, in) row-major and its biases; it is also the
    device layout the kernel reads."""

    obs: list
    widths: list
    dims: list  # [D, hidden..., 2]
    flat: np.ndarray
    types: dict = field(default_factory=dict)
    activation: str = "tanh"
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.flat = np.ascontiguousarray(self.flat, np.float32)
        if self.activation not in ACTIVATIONS:
            raise SkillError(f"activation must be one of {ACTIVATIONS}")
        if self.dims[0] != sum(self.widths) or self.dims[-1] != 2:
            raise SkillError(f"layer sizes {self.dims} do not fit {sum(self.widths)} observations and 2 outputs")
        if len(self.flat) != self.size(self.dims):
            raise SkillError(f"{len(self.flat)} weights; layers {self.dims} need {self.size(self.dims)}")
        self._dev: dict = {}

    @staticmethod
    def size(dims) -> int:
        return 2 * dims[0] + sum(a * b + b for a, b in zip(dims[:-1], dims[1:]))

    @classmethod
    def init(cls, obs: list, world=None, hidden=(16,), seed: int = 0, widths=None, types=None, activation="tanh",
             mean=None, std=None) -> Policy:
        """A randomly initialized policy (scaled Gaussian weights, zero biases, last layer small). Feature widths come
        from `world` (for sensor and attribute features) or `widths`/`types`."""
        if widths is None:
            widths, types = resolve(obs, world)
        dims = [int(sum(widths)), *map(int, hidden), 2]
        rng = np.random.default_rng(seed)
        D = dims[0]
        parts = [np.zeros(D) if mean is None else np.asarray(mean, float),
                 np.ones(D) if std is None else 1.0 / np.maximum(np.asarray(std, float), 1e-6)]
        for k, (a, b) in enumerate(zip(dims[:-1], dims[1:])):
            g = (0.1 if k == len(dims) - 2 else 1.0) / np.sqrt(a)
            parts += [rng.normal(0, g, (b, a)).ravel(), np.zeros(b)]
        return cls(list(obs), list(widths), dims, np.concatenate(parts), dict(types or {}), activation)

    # weights of the layers only (what training changes), as one vector
    @property
    def n_weights(self) -> int:
        return len(self.flat) - 2 * self.dims[0]

    def weights(self) -> np.ndarray:
        return self.flat[2 * self.dims[0]:].copy()

    def with_weights(self, w) -> Policy:
        flat = self.flat.copy()
        flat[2 * self.dims[0]:] = np.asarray(w, np.float32)
        return Policy(self.obs, self.widths, self.dims, flat, self.types, self.activation, dict(self.meta))

    def set_weights(self, w) -> None:
        """Change the weights in place (also on the devices, so running worlds use them from the next period)."""
        self.flat[2 * self.dims[0]:] = np.asarray(w, np.float32)
        for a in self._dev.values():
            a.assign(self.flat)

    def layers(self) -> list:
        D, out, o = self.dims[0], [], 2 * self.dims[0]
        for a, b in zip(self.dims[:-1], self.dims[1:]):
            W = self.flat[o: o + a * b].reshape(b, a)
            o += a * b
            out.append((W, self.flat[o: o + b]))
            o += b
        return out

    def forward(self, obs) -> np.ndarray:
        """(N, D) observations -> (N, 2) actions in [-1, 1] (numpy, float32)."""
        D = self.dims[0]
        x = (np.asarray(obs, np.float32).reshape(-1, D) - self.flat[:D]) * self.flat[D: 2 * D]
        L = self.layers()
        for k, (W, b) in enumerate(L):
            x = x @ W.T + b
            x = np.tanh(x) if (k == len(L) - 1 or self.activation == "tanh") else np.maximum(x, 0.0)
        return x.astype(np.float32)

    def act(self, obs_batch, mask=None) -> np.ndarray:
        """BatchController: actions for every row, zeros where `mask` is False."""
        a = self.forward(obs_batch)
        if mask is not None:
            a[~np.asarray(mask, bool)] = 0.0
        return a

    def device_array(self, device) -> wp.array:
        key = str(wp.get_device(device))
        if key not in self._dev:
            self._dev[key] = wp.array(self.flat, dtype=float, device=device)
        return self._dev[key]

    def features(self, params: dict | None = None) -> Features:
        return Features(self.obs, params, self.widths, self.types)

    # ---- files ---------------------------------------------------------------------------------------
    def to_dict(self) -> dict:
        return {"format": FORMAT, "version": 1, "obs": list(self.obs), "widths": [int(w) for w in self.widths],
                "types": {k: list(v) for k, v in self.types.items()}, "dims": [int(d) for d in self.dims],
                "activation": self.activation, "meta": self.meta,
                "weights": base64.b64encode(self.flat.astype("<f4").tobytes()).decode("ascii")}

    @classmethod
    def from_dict(cls, d: dict) -> Policy:
        if d.get("format") != FORMAT:
            raise SkillError(f"not a policy ({FORMAT}) definition")
        flat = np.frombuffer(base64.b64decode(d["weights"]), dtype="<f4").astype(np.float32)
        return cls(list(d["obs"]), list(d["widths"]), list(d["dims"]), flat, dict(d.get("types") or {}),
                   d.get("activation", "tanh"), dict(d.get("meta") or {}))

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(self.to_dict()) + "\n")

    @classmethod
    def load(cls, path) -> Policy:
        return cls.from_dict(json.loads(Path(path).read_text()))

    def digest(self) -> str:
        return hashlib.sha1(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()


# ---- the skill ----------------------------------------------------------------------------------------
@dataclass
class Learned:
    """What makes a registered skill learned (SkillSpec.learned)."""

    policy: Policy
    scale: float | str = 1.0
    termination: list = field(default_factory=list)
    executor: str = "warp"
    features: Features | None = None

    def to_dict(self) -> dict:
        return {"policy": self.policy.to_dict(), "scale": self.scale, "termination": [dict(t) for t in self.termination],
                "executor": self.executor}


def _skill_inputs(name: str, feats: Features, executor: str) -> list:
    return feats.inputs() + ([f"policy:{name}"] if executor == "warp" else [f"policy_act:{name}"])


def check_definition(policy: Policy, params: dict, scale, termination, executor) -> list[str]:
    """Errors of a learned skill's definition (empty if fine)."""
    errors = []
    try:
        feats = policy.features(params)
    except SkillError as e:
        return [str(e)]
    if executor not in EXECUTORS:
        errors.append(f"executor must be one of {EXECUTORS}")
    if not np.all(np.isfinite(policy.flat)):
        errors.append("the policy has weights that are not finite")
    for k, p in params.items():
        if not skillkit._ident(k):
            errors.append(f"parameter name {k!r} must be an identifier")
        if p.kind in ("neighbor", "object"):
            errors.append(f"parameter '{k}': a learned skill takes numbers only")
    if isinstance(scale, str):
        if not (scale.startswith("$") and scale[1:] in params):
            errors.append(f"scale {scale!r} must be a number or $<parameter>")
    elif not (isinstance(scale, (int, float)) and math.isfinite(scale) and scale > 0):
        errors.append("scale must be a positive number or $<parameter>")
    for n, t in enumerate(termination or []):
        if not isinstance(t, dict) or set(t) - {"when", "op", "value", "status"}:
            errors.append(f"termination {n}: keys are when, op, value, status")
            continue
        try:
            _, w = feats.offset(t.get("when", ""))
            if w != 1:
                errors.append(f"termination {n}: {t['when']!r} has {w} entries; name one with [j]")
        except SkillError as e:
            errors.append(f"termination {n}: {e}")
        if t.get("op", ">=") not in OPS:
            errors.append(f"termination {n}: op must be one of {', '.join(OPS)}")
        v = t.get("value")
        if isinstance(v, str):
            if not (v.startswith("$") and v[1:] in params):
                errors.append(f"termination {n}: value {v!r} must be a number or $<parameter>")
        elif not (isinstance(v, (int, float)) and math.isfinite(v)):
            errors.append(f"termination {n}: value must be a number or $<parameter>")
        if t.get("status", "done") not in ("done", "failed"):
            errors.append(f"termination {n}: status must be 'done' or 'failed'")
    return errors


def _skill_source(name: str, L: Learned, feats: Features) -> tuple[str, dict]:
    pol, D = L.policy, feats.dim
    src, ns = feats.source(f"obs_{name}")
    ns.update({"RUNNING": RUNNING, "DONE": DONE, "FAILED": FAILED})
    ins = _skill_inputs(name, feats, L.executor)
    P = len(feats.params)
    sig = "i: int, ctx: SkillContext" + (", p: Params" if P else "") + "".join(f", in{n}" for n in range(len(ins)))
    pvar = lambda v: f"pv[{list(feats.params).index(v[1:])}]" if isinstance(v, str) else repr(float(v))  # noqa: E731
    body = [f"def learned_{name}({sig}):"]
    if P:
        body.append(f"    pv = {feats.param_vector('p.{name}')}")
    args = (", pv" if P else "") + "".join(f", in{n}" for n in range(len(ins) - 1))
    body += [f"    x = obs_{name}(i, ctx{args})", "    st = RUNNING"]
    for t in [t for t in L.termination if t.get("status", "done") == "done"] + \
             [t for t in L.termination if t.get("status", "done") == "failed"]:
        o, _ = feats.offset(t["when"])
        body += [f"    if x[{o}] {t.get('op', '>=')} {pvar(t['value'])}:",
                 f"        st = {'DONE' if t.get('status', 'done') == 'done' else 'FAILED'}"]
    w = f"in{len(ins) - 1}"
    if L.executor == "warp":
        body += [f"    y = V{D}()", f"    for c in range({D}):", f"        y[c] = (x[c] - {w}[c]) * {w}[{D} + c]"]
        prev, o = "y", 2 * D
        for k, (a, b) in enumerate(zip(pol.dims[:-1], pol.dims[1:])):
            ns.setdefault(f"V{b}", wp.types.vector(length=b, dtype=float))
            act = "wp.tanh(acc)" if (k == len(pol.dims) - 2 or pol.activation == "tanh") else "wp.max(acc, 0.0)"
            body += [f"    z{k} = V{b}()", f"    for r in range({b}):", f"        acc = {w}[{o + a * b} + r]",
                     f"        for c in range({a}):", f"            acc += {w}[{o} + r * {a} + c] * {prev}[c]",
                     f"        z{k}[r] = {act}"]
            prev, o = f"z{k}", o + a * b + b
        body += [f"    a0 = {prev}[0]", f"    a1 = {prev}[1]"]
    else:
        body += [f"    a0 = {w}[i, 0]", f"    a1 = {w}[i, 1]"]
    body += [f"    s = {pvar(L.scale)}", "    h = ctx.heading[i]",
             "    out = (h * a0 + wp.vec3(-h[1], h[0], 0.0) * a1) * s",
             "    n = wp.length(out)", "    if n > s:", "        out = out * (s / n)", "    return out, st", ""]
    return src + "\n".join(body), ns


LEARNED: dict[str, Learned] = {}


def learned_skill(name: str, policy: Policy | str | Path, params: dict | None = None, description: str = "",
                  scale: float | str = 1.0, termination: list | None = None, executor: str = "warp",
                  tool: str | None | bool = True, id: int | None = None, meta: dict | None = None):
    """Register a trained policy as a skill (see the module docstring); returns its SkillSpec (kind "learned")."""
    pol = Policy.load(policy) if isinstance(policy, (str, Path)) else policy
    ps = {k: skillkit._param(v) if not isinstance(v, dict) else Param(**v) for k, v in (params or {}).items()}
    errors = check_definition(pol, ps, scale, termination or [], executor)
    if errors:
        raise SkillError(f"learned skill '{name}': " + "; ".join(errors))
    feats = pol.features(ps)
    L = Learned(pol, scale, [dict(t) for t in termination or []], executor, feats)
    src, ns = _skill_source(name, L, feats)
    ins = _skill_inputs(name, feats, executor)
    ns["Params"] = None
    _exec(src, ns, f"<murmind learned {name}>")
    ns[f"obs_{name}"] = wp.func(ns[f"obs_{name}"])
    fn = ns[f"learned_{name}"]
    # annotate the inputs whose type the skill function declares (sensor and attribute arrays)
    for n, x in enumerate(ins):
        if skillkit.INPUTS[x.partition(":")[0]].type is None:
            fn.__annotations__[f"in{n}"] = feats.input_type(x)
    spec = skillkit.skill(name, ps, ins, description, tool, id, meta, learned=L)(fn)
    LEARNED[name] = L
    return spec


def from_dict(d: dict, id: int | None = None):
    """Register a learned skill from skillkit.to_dict()'s form."""
    return learned_skill(d["name"], Policy.from_dict(d["policy"]), {k: Param(**v) for k, v in (d.get("params") or {}).items()},
                         d.get("description", ""), d.get("scale", 1.0), d.get("termination") or [], d.get("executor", "warp"),
                         d.get("tool", True) if d.get("tool") != d["name"] else True, id, d.get("meta") or {})


def _policy_input(world, name: str):
    return LEARNED[name].policy.device_array(world.cfg.device)


def _act_attr(name: str) -> str:
    return f"policy_act_{name}"


def _policy_act(world, name: str):
    a = _act_attr(name)
    return world.attr[a] if a in world.attr else world.add_attribute(a, float, 0.0, shape=(2,), record=False,
                                                                     description=f"actions of the batch executor of {name}")


skillkit.register_input("policy", wp.array(dtype=float), _policy_input, "the weights of a learned skill's policy")
skillkit.register_input("policy_act", wp.array2d(dtype=float), _policy_act,
                        "the actions a BatchExecutor set for a learned skill, (N, 2)")


# ---- batch executor ----------------------------------------------------------------------------------
class BatchExecutor:
    """Evaluates the agents running a learned skill (executor "batch") in one call per skill period:
    `controller.act(obs, mask)` with obs (N, D) for every agent and mask the agents running it (and alive);
    returns (N, 2) actions in [-1, 1], applied in the next skill period. Attach it to the world
    (`world.attach(BatchExecutor(world, "gather"))`); the default controller is the skill's own policy."""

    def __init__(self, world, skill: str, controller: Any = None):
        spec = skillkit.get(skill)
        if getattr(spec, "learned", None) is None or spec.learned.executor != "batch":
            raise SkillError(f"'{skill}' is not a learned skill with the batch executor")
        self.world, self.spec, self.L = world, spec, spec.learned
        self.controller = controller if controller is not None else self.L.policy
        self.every = world.ticks_per_skill
        self.act_array = _policy_act(world, spec.name)
        self.calls = 0

    def on_tick(self, world) -> None:
        if world.tick % self.every:
            return
        mask = (world.skill.numpy() == self.spec.id) & (world.alive.numpy() != 0)
        if not mask.any():
            return
        ids = np.nonzero(mask)[0]
        feats = self.L.features.bind(world)
        P = len(feats.params)
        pv = world.params.numpy()[ids, :P] if P else None
        obs = np.zeros((world.n, feats.dim), np.float32)
        obs[ids] = feats.read(world, ids, pv)
        a = self.controller.act(obs, mask)
        a = a.detach().cpu().numpy() if hasattr(a, "detach") else np.asarray(a, np.float32)
        cur = self.act_array.numpy()
        cur[ids] = np.clip(a[ids], -1.0, 1.0)
        self.act_array.assign(cur)
        self.calls += 1
