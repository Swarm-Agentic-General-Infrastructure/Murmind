"""Recording: stream the swarm state to disk during a run, and read it back.

A recording is the single source of truth for everything that happens after a run: replay,
analysis, and export to standard formats (OpenUSD for Isaac Sim / Omniverse, Rerun for
debugging). The simulation never renders; it only records.

File layout (`.mrec`, an uncompressed zip so it can be appended to while the run is going):

    meta.json                 format, version, world config, field table, written at open
    static/<name>.npy         per-agent constants: radius, mass, type_id, sense_radius, k_nearest
    frames/<chunk>/<field>.npy  K consecutive frames, field arrays shaped (K, N, ...)
    frames/<chunk>/time.npy     (K,) simulated time of each frame
    maps/<field>/<k>.npy      optional snapshots of world fields (resources, ...), every m-th frame
    index.json                frame count and chunk table, written at close

If a run dies before `close()`, the reader rebuilds the index from the chunks on disk.

Besides the built-in fields below, any agent attribute of the world (World.add_attribute) can be
recorded by its name; the attributes with `record=True` are recorded unless `fields` is given.
World fields (murmind.fields) are recorded as snapshots with `maps=("resource",)`, every
`map_every`-th frame, for heat maps in murmind.viz; `Recording.map_at(name, t)` reads them back.

A world with objects (murmind.objects) also records OBJECT_FIELDS, arrays over the object slots
(M = the capacity when the recording starts, "n_objects" in meta.json), in the same chunks.
A world with regions (murmind.regions) records them in meta.json ("regions": name, disc or box,
delivery mode) and per frame the objects delivered to each so far ("region_count", (R,)).
"""

from __future__ import annotations

import io
import json
import zipfile
from dataclasses import asdict
from pathlib import Path

import numpy as np

FORMAT = "murmind-recording"
VERSION = 1

# name -> (dtype on disk, trailing shape). Positions keep full precision, the rest is halved.
FIELDS = {
    "pos": (np.float32, (2,)),
    "vel": (np.float16, (2,)),
    "yaw": (np.float16, ()),
    "skill": (np.int8, ()),
    "status": (np.int8, ()),
    "alive": (np.int8, ()),
    "energy": (np.float16, ()),
    "params": (np.float16, (8,)),  # per-agent skill parameters, e.g. the evolving traits
}
OBJECT_FIELDS = {
    "obj_pos": (np.float32, (2,)),
    "obj_angle": (np.float16, ()),  # wrapped to [-pi, pi]
    "obj_alive": (np.int8, ()),
    "obj_holders": (np.int8, ()),  # agents holding it
    "obj_shape": (np.int8, ()),  # 0 disc, 1 box
    "obj_size": (np.float16, (2,)),  # disc: (radius, radius); box: half extents
    "obj_type": (np.int16, ()),
}
REGION_FIELDS = {"region_count": (np.int32, ())}  # per region: objects delivered so far
DEFAULT_FIELDS = ("pos", "vel", "yaw", "skill", "status")  # plus the attributes with record=True
STATIC = ("radius", "mass", "type_id", "sense_radius", "k_nearest")


def _is_regions(ext) -> bool:
    return type(ext).__name__ == "Regions" and type(ext).__module__ == "murmind.regions"


def _npy_bytes(a: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, a, allow_pickle=False)
    return buf.getvalue()


def _npy_load(zf: zipfile.ZipFile, name: str) -> np.ndarray:
    with zf.open(name) as f:
        return np.load(io.BytesIO(f.read()), allow_pickle=False)


class Recorder:
    """Captures the world state every `1/fps` simulated seconds while attached to a World.

        rec = Recorder(world, "run.mrec", fps=25)
        world.step(...)          # frames are captured inside step()
        rec.close()
    """

    def __init__(self, world, path: str | Path, fps: float = 25.0, fields=None,
                 chunk_frames: int = 64, info: dict | None = None, extra: dict | None = None,
                 maps=(), map_every: int = 1, objects: bool = True, regions: bool = True):
        """fields: built-in fields and attribute names; default DEFAULT_FIELDS and the attributes with record=True.
        extra: additional per-agent fields, name -> (callable returning an (N, ...) array, dtype).
        maps: names of world fields to snapshot (float16) every `map_every` frames.
        objects: record the world's objects, if it has any (add them, or reserve their capacity, before recording).
        regions: record the world's regions (murmind.regions), if it uses them, and their delivery counts."""
        attrs = getattr(world, "attr", {})
        if fields is None:
            fields = DEFAULT_FIELDS + tuple(k for k in attrs if attrs.specs[k].record and k not in DEFAULT_FIELDS)
        unknown = set(fields) - FIELDS.keys() - set(attrs)
        assert not unknown, f"unknown fields {unknown}; available {list(FIELDS) + list(attrs)}"
        self.world = world
        self.path = Path(path)
        self.extra = dict(extra or {})
        obj = getattr(world, "objects", None) if objects else None
        self.n_objects = obj.n if obj is not None else 0
        self.regions = next((e for e in getattr(world, "_extensions", ()) if _is_regions(e)), None) if regions else None
        self.fields = tuple(fields) + tuple(self.extra) + (tuple(OBJECT_FIELDS) if obj is not None else ()) + \
            (tuple(REGION_FIELDS) if self.regions is not None else ())
        self.every = max(1, round(world.cfg.physics_hz / fps))
        self.fps = world.cfg.physics_hz / self.every
        self.chunk_frames = chunk_frames
        self._buf: dict[str, list[np.ndarray]] = {f: [] for f in self.fields}
        self._times: list[float] = []
        self._chunks: list[dict] = []
        self.n_frames = 0
        wf = getattr(world, "fields", {})
        unknown = set(maps) - set(wf)
        assert not unknown, f"unknown world fields {unknown}; available {list(wf)}"
        self.maps, self.map_every = tuple(maps), max(1, int(map_every))
        self._map_times: dict[str, list[float]] = {m: [] for m in self.maps}

        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._zf = zipfile.ZipFile(self.path, "w", zipfile.ZIP_STORED, allowZip64=True)
        cfg = asdict(world.cfg)
        meta = {
            "format": FORMAT, "version": VERSION, "n_agents": world.n, "fps": self.fps,
            "world": cfg, "fields": {f: {"dtype": np.dtype(self._dtype(f)).str} for f in self.fields},
            "environment": {"boxes": world.env.boxes.tolist(), "active": world.env.active.tolist()},
            "static": list(STATIC), "info": info or {},
        }
        if self.maps:
            meta["maps"] = {m: {"origin": list(wf[m].grid.origin), "cell": wf[m].grid.cell, "shape": list(wf[m].shape),
                                "every": self.map_every}
                            for m in self.maps}
        if obj is not None:
            meta["n_objects"] = self.n_objects
        if self.regions is not None:
            meta["regions"] = [{"name": r.name, "shape": "box" if r.box is not None else "disc", "center": list(r.center),
                                "radius": r.radius, "box": list(r.box) if r.box is not None else None, "deliver": r.deliver}
                               for r in self.regions.regions]
        self._zf.writestr("meta.json", json.dumps(meta, indent=1))
        for name in STATIC:
            a = getattr(world, name)
            self._zf.writestr(f"static/{name}.npy", _npy_bytes(a.numpy() if hasattr(a, "numpy") else np.asarray(a)))
        self._t0 = world.time
        world.attach(self)

    def _dtype(self, f):
        if f in self.extra:
            return self.extra[f][1]
        if f in OBJECT_FIELDS:
            return OBJECT_FIELDS[f][0]
        if f in REGION_FIELDS:
            return REGION_FIELDS[f][0]
        return FIELDS[f][0] if f in FIELDS else self.world.attr.specs[f].disk_dtype

    # Called by World.step after each physics tick.
    def on_tick(self, world) -> None:
        if world.tick % self.every == 0:
            self.capture()

    def capture(self) -> None:
        w = self.world
        get = {
            "pos": lambda: w.pos.numpy()[:, :2],
            "vel": lambda: w.vel.numpy()[:, :2],
            "yaw": lambda: np.arctan2(*w.heading.numpy()[:, 1::-1].T),
            "skill": lambda: w.skill.numpy(),
            "status": lambda: w.status.numpy(),
            "alive": lambda: w.alive.numpy(),
            "energy": lambda: w.attr["energy"].numpy() if "energy" in w.attr else np.zeros(w.n, np.float32),
            "params": lambda: w.params.numpy().reshape(w.n, -1)[:, :8],
        }
        if self.n_objects:
            o, m = w.objects, self.n_objects
            get.update({
                "obj_pos": lambda: o.pos.numpy()[:m, :2],
                "obj_angle": lambda: (o.angle.numpy()[:m] + np.pi) % (2 * np.pi) - np.pi,
                "obj_alive": lambda: o.alive.numpy()[:m],
                "obj_holders": lambda: np.minimum(o.held_count.numpy()[:m], 127),
                "obj_shape": lambda: o.shape.numpy()[:m],
                "obj_size": lambda: o.size.numpy()[:m],
                "obj_type": lambda: o.type_id.numpy()[:m],
            })
        if self.regions is not None:
            get["region_count"] = self.regions.counts.numpy
        for f in self.fields:
            fn = self.extra[f][0] if f in self.extra else get.get(f) or w.attr[f].numpy
            self._buf[f].append(np.asarray(fn()).astype(self._dtype(f)))
        if self.n_frames % self.map_every == 0:
            for m in self.maps:
                k = len(self._map_times[m])
                self._zf.writestr(f"maps/{m}/{k:06d}.npy", _npy_bytes(w.fields[m].numpy().astype(np.float16)))
                self._map_times[m].append(w.time)
        self._times.append(w.time)
        self.n_frames += 1
        if len(self._times) >= self.chunk_frames:
            self._flush()

    def _flush(self) -> None:
        if not self._times:
            return
        c = len(self._chunks)
        base = f"frames/{c:06d}"
        for f in self.fields:
            self._zf.writestr(f"{base}/{f}.npy", _npy_bytes(np.stack(self._buf[f])))
            self._buf[f].clear()
        self._zf.writestr(f"{base}/time.npy", _npy_bytes(np.asarray(self._times, np.float64)))
        self._chunks.append({"start": self.n_frames - len(self._times), "count": len(self._times)})
        self._times.clear()

    def close(self) -> None:
        if self._zf is None:
            return
        self._flush()
        events = [e for e in self.world.events if e["time"] >= self._t0]
        index = {"n_frames": self.n_frames, "chunks": self._chunks, "events": events}
        if self.maps:
            index["maps"] = self._map_times
        self._zf.writestr("index.json", json.dumps(index))
        self._zf.close()
        self._zf = None
        self.world.detach(self)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class Recording:
    """Read access to a `.mrec` file. Frames are loaded one chunk at a time."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._zf = zipfile.ZipFile(self.path, "r")
        names = set(self._zf.namelist())
        self.meta = json.loads(self._zf.read("meta.json"))
        assert self.meta["format"] == FORMAT, f"{path} is not a Murmind recording"
        assert self.meta["version"] <= VERSION, f"recording version {self.meta['version']} is newer than this reader"
        self.fields = tuple(self.meta["fields"])
        self.static = {s: _npy_load(self._zf, f"static/{s}.npy") for s in self.meta["static"]}
        self.events: list[dict] = []
        self.maps: dict[str, dict] = self.meta.get("maps", {})
        self._map_times: dict[str, np.ndarray] = {}
        if "index.json" in names:
            index = json.loads(self._zf.read("index.json"))
            self._chunks = index["chunks"]
            self.events = index.get("events", [])
            self._map_times = {m: np.asarray(v, np.float64) for m, v in index.get("maps", {}).items()}
        else:  # unfinished run: rebuild the index from the chunks that made it to disk
            self._chunks, start = [], 0
            ids = sorted({n.split("/")[1] for n in names if n.startswith("frames/") and n.endswith("/time.npy")})
            for c in ids:
                k = len(_npy_load(self._zf, f"frames/{c}/time.npy"))
                self._chunks.append({"start": start, "count": k})
                start += k
        self.n_frames = sum(c["count"] for c in self._chunks)
        for m in self.maps:
            if m not in self._map_times:  # unfinished run: snapshots have no times, they follow the frames
                k = sum(1 for n in names if n.startswith(f"maps/{m}/"))
                every = self.meta["maps"][m].get("every", 1)
                self._map_times[m] = self.times()[::every][:k] if k else np.zeros(0)
        self._cached: tuple[int, dict] | None = None

    @property
    def n_agents(self) -> int:
        return self.meta["n_agents"]

    @property
    def n_objects(self) -> int:
        """Object slots recorded (0 for a world without objects or an older recording)."""
        return self.meta.get("n_objects", 0)

    @property
    def regions(self) -> list[dict]:
        """The world's regions (name, shape "disc" or "box", center, radius, box, deliver), if recorded."""
        return self.meta.get("regions", [])

    def agent_fields(self) -> tuple:
        """The recorded fields that are per agent (not per object or per region)."""
        return tuple(f for f in self.fields if f not in OBJECT_FIELDS and f not in REGION_FIELDS)

    @property
    def fps(self) -> float:
        return self.meta["fps"]

    @property
    def half_size(self) -> float:
        return self.meta["world"]["half_size"]

    @property
    def boxes(self) -> np.ndarray:
        return np.asarray(self.meta.get("environment", {}).get("boxes", []), np.float32).reshape(-1, 4)

    def box_active_at(self, t: float) -> np.ndarray:
        """Which obstacles are on at simulated time t, replaying the recorded events."""
        a = np.asarray(self.meta.get("environment", {}).get("active", []), bool).copy()
        for e in self.events:
            if e["type"] == "box_active" and e["time"] <= t:
                a[e["index"]] = e["active"]
        return a

    def map_at(self, name: str, t: float) -> tuple[np.ndarray, dict]:
        """The latest snapshot of world field `name` at or before simulated time t, and its grid
        {"origin", "cell", "shape"}."""
        ts = self._map_times[name]
        k = int(np.clip(np.searchsorted(ts, t + 1e-9, "right") - 1, 0, len(ts) - 1))
        return _npy_load(self._zf, f"maps/{name}/{k:06d}.npy"), self.maps[name]

    def chunk(self, c: int) -> dict[str, np.ndarray]:
        if self._cached is None or self._cached[0] != c:
            base = f"frames/{c:06d}"
            data = {f: _npy_load(self._zf, f"{base}/{f}.npy") for f in self.fields}
            data["time"] = _npy_load(self._zf, f"{base}/time.npy")
            self._cached = (c, data)
        return self._cached[1]

    def frame(self, i: int) -> dict[str, np.ndarray]:
        if i < 0:
            i += self.n_frames
        for c, ch in enumerate(self._chunks):
            if ch["start"] <= i < ch["start"] + ch["count"]:
                d = self.chunk(c)
                k = i - ch["start"]
                return {f: v[k] for f, v in d.items()}
        raise IndexError(i)

    def __len__(self) -> int:
        return self.n_frames

    def __iter__(self):
        for c in range(len(self._chunks)):
            d = self.chunk(c)
            for k in range(len(d["time"])):
                yield {f: v[k] for f, v in d.items()}

    def times(self) -> np.ndarray:
        return np.concatenate([_npy_load(self._zf, f"frames/{c:06d}/time.npy") for c in range(len(self._chunks))]) \
            if self._chunks else np.zeros(0)

    def close(self) -> None:
        self._zf.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
