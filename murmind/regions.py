"""Regions: named areas of the arena (discs, boxes, polygons or the user's shapes), membership events and delivery of objects.

    regions = world.use(Regions([Region("nest", center=(0, 0), radius=3.0, deliver="remove", released=True)]))
    world.step(...)
    regions.delivered("nest")       # objects delivered so far
    regions.log()                    # [{"time", "object", "region", "type", "holders", "x", "y"}, ...]
    regions.take_events()            # agents that entered or left a region, or delivered, since the last call
    regions.agents_in("nest")        # ids of the agents inside now

Every skill period, after the skills, the GPU marks which regions each agent is in (bit masks per
agent, 31 regions to a 32-bit word, as many words as the regions need) and raises sticky flags when an
agent enters or leaves one.
A region with `deliver` takes the objects (murmind.objects) whose center is inside it: "count"
counts each object once, "remove" also removes it, as when a robot drops a seed in the nest.
With `released=True` only objects that no agent holds are taken, so an object counts once its
carriers let go of it. Objects can be restricted to some types. Each delivery is counted per
region and written to a log on the device, and is credited to the agents that held the object
within the last `credit_window` seconds (`deliveries()`, and a "delivered" event).

Shapes: a region is a disc (center, radius), a box (box=(x0, y0, x1, y1)), a polygon (polygon=[(x, y), ...],
or several rings: a point is inside when it lies inside an odd number of rings, so inner rings are holes), or
a shape registered under the kind "region_shape" of murmind.registry (shape="<name>", args={...}). A
registered RegionShape turns a region into one of the three primitives on the GPU:

    @registry.register("region_shape", "ring")
    class Ring(RegionShape):
        def geometry(self, region):  # -> ("disc", (cx, cy, r)) | ("box", (x0, y0, x1, y1)) | ("polygon", rings)
            a = np.linspace(0, 2 * np.pi, 64, endpoint=False)
            c, r0, r1 = np.asarray(region.center), region.args["inner"], region.radius
            return "polygon", [c + r1 * np.c_[np.cos(a), np.sin(a)], c + r0 * np.c_[np.cos(a), np.sin(a)]]

A polygon test costs one step per edge of the region, for every agent and object. Regions can be added and
replaced while the world runs (`add`, `replace`); the captured CUDA graph is rebuilt then.

Regions are an observer-side and environment mechanism: agents do not see them. What a robot can
know of a region (e.g. a nest beacon) is a sensor's business (see murmind.sensors.home). The
extension runs only when installed, and its delivery kernel only when the world has objects;
all of it is captured in the world's CUDA graph.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Callable

import numpy as np
import warp as wp

from murmind import registry
from murmind.devio import fetch

DISC = 0
BOX = 1
POLYGON = 2
PRIMITIVES = {"disc": DISC, "box": BOX, "polygon": POLYGON}
BITS = 31  # regions per word of the membership masks
_DELIVER = {None: 0, "count": 1, "remove": 2}


@dataclass
class Region:
    name: str
    center: tuple = (0.0, 0.0)  # disc
    radius: float = 1.0  # disc
    box: tuple | None = None  # (x0, y0, x1, y1): a box instead of a disc
    deliver: str | None = None  # None, "count" or "remove"
    released: bool = False  # deliver only objects nobody holds
    types: tuple | None = None  # object types delivered (None: all)
    polygon: list | None = None  # [(x, y), ...] or a list of such rings (even-odd: inner rings are holes)
    shape: str | None = None  # a registered region shape (kind "region_shape"); default from the fields above
    args: dict = field(default_factory=dict)  # options of a registered shape

    @property
    def kind(self) -> str:
        if self.shape is not None:
            return self.shape
        return "polygon" if self.polygon is not None else "box" if self.box is not None else "disc"

    def geometry(self) -> tuple[str, object]:
        """The GPU primitive: ("disc", (cx, cy, r)), ("box", (x0, y0, x1, y1)) or ("polygon", [ring, ...])."""
        kind, g = registry.get("region_shape", self.kind).geometry(self)
        if kind not in PRIMITIVES:
            raise ValueError(f"region {self.name}: shape {self.kind!r} gave the primitive {kind!r}; expected one of "
                             f"{list(PRIMITIVES)}")
        return kind, (_rings(g) if kind == "polygon" else tuple(float(x) for x in g))

    def contains(self, xy) -> np.ndarray:
        p = np.asarray(xy, np.float64).reshape(-1, 2)
        kind, g = self.geometry()
        if kind == "box":
            x0, y0, x1, y1 = g
            return (p[:, 0] >= x0) & (p[:, 0] <= x1) & (p[:, 1] >= y0) & (p[:, 1] <= y1)
        if kind == "polygon":
            inside = np.zeros(len(p), bool)
            for ring in g:
                a, b = ring, np.roll(ring, -1, 0)
                for (x0, y0), (x1, y1) in zip(a, b):
                    cross = (y0 > p[:, 1]) != (y1 > p[:, 1])
                    with np.errstate(divide="ignore", invalid="ignore"):
                        xi = x0 + (p[:, 1] - y0) * (x1 - x0) / (y1 - y0)
                    inside ^= cross & (p[:, 0] < xi)
            return inside
        return np.hypot(*(p - np.asarray(g[:2])).T) <= g[2]


def _rings(g) -> list[np.ndarray]:
    """One ring [(x, y), ...] or a list of rings, as a list of (k, 2) float32 arrays with k >= 3."""
    a = np.asarray(g[0], np.float64)
    rings = [g] if a.ndim == 1 else list(g)
    out = [np.asarray(r, np.float32).reshape(-1, 2) for r in rings]
    if not out or any(len(r) < 3 for r in out):
        raise ValueError("a polygon needs rings of at least 3 vertices")
    return out


@dataclass
class RegionShape:
    """A kind of region: `geometry(region)` gives its GPU primitive, ("disc", (cx, cy, r)), ("box", (x0, y0, x1, y1))
    or ("polygon", rings). Register subclasses or instances under the kind "region_shape" of murmind.registry."""

    name: str = ""
    fn: Callable | None = None  # geometry as a function of the region, for instances made without subclassing
    description: str = ""

    def geometry(self, region: Region) -> tuple[str, object]:
        if self.fn is None:
            raise NotImplementedError
        return self.fn(region)


for _name, _fn, _doc in (("disc", lambda r: ("disc", (*r.center, r.radius)), "center and radius"),
                         ("box", lambda r: ("box", r.box), "box = (x0, y0, x1, y1)"),
                         ("polygon", lambda r: ("polygon", r.polygon), "polygon = vertices, or several rings (even-odd)")):
    registry.register("region_shape", _name, RegionShape(_name, _fn, _doc), description=_doc)


@wp.struct
class RegionTable:
    n: int
    words: int  # 32-bit words per agent in the membership masks
    shape: wp.array(dtype=int)
    geom: wp.array(dtype=wp.vec4)  # disc: (cx, cy, r, 0); box: (x0, y0, x1, y1); polygon: its bounding box
    deliver: wp.array(dtype=int)  # 0 no, 1 count, 2 remove
    released: wp.array(dtype=int)
    type_mask: wp.array(dtype=int)  # per region: bit t set if objects of type t are delivered (-1: all)
    edge_start: wp.array(dtype=int)  # polygon: its edges are edges[edge_start[r] : edge_start[r] + edge_count[r]]
    edge_count: wp.array(dtype=int)
    edges: wp.array(dtype=wp.vec4)  # (x0, y0, x1, y1)


@wp.func
def region_contains(t: RegionTable, r: int, p: wp.vec3):
    g = t.geom[r]
    if t.shape[r] == 0:
        dx = p[0] - g[0]
        dy = p[1] - g[1]
        return dx * dx + dy * dy <= g[2] * g[2]
    inbox = p[0] >= g[0] and p[0] <= g[2] and p[1] >= g[1] and p[1] <= g[3]
    if t.shape[r] == 1 or not inbox:
        return inbox
    c = int(0)  # polygon: even-odd rule
    s0 = t.edge_start[r]
    for k in range(s0, s0 + t.edge_count[r]):
        e = t.edges[k]
        if (e[1] > p[1]) != (e[3] > p[1]):
            if p[0] < e[0] + (p[1] - e[1]) * (e[2] - e[0]) / (e[3] - e[1]):
                c = 1 - c
    return c == 1


@wp.func
def region_mask(t: RegionTable, p: wp.vec3, word: int):
    m = int(0)
    r0 = word * 31
    for r in range(r0, wp.min(t.n, r0 + 31)):
        if region_contains(t, r, p):
            m = m | (1 << (r - r0))
    return m


@wp.kernel
def _deliver(t: RegionTable, period: wp.array(dtype=int), alive: wp.array(dtype=int), pos: wp.array(dtype=wp.vec3),
             type_id: wp.array(dtype=int), held_count: wp.array(dtype=int), born: wp.array(dtype=float),
             done_at: wp.array(dtype=int), done_born: wp.array(dtype=float), counts: wp.array(dtype=int),
             log_n: wp.array(dtype=int), log_i: wp.array2d(dtype=int), log_f: wp.array2d(dtype=float), log_cap: int):
    o = wp.tid()
    if alive[o] == 0:
        return
    if done_at[o] >= 0 and done_born[o] == born[o]:
        return  # counted already (count mode)
    p = pos[o]
    ty = type_id[o]
    for r in range(t.n):
        d = t.deliver[r]
        if d != 0 and region_contains(t, r, p):
            tm = t.type_mask[r]
            ok = tm == -1 or (ty >= 0 and ty < 31 and ((tm >> ty) & 1) != 0)
            if ok and t.released[r] != 0 and held_count[o] > 0:
                ok = False
            if ok:
                done_at[o] = period[0]
                done_born[o] = born[o]
                wp.atomic_add(counts, r, 1)
                k = wp.atomic_add(log_n, 0, 1)
                if k < log_cap:
                    log_i[k, 0] = o
                    log_i[k, 1] = r
                    log_i[k, 2] = period[0]
                    log_i[k, 3] = ty
                    log_i[k, 4] = held_count[o]
                    log_f[k, 0] = p[0]
                    log_f[k, 1] = p[1]
                if d == 2:
                    alive[o] = 0
                return


@wp.kernel
def _agents(t: RegionTable, period: wp.array(dtype=int), pos: wp.array(dtype=wp.vec3), alive: wp.array(dtype=int),
            inside: wp.array(dtype=int), entered: wp.array(dtype=int), left: wp.array(dtype=int),
            has_objects: int, held: wp.array(dtype=int), obj_alive: wp.array(dtype=int), done_at: wp.array(dtype=int),
            last_held: wp.array(dtype=int), last_age: wp.array(dtype=int), window: int,
            deliveries: wp.array(dtype=int), delivered: wp.array(dtype=int)):
    i = wp.tid()
    for w in range(t.words):
        m = int(0)
        if alive[i] != 0:
            m = region_mask(t, pos[i], w)
        k = i * t.words + w
        old = inside[k]
        entered[k] = entered[k] | (m & ~old)
        left[k] = left[k] | (old & ~m)
        inside[k] = m
    if has_objects == 0:
        return
    # credit the agents that held a delivered object (now or within the window)
    o = held[i]
    if o < 0 and last_age[i] <= window:
        o = last_held[i]
    if o >= 0 and done_at[o] == period[0]:
        deliveries[i] = deliveries[i] + 1
        delivered[i] = delivered[i] + 1
        last_held[i] = -1
        o = -1
    h = held[i]
    if h >= 0 and obj_alive[h] != 0:
        last_held[i] = h
        last_age[i] = 0
    elif o >= 0:
        last_age[i] = last_age[i] + 1
    else:
        last_held[i] = -1


@wp.kernel
def _advance(period: wp.array(dtype=int)):
    period[0] = period[0] + 1


@registry.register("extension", "regions")
class Regions:
    """Named regions with agent membership events and object delivery (see the module docstring)."""

    def __init__(self, regions: list[Region] | None = None, credit_window: float = 2.0, log_capacity: int = 1 << 16):
        self.regions: list[Region] = list(regions or [])
        self.credit_window, self.log_capacity = float(credit_window), int(log_capacity)
        self._log: list[dict] = []
        self._installed = False

    # ---- set-up --------------------------------------------------------------------------
    def add(self, region: Region) -> Region:
        """Add a region, also while the world runs (it starts empty: agents already inside enter it at the next
        skill period)."""
        if any(r.name == region.name for r in self.regions):
            raise ValueError(f"region names must be unique; {region.name!r} exists")
        self.regions.append(region)
        if self._installed:
            self._build()
            self._changed = True
        return region

    def replace(self, name: str, region: Region) -> Region:
        """Give region `name` new geometry or rules (e.g. a nest that moves); its index and counts stay."""
        k = self.index(name)
        if region.name != name and any(r.name == region.name for r in self.regions):
            raise ValueError(f"region names must be unique; {region.name!r} exists")
        self.regions[k] = region
        if self._installed:
            self._build()
            self._changed = True
        return region

    def index(self, name: str) -> int:
        for k, r in enumerate(self.regions):
            if r.name == name:
                return k
        raise KeyError(f"no region {name!r}; regions: {[r.name for r in self.regions]}")

    @property
    def words(self) -> int:
        """32-bit words per agent in the membership masks (31 regions each)."""
        return max(1, -(-len(self.regions) // BITS))

    def _build(self) -> None:
        """The GPU table from self.regions; membership arrays and counts grow to fit (their values are kept)."""
        d, rs = self.device, self.regions
        assert len(rs) > 0, "at least one region"
        assert len({r.name for r in rs}) == len(rs), "region names must be unique"
        shape, geom, starts, counts, edges = [], [], [], [], []
        for r in rs:
            assert r.deliver in _DELIVER, f"region {r.name}: deliver must be None, 'count' or 'remove'"
            kind, g = r.geometry()
            shape.append(PRIMITIVES[kind])
            starts.append(len(edges))
            if kind == "polygon":
                for ring in g:
                    edges += [(*a, *b) for a, b in zip(ring, np.roll(ring, -1, 0))]
                allv = np.concatenate(g)
                geom.append((*allv.min(0), *allv.max(0)))
            else:
                geom.append(g if kind == "box" else (*g, 0.0))
            counts.append(len(edges) - starts[-1])
        tm = [-1 if r.types is None else int(sum(1 << int(x) for x in r.types)) for r in rs]
        t = RegionTable()
        t.n = len(rs)
        t.words = self.words
        t.shape = wp.array(shape, dtype=int, device=d)
        t.geom = wp.array(np.array(geom, np.float32), dtype=wp.vec4, device=d)
        t.deliver = wp.array([_DELIVER[r.deliver] for r in rs], dtype=int, device=d)
        t.released = wp.array([int(r.released) for r in rs], dtype=int, device=d)
        t.type_mask = wp.array(tm, dtype=int, device=d)
        t.edge_start = wp.array(starts, dtype=int, device=d)
        t.edge_count = wp.array(counts, dtype=int, device=d)
        t.edges = wp.array(np.array(edges or [(0.0, 0.0, 0.0, 0.0)], np.float32), dtype=wp.vec4, device=d)
        self.table = t
        n, w = self.n, self.words
        if getattr(self, "_words", None) != w:
            for k in ("inside", "entered", "left"):
                new = np.zeros((n, w), np.int32)
                if getattr(self, "_words", None):
                    new[:, : self._words] = getattr(self, k).numpy().reshape(n, self._words)
                setattr(self, k, wp.array(new.reshape(-1), dtype=int, device=d))
            self._words = w
        if getattr(self, "counts", None) is None or len(self.counts) != len(rs):
            c = np.zeros(len(rs), np.int32)
            if getattr(self, "counts", None) is not None:
                old = self.counts.numpy()
                c[: min(len(old), len(rs))] = old[: len(rs)]
            self.counts = wp.array(c, dtype=int, device=d)

    def install(self, world) -> None:
        d, n = world.cfg.device, world.n
        self.device, self.n = d, n
        self.counts = None
        self._build()
        self._changed = False
        tps = world.ticks_per_skill
        self.start_tick = -(-world.tick // tps) * tps  # the first skill period this extension runs in
        self.period_ticks, self.dt = tps, world.dt
        self.period = wp.zeros(1, dtype=int, device=d)
        self.last_held = wp.full(n, -1, dtype=int, device=d)
        self.last_age = wp.zeros(n, dtype=int, device=d)
        self._deliveries = wp.zeros(n, dtype=int, device=d)
        self.delivered_flag = wp.zeros(n, dtype=int, device=d)
        self.log_n = wp.zeros(1, dtype=int, device=d)
        self.log_i = wp.zeros((self.log_capacity, 5), dtype=int, device=d)
        self.log_f = wp.zeros((self.log_capacity, 2), dtype=float, device=d)
        self._obj_n = 0
        self._dummy_i = wp.zeros(1, dtype=int, device=d)
        self._dummy_held = wp.full(n, -1, dtype=int, device=d)
        self._installed = True

    def _object_arrays(self, objects) -> None:
        """Per-object bookkeeping, as large as the object storage (it grows when objects are added)."""
        if objects.n != self._obj_n:
            old_at = self.done_at.numpy() if self._obj_n else None
            old_born = self.done_born.numpy() if self._obj_n else None
            at = np.full(objects.n, -1, np.int32)
            born = np.zeros(objects.n, np.float32)
            if old_at is not None:
                at[: self._obj_n], born[: self._obj_n] = old_at, old_born
            self.done_at = wp.array(at, dtype=int, device=self.device)
            self.done_born = wp.array(born, dtype=float, device=self.device)
            self._obj_n = objects.n

    def sense_ops(self, world) -> list:
        objects = getattr(world, "objects", None)
        ops = []
        if objects is not None and any(r.deliver for r in self.regions):
            self._object_arrays(objects)
            ops.append((_deliver, objects.n, [self.table, self.period, objects.alive, objects.pos, objects.type_id,
                                              objects.held_count, objects.born, self.done_at, self.done_born,
                                              self.counts, self.log_n, self.log_i, self.log_f, self.log_capacity]))
            held, oalive, done = objects.held, objects.alive, self.done_at
            has = 1
        else:
            held, oalive, done, has = self._dummy_held, self._dummy_i, self._dummy_i, 0
        window = int(round(self.credit_window / (self.period_ticks * self.dt)))
        ops.append((_agents, world.n, [self.table, self.period, world.pos, world.alive, self.inside, self.entered,
                                       self.left, has, held, oalive, done, self.last_held, self.last_age, window,
                                       self._deliveries, self.delivered_flag]))
        ops.append((_advance, 1, [self.period]))
        return ops

    # ---- observer side ---------------------------------------------------------------------
    def contains(self, name: str, xy) -> np.ndarray:
        """Which of the points (M, 2) lie in region `name`."""
        return self.regions[self.index(name)].contains(xy)

    def agents_in(self, name: str) -> np.ndarray:
        """Agents inside region `name` at the last skill period."""
        w, b = divmod(self.index(name), BITS)
        return np.flatnonzero(self.inside.numpy().reshape(self.n, -1)[:, w] & (1 << b))

    def membership(self) -> np.ndarray:
        """Bit masks: bit k set if the agent is in region k; (N,) for up to 31 regions, else (N, words) with region k
        in word k // 31, bit k % 31."""
        m = self.inside.numpy()
        return m if self.words == 1 else m.reshape(self.n, -1)

    def delivered(self, name: str | None = None):
        """Objects delivered to region `name` (or a dict over all delivering regions)."""
        c = self.counts.numpy()
        if name is not None:
            return int(c[self.index(name)])
        return {r.name: int(c[k]) for k, r in enumerate(self.regions) if r.deliver}

    def deliveries(self) -> np.ndarray:
        """(N,) objects delivered per agent (credited to its holders)."""
        return fetch(self._deliveries)[0]

    def collect(self) -> None:
        """Move the device log into the host log (done by log(); call it at least every `log_capacity` deliveries)."""
        k = int(fetch(self.log_n)[0][0])
        if k == 0:
            return
        if k > self.log_capacity:
            import warnings

            warnings.warn(f"regions: {k - self.log_capacity} deliveries were not logged (log_capacity {self.log_capacity})")
            k = self.log_capacity
        li, lf = self.log_i.numpy()[:k], self.log_f.numpy()[:k]
        order = np.lexsort((li[:, 0], li[:, 2]))  # by period, then object: independent of the order of the atomics
        for j in order:
            o, r, per, ty, h = (int(x) for x in li[j])
            self._log.append({"time": round((self.start_tick + per * self.period_ticks) * self.dt, 6), "object": o,
                              "region": self.regions[r].name, "type": ty, "holders": h,
                              "x": float(lf[j, 0]), "y": float(lf[j, 1])})
        self.log_n.zero_()

    def log(self) -> list[dict]:
        self.collect()
        return self._log

    def take_events(self) -> list[dict]:
        """Agents that entered or left a region, or were credited with a delivery, since the last call."""
        e, lft, dl = fetch(self.entered, self.left, self.delivered_flag)
        e2, l2 = e.reshape(self.n, -1), lft.reshape(self.n, -1)
        out = []
        for k, r in enumerate(self.regions):
            w, b = divmod(k, BITS)
            b = 1 << b
            out += [{"agent": int(a), "region": r.name, "event": "entered"} for a in np.flatnonzero(e2[:, w] & b)]
            out += [{"agent": int(a), "region": r.name, "event": "left"} for a in np.flatnonzero(l2[:, w] & b)]
        out += [{"agent": int(a), "event": "delivered", "count": int(dl[a])} for a in np.flatnonzero(dl)]
        if np.any(e) or np.any(lft):
            self.entered.zero_()
            self.left.zero_()
        if np.any(dl):
            self.delivered_flag.zero_()
        return out

    def event_source(self, kinds=("delivered", "entered", "left")):
        """For murmind.cognition.Cognition.add_event_source: wakes agents on these region events."""
        def source(now: float) -> list[tuple[np.ndarray, dict]]:
            groups: dict[tuple, list] = {}
            for ev in self.take_events():
                if ev["event"] in kinds:
                    groups.setdefault((ev["event"], ev.get("region")), []).append(ev["agent"])
            return [(np.array(a, int), {"event": k, **({"region": r} if r else {})}) for (k, r), a in groups.items()]
        return source

    # ---- checkpoints -------------------------------------------------------------------------
    def state_dict(self) -> dict:
        """Host state: the collected log, the first skill period and the size of the per-object arrays. The device
        counters, flags and the deliveries not yet collected are GPU arrays, which the checkpoint saves."""
        d = {"log": list(self._log), "obj_n": self._obj_n, "start_tick": self.start_tick}
        if self._changed:  # regions added or replaced while running: the restoring code does not have them
            d["regions"] = [asdict(r) for r in self.regions]
        return d

    def load_layout(self, d: dict) -> None:
        """Before the checkpoint's arrays are copied in: the regions and per-object arrays as when it was saved."""
        if "regions" in d:
            self.regions = [Region(**{**r, "center": tuple(r["center"]),
                                      "box": None if r["box"] is None else tuple(r["box"]),
                                      "types": None if r["types"] is None else tuple(r["types"])}) for r in d["regions"]]
            self._build()
            self._changed = True
        n = int(d["obj_n"])
        if n != self._obj_n:
            self.done_at = wp.full(n, -1, dtype=int, device=self.device)
            self.done_born = wp.zeros(n, dtype=float, device=self.device)
            self._obj_n = n

    def load_state_dict(self, d: dict) -> None:
        self._log = list(d["log"])
        if "start_tick" in d:
            self.start_tick = int(d["start_tick"])
