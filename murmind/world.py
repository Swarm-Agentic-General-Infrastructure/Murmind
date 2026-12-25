"""World layer: agent state on the GPU, 2.5D disc physics, and the multi-rate step loop.

All agent properties are stored per agent (structure of arrays on the GPU), so a homogeneous
swarm is just the special case where every agent has the same values.

Rates: physics runs every tick; sensing and skills run every `physics_hz // skill_hz` ticks.
One such skill period (sensing, skills and its physics ticks) is captured once as a graph and
replayed (a CUDA graph on CUDA devices, a Warp CPU graph on the CPU where Warp supports it), which
gives the same results with far fewer kernel launches. Between two host interventions (a call of
step(), an observer acting) the captured periods are replayed without rebuilding their operations,
and on CUDA the periods up to the next intervention run as few graphs of 1, 2, 4, ... periods.

The core holds what every agent has (position, velocity, heading, alive, body) and the physics.
Everything else is added: per-agent attributes (`add_attribute`, murmind.attributes), fields over
the arena (`add_field`, murmind.fields) and extensions that bring their own GPU work (`use`,
e.g. murmind.ecology.Ecology). The navigation fields and the obstacle repulsion grid of the
Environment are fields too ("nav_direction", "nav_distance", "obstacle_repulsion").
"""

from __future__ import annotations

import importlib.util
import warnings
from dataclasses import dataclass, field

import numpy as np
import warp as wp

from murmind import ecology, metrics, registry, sensing, skillkit
from murmind.attributes import Attributes, AttributeSpec
from murmind.devio import fetch
from murmind.ecology import EcologyConfig
from murmind.environment import Environment, repulsion_field
from murmind.fields import Field, FieldGrid, FieldUpdater
from murmind import grid as grid_mod
from murmind.grid import Grid, GridView, grid_bucket, grid_coord, grid_end
from murmind.sensors.contact import touch
from murmind.skills import Skill


@dataclass
class WorldConfig:
    half_size: float  # square arena [-half_size, half_size]^2 with walls
    physics_hz: int = 500
    skill_hz: int = 50
    neighbor_capacity: int = 16  # max neighbors stored per agent
    k_contact: float = 2.0e4
    c_contact: float = 50.0
    k_drive: float = 10.0  # velocity tracking gain [1/s]
    ground_damping: float = 1.0
    seed: int = 0
    device: str = "cuda:0"
    ecology: EcologyConfig | None = None  # energy and resources; None: agents never run out
    cuda_graph: bool = True  # replay each skill period as one captured graph (CUDA, or a Warp CPU graph; same results)


@dataclass
class AgentSpec:
    """Per-agent properties. Every field is an array of length N (or broadcast from a scalar)."""

    pos: np.ndarray  # (N, 2)
    radius: np.ndarray | float = 0.15
    mass: np.ndarray | float = 1.0
    sense_radius: np.ndarray | float = 3.0
    turn_rate: np.ndarray | float = 3.0  # max heading change [rad/s]
    k_nearest: np.ndarray | int = 7
    heading: np.ndarray | None = None  # (N, 2) unit vectors; random if None
    type_id: np.ndarray | int = 0
    extra: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.pos)

    def column(self, name: str, dtype) -> np.ndarray:
        v = getattr(self, name)
        n = len(self)
        a = np.full(n, v, dtype) if np.isscalar(v) else np.asarray(v, dtype)
        assert a.shape == (n,), f"{name} must have length {n}"
        return a


@wp.kernel
def contact_forces(
    grid: GridView,
    pos: wp.array(dtype=wp.vec3),
    vel: wp.array(dtype=wp.vec3),
    radius: wp.array(dtype=float),
    mass: wp.array(dtype=float),
    v_des: wp.array(dtype=wp.vec3),
    max_radius: float,
    k_contact: float,
    c_contact: float,
    k_drive: float,
    ground_damping: float,
    half_size: float,
    boxes: wp.array(dtype=wp.vec4),
    box_active: wp.array(dtype=int),
    n_boxes: int,
    alive: wp.array(dtype=int),
    force: wp.array(dtype=wp.vec3),
):
    i = wp.tid()
    if alive[i] == 0:
        force[i] = wp.vec3(0.0, 0.0, 0.0)
        vel[i] = wp.vec3(0.0, 0.0, 0.0)
        return
    p = pos[i]
    v = vel[i]
    ri = radius[i]
    f = wp.vec3(0.0, 0.0, 0.0)
    rq = ri + max_radius
    x0 = grid_coord((p[0] - rq) * grid.inv)
    x1 = grid_end(x0, grid_coord((p[0] + rq) * grid.inv), grid.dim)
    y0 = grid_coord((p[1] - rq) * grid.inv)
    y1 = grid_end(y0, grid_coord((p[1] + rq) * grid.inv), grid.dim)
    for cy in range(y0, y1 + 1):
        for cx in range(x0, x1 + 1):
            bk = grid_bucket(cx, cy, grid.dim)
            for s in range(grid.starts[bk], grid.ends[bk]):
                j = grid.ids[s]
                if j != i and alive[j] != 0:
                    d = p - pos[j]
                    dist = wp.length(d)
                    pen = ri + radius[j] - dist
                    if pen > 0.0 and dist > 1.0e-6:
                        n = d / dist
                        fn = k_contact * pen - c_contact * wp.dot(v - vel[j], n)
                        if fn > 0.0:
                            f = f + n * fn
    for b in range(n_boxes):
        if box_active[b] != 0:
            bx = boxes[b]
            qx = wp.clamp(p[0], bx[0], bx[2])
            qy = wp.clamp(p[1], bx[1], bx[3])
            d = wp.vec3(p[0] - qx, p[1] - qy, 0.0)
            dist = wp.length(d)
            if dist > 1.0e-6:
                n = d / dist
                pen = ri - dist
                if pen > 0.0:
                    fn = k_contact * pen - c_contact * wp.dot(v, n)
                    if fn > 0.0:
                        f = f + n * fn
            else:
                # Center inside the box (an obstacle switched on under the agent): ease it out
                # through the nearest face instead of a stiff contact impulse.
                e0 = p[0] - bx[0]
                e1 = bx[2] - p[0]
                e2 = p[1] - bx[1]
                e3 = bx[3] - p[1]
                em = wp.min(wp.min(e0, e1), wp.min(e2, e3))
                n = wp.vec3(0.0, 1.0, 0.0)
                if em == e0:
                    n = wp.vec3(-1.0, 0.0, 0.0)
                elif em == e1:
                    n = wp.vec3(1.0, 0.0, 0.0)
                elif em == e2:
                    n = wp.vec3(0.0, -1.0, 0.0)
                f = f + n * (mass[i] * 20.0)
    for a in range(2):
        lo = p[a] - ri + half_size
        hi = half_size - (p[a] + ri)
        if lo < 0.0:
            f[a] = f[a] - k_contact * lo - c_contact * wp.min(v[a], 0.0)
        if hi < 0.0:
            f[a] = f[a] + k_contact * hi - c_contact * wp.max(v[a], 0.0)
    m = mass[i]
    f = f + m * k_drive * (v_des[i] - v) - m * ground_damping * v
    force[i] = f


@wp.kernel
def contact_touch(
    grid: GridView,
    pos: wp.array(dtype=wp.vec3),
    vel: wp.array(dtype=wp.vec3),
    radius: wp.array(dtype=float),
    mass: wp.array(dtype=float),
    v_des: wp.array(dtype=wp.vec3),
    max_radius: float,
    k_contact: float,
    c_contact: float,
    k_drive: float,
    ground_damping: float,
    half_size: float,
    boxes: wp.array(dtype=wp.vec4),
    box_active: wp.array(dtype=int),
    n_boxes: int,
    alive: wp.array(dtype=int),
    force: wp.array(dtype=wp.vec3),
    heading: wp.array(dtype=wp.vec3),
    touch_acc: wp.array(dtype=float),  # contact force per body sector, collected for a contact sensor
    n_sectors: int,  # 0: no contact sensor, nothing collected
):
    """Contact force per body sector for a contact sensor: the same contacts as contact_forces, kept in a
    separate kernel so that contact_forces compiles to the same code with or without a sensor."""
    i = wp.tid()
    if alive[i] == 0:
        force[i] = wp.vec3(0.0, 0.0, 0.0)
        vel[i] = wp.vec3(0.0, 0.0, 0.0)
        return
    p = pos[i]
    v = vel[i]
    ri = radius[i]
    f = wp.vec3(0.0, 0.0, 0.0)
    rq = ri + max_radius
    x0 = grid_coord((p[0] - rq) * grid.inv)
    x1 = grid_end(x0, grid_coord((p[0] + rq) * grid.inv), grid.dim)
    y0 = grid_coord((p[1] - rq) * grid.inv)
    y1 = grid_end(y0, grid_coord((p[1] + rq) * grid.inv), grid.dim)
    for cy in range(y0, y1 + 1):
        for cx in range(x0, x1 + 1):
            bk = grid_bucket(cx, cy, grid.dim)
            for s in range(grid.starts[bk], grid.ends[bk]):
                j = grid.ids[s]
                if j != i and alive[j] != 0:
                    d = p - pos[j]
                    dist = wp.length(d)
                    pen = ri + radius[j] - dist
                    if pen > 0.0 and dist > 1.0e-6:
                        n = d / dist
                        fn = k_contact * pen - c_contact * wp.dot(v - vel[j], n)
                        if fn > 0.0:
                            f = f + n * fn
                            if n_sectors > 0:
                                touch(touch_acc, i, n_sectors, heading[i], n, fn)
    for b in range(n_boxes):
        if box_active[b] != 0:
            bx = boxes[b]
            qx = wp.clamp(p[0], bx[0], bx[2])
            qy = wp.clamp(p[1], bx[1], bx[3])
            d = wp.vec3(p[0] - qx, p[1] - qy, 0.0)
            dist = wp.length(d)
            if dist > 1.0e-6:
                n = d / dist
                pen = ri - dist
                if pen > 0.0:
                    fn = k_contact * pen - c_contact * wp.dot(v, n)
                    if fn > 0.0:
                        f = f + n * fn
                        if n_sectors > 0:
                            touch(touch_acc, i, n_sectors, heading[i], n, fn)
            else:
                # Center inside the box (an obstacle switched on under the agent): ease it out
                # through the nearest face instead of a stiff contact impulse.
                e0 = p[0] - bx[0]
                e1 = bx[2] - p[0]
                e2 = p[1] - bx[1]
                e3 = bx[3] - p[1]
                em = wp.min(wp.min(e0, e1), wp.min(e2, e3))
                n = wp.vec3(0.0, 1.0, 0.0)
                if em == e0:
                    n = wp.vec3(-1.0, 0.0, 0.0)
                elif em == e1:
                    n = wp.vec3(1.0, 0.0, 0.0)
                elif em == e2:
                    n = wp.vec3(0.0, -1.0, 0.0)
                f = f + n * (mass[i] * 20.0)
                if n_sectors > 0:
                    touch(touch_acc, i, n_sectors, heading[i], n, mass[i] * 20.0)
    for a in range(2):
        lo = p[a] - ri + half_size
        hi = half_size - (p[a] + ri)
        if lo < 0.0:
            f[a] = f[a] - k_contact * lo - c_contact * wp.min(v[a], 0.0)
            if n_sectors > 0:
                e = wp.vec3(0.0, 0.0, 0.0)
                e[a] = 1.0
                touch(touch_acc, i, n_sectors, heading[i], e, wp.max(-k_contact * lo - c_contact * wp.min(v[a], 0.0), 0.0))
        if hi < 0.0:
            f[a] = f[a] + k_contact * hi - c_contact * wp.max(v[a], 0.0)
            if n_sectors > 0:
                e = wp.vec3(0.0, 0.0, 0.0)
                e[a] = -1.0
                touch(touch_acc, i, n_sectors, heading[i], e, wp.max(-k_contact * hi + c_contact * wp.max(v[a], 0.0), 0.0))
    m = mass[i]
    f = f + m * k_drive * (v_des[i] - v) - m * ground_damping * v


@wp.kernel
def integrate(
    pos: wp.array(dtype=wp.vec3),
    vel: wp.array(dtype=wp.vec3),
    force: wp.array(dtype=wp.vec3),
    mass: wp.array(dtype=float),
    dt: float,
):
    i = wp.tid()
    v = vel[i] + force[i] * (dt / mass[i])
    v[2] = 0.0
    vel[i] = v
    p = pos[i] + v * dt
    p[2] = 0.0
    pos[i] = p


@wp.kernel
def copy_vec3(src: wp.array(dtype=wp.vec3), dst: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    dst[i] = src[i]


@wp.kernel
def advance_tick(tick: wp.array(dtype=int), k: int):
    tick[0] = tick[0] + k


def _wrap_i32(x: int) -> int:
    return (x + (1 << 31)) % (1 << 32) - (1 << 31)


def _key(x, out: list) -> None:
    if isinstance(x, wp.array):
        out.append(x.ptr)
    elif isinstance(x, (int, float)):
        out.append(x)
    elif hasattr(x, "_cls") and hasattr(x._cls, "vars"):  # a Warp struct (e.g. a FieldView): the bytes a launch packs
        out.append(bytes(x.__ctype__()))
    else:
        out.append(id(x))


def _ops_key(ops: list) -> tuple:
    """What a captured graph depends on: array addresses, grids and scalar arguments."""
    out = []
    for op in ops:
        for x in (op if isinstance(op[0], Grid) else (op[0], op[1], *op[2])):
            _key(x, out)
    return tuple(out)


def _can_capture(device) -> bool:
    """Whether Warp can capture and replay graphs on this device (CUDA; the CPU from Warp's API capture on)."""
    dev = wp.get_device(device)
    if dev.is_cuda:
        return True
    try:
        return importlib.util.find_spec("warp._src.apic.capture") is not None
    except ModuleNotFoundError:
        return False


class World:
    def __init__(self, cfg: WorldConfig, agents: AgentSpec, env: Environment | None = None):
        wp.init()
        self.cfg = cfg
        self.env = env = env or Environment()
        self.n = n = len(agents)
        d = cfg.device
        rng = np.random.default_rng(cfg.seed)

        pos = np.zeros((n, 3), np.float32)
        pos[:, :2] = agents.pos
        if agents.heading is None:
            a = rng.uniform(0, 2 * np.pi, n)
            head2 = np.stack([np.cos(a), np.sin(a)], 1)
        else:
            head2 = np.asarray(agents.heading)
        head = np.zeros((n, 3), np.float32)
        head[:, :2] = head2

        radius = agents.column("radius", np.float32)
        sense = agents.column("sense_radius", np.float32)
        self.type_id = agents.column("type_id", np.int32)

        self.pos = wp.array(pos, dtype=wp.vec3, device=d)
        self.vel = wp.zeros(n, dtype=wp.vec3, device=d)
        self.force = wp.zeros(n, dtype=wp.vec3, device=d)
        self.heading = wp.array(head, dtype=wp.vec3, device=d)
        self.heading_next = wp.zeros(n, dtype=wp.vec3, device=d)
        self.v_des = wp.zeros(n, dtype=wp.vec3, device=d)
        self.radius = wp.array(radius, dtype=float, device=d)
        self.mass = wp.array(agents.column("mass", np.float32), dtype=float, device=d)
        self.sense_radius = wp.array(sense, dtype=float, device=d)
        self.k_nearest = wp.array(agents.column("k_nearest", np.int32), dtype=int, device=d)
        self.turn_rate = wp.array(agents.column("turn_rate", np.float32), dtype=float, device=d)
        self.skill = wp.zeros(n, dtype=int, device=d)
        self.params = wp.zeros((n, skillkit.param_width()), dtype=float, device=d)  # one row per agent
        self.skills_in_use = [int(Skill.STOP)]  # skill kernels launched each period
        self._loaded: set = set()
        self.status = wp.zeros(n, dtype=int, device=d)
        cap = cfg.neighbor_capacity
        self.nbr = wp.full(n * cap, -1, dtype=int, device=d)
        self.nbr_dist = wp.zeros(n * cap, dtype=float, device=d)
        self.nbr_count = wp.zeros(n, dtype=int, device=d)

        self.max_radius = float(radius.max())
        self.max_sense = float(sense.max())
        self.phys_grid = Grid(n, 2.0 * self.max_radius, cfg.half_size, d)
        self.sense_grid = Grid(n, self.max_sense, cfg.half_size, d)
        self.metrics = metrics.Metrics(n, d)

        boxes = env.boxes if len(env.boxes) else np.zeros((1, 4), np.float32)
        self.boxes = wp.array(boxes, dtype=wp.vec4, device=d)
        self.box_active = wp.array(np.r_[env.active.astype(np.int32), 0][: max(1, len(env.boxes))], dtype=int, device=d)
        self.n_boxes = len(env.boxes)
        self.alive = wp.ones(n, dtype=int, device=d)
        self.attr = Attributes(n, d)  # per-agent attributes added by plugins and users, name -> wp.array
        self.fields: dict[str, Field] = {}  # fields over the arena, name -> Field
        self._extensions: list = []
        self._observers: list = []  # e.g. recorders; called after every physics tick
        self._none = Field("none", FieldGrid((0.0, 0.0), 1.0, (1, 1)), device=d)  # stands in for absent fields
        self._none2 = Field("none", FieldGrid((0.0, 0.0), 1.0, (1, 1)), dtype=wp.vec2, device=d)
        self.res_scale = 1.0  # resource amount FORAGE counts as plenty (set by the ecology)
        nf = env.fields
        if nf is not None:
            grid = FieldGrid(nf.origin, nf.cell, nf.direction.shape[1:3])
            self.add_field("nav_direction", grid, nf.direction, dtype=wp.vec2, layers=nf.n_fields,
                           description="direction of the shortest path to each goal (one layer per goal)")
            self.add_field("nav_distance", grid, np.minimum(nf.distance, 1e9), layers=nf.n_fields,
                           description="remaining path length to each goal")
        self._build_repulsion()
        self.events: list[dict] = []  # environment changes, with their simulated time

        self.tick = 0
        self.last_sense_tick = -1  # skill status is fresh for skills assigned before this tick
        self.ticks_per_skill = cfg.physics_hz // cfg.skill_hz
        self.dt = 1.0 / cfg.physics_hz
        self._tick_zero = wp.zeros(1, dtype=int, device=d)
        self._tick_dev = wp.zeros(1, dtype=int, device=d)  # current tick on the device, for captured graphs
        self._tick_dev_value = None
        self._graph_on = cfg.cuda_graph and _can_capture(d)
        self._graph = None  # the graph replayed last
        self._graphs: dict = {}  # periods covered -> captured graph, for the operations of _graph_key
        self._graph_key = None
        self._graph_ops = None
        self.captures = 0  # graphs captured so far
        self._max_periods = self.MAX_PERIODS if wp.get_device(cfg.device).is_cuda else 1
        self._graph_ok = False  # the captured graph matches the operations: no host code ran since they were checked
        self._skill_set: set = set()  # with graphs: every skill run so far (a kernel for a skill nobody runs is a no-op)
        self.sensors: dict = {}  # name -> murmind.sensors.Sensor
        self._contact_acc = wp.zeros(1, dtype=float, device=d)  # set by a contact sensor
        self._contact_sectors = 0
        self.objects = None  # murmind.objects.Objects, made by the first add_objects
        if cfg.ecology is not None or env.resources is not None:
            self.use(ecology.Ecology(cfg.ecology, env.resources))

    # ---- extension -----------------------------------------------------------------------
    def add_attribute(self, name: str, dtype=None, default=None, shape: tuple = (), record: bool = True,
                      on_spawn="default", on_kill: str = "keep", record_dtype=None, description: str = "") -> wp.array:
        """Give every agent its own value of `name` (see murmind.attributes); returns the (N,) array.

        Without a dtype, the AttributeSpec registered under `name` (murmind.registry) is used.
        Adding an attribute that exists with the same dtype and shape returns the existing array.
        """
        if dtype is None:
            spec = registry.get("attribute", name)
        else:
            spec = AttributeSpec(name, dtype, 0.0 if default is None else default, shape, record, on_spawn, on_kill,
                                 record_dtype, description)
        if name not in self.attr and (hasattr(type(self), name) or name in self.__dict__):
            raise ValueError(f"attribute name {name!r} is taken by the World")
        return self.attr.add(spec)

    def __getattr__(self, name: str):
        attr = self.__dict__.get("attr")
        if attr is not None and name in attr:
            return attr[name]
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def add_field(self, name: str, grid: FieldGrid, init=0.0, update=None, update_hz: float = 1.0,
                  writable: bool = False, dtype=float, layers: int = 1, description: str = "") -> Field:
        """Add a field over the arena (see murmind.fields).

        init: values, (layers, h, w) or (h, w) [, 2], or anything that broadcasts to that, or a
        callable `grid -> values`. update: `(t, dt) -> values | None`, applied `update_hz` times
        per (simulated) second.
        """
        if name in self.fields:
            raise ValueError(f"field {name!r} already exists")
        if callable(init):
            init = init(grid)
        f = Field(name, grid, init, dtype, layers, update, update_hz, writable, self.cfg.device, description)
        self.fields[name] = f
        if update is not None:
            self.attach(FieldUpdater(self, f))
        return f

    def use(self, extension, **kwargs):
        """Install an extension (an object or a registered name with constructor kwargs).

        An extension has `install(world)`, where it adds its attributes and fields, and may have
        `sense_ops(world)` and `physics_ops(world)` returning ops (see stepping below) that run
        after the skills and after each physics tick. Ops lists are rebuilt every skill period,
        so they must only refer to arrays that keep their address, and must not depend on the
        host-side tick (a captured period is replayed).
        """
        if isinstance(extension, str):
            extension = registry.get("extension", extension)(**kwargs)
        extension.install(self)
        self._extensions.append(extension)
        return extension

    @property
    def extensions(self) -> list:
        """The installed extensions, in the order they were installed (a new list)."""
        return list(self._extensions)

    @property
    def observers(self) -> list:
        """The attached observers, in the order they were attached (a new list)."""
        return list(self._observers)

    def extension(self, kind):
        """The first installed extension that is an instance of `kind` (a class, or a name registered as an
        "extension" plugin), or None."""
        if isinstance(kind, str):
            kind = registry.get("extension", kind)
        return next((e for e in self._extensions if isinstance(e, kind)), None)

    # Fields used by the built-in skills, under their old names.
    def _field(self, name: str, dtype=float) -> Field:
        return self.fields.get(name) or (self._none2 if dtype is wp.vec2 else self._none)

    @property
    def field_dir(self) -> wp.array:
        return self._field("nav_direction", wp.vec2).data

    @property
    def field_dist(self) -> wp.array:
        return self._field("nav_distance").data

    @property
    def field_meta(self) -> tuple:
        return self._field("nav_direction", wp.vec2).meta

    @property
    def rep(self) -> wp.array:
        return self._field("obstacle_repulsion", wp.vec2).data

    @property
    def rep_meta(self) -> tuple:
        return self._field("obstacle_repulsion", wp.vec2).meta[:4]

    @property
    def res(self) -> wp.array:
        return self._field("resource").data

    @property
    def res_meta(self) -> tuple:
        return self._field("resource").meta

    @property
    def res_cap(self) -> wp.array:
        return self._field("resource_capacity").data

    # ---- control -------------------------------------------------------------------------
    # A skill is a Skill value, an id, a registered name or a spec (see skillkit). Parameters are a
    # sequence in declaration order (the rest of the row is 0), a dict by name (missing ones take the
    # skill's defaults, or a preset's values), or one row per agent.
    def set_skill(self, ids: np.ndarray | slice, skill, params=None) -> None:
        """Assign a skill and its parameters to a set of agents."""
        sid, q = self._skill_row(skill, params)
        sk = self.skill.numpy()
        pr = self.params.numpy()
        sk[ids] = sid
        if q.ndim == 1:
            p = np.zeros(pr.shape[1], np.float32)
            p[: len(q)] = q
            pr[ids] = p
        else:
            pr[ids, : q.shape[1]] = q
        self._write_skills(sk, pr)

    def set_skills(self, ids: np.ndarray, skill: np.ndarray, params: np.ndarray) -> None:
        """Assign a skill id (len(ids),) and parameters (len(ids), k) to each listed agent, in one transfer."""
        if len(ids) == 0:
            return
        q = np.asarray(params, np.float32)
        self._fit_params(q.shape[1])
        sk, pr = fetch(self.skill, self.params)
        sk[ids] = np.asarray(skill, np.int32)
        pr[ids] = 0.0
        pr[ids, : q.shape[1]] = q
        self._write_skills(sk, pr)

    def assign_skills(self, skill: np.ndarray, params: np.ndarray) -> None:
        """Set every agent's skill id (N,) and parameters (N, k) in one transfer."""
        q = np.asarray(params, np.float32)
        self._fit_params(q.shape[1])
        p = np.zeros((self.n, self.params.shape[1]), np.float32)
        p[:, : q.shape[1]] = q
        self._write_skills(np.asarray(skill, np.int32), p)

    def _skill_row(self, skill, params) -> tuple[int, np.ndarray]:
        spec = skillkit.get(skill)
        if isinstance(spec, skillkit.Composite):
            raise skillkit.SkillError(f"'{spec.name}' is a composite skill; it runs through a controller's plan")
        q = np.asarray(spec.row(params) if params is None or isinstance(params, dict) else params, np.float32)
        self._fit_params(q.shape[-1] if q.size else 0)
        return spec.runs.id, q

    def _fit_params(self, k: int) -> None:
        """Widen the parameter rows for a skill with more parameters (the captured graph is redone)."""
        w = self.params.shape[1]
        if k > w:
            p = np.zeros((self.n, k), np.float32)
            p[:, :w] = self.params.numpy()
            self.params = wp.array(p, dtype=float, device=self.cfg.device)

    def _write_skills(self, sk: np.ndarray, pr: np.ndarray) -> None:
        used = np.unique(sk).tolist()
        for k in used:
            skillkit.get(k)  # unknown ids are an error
        self.skill.assign(sk)
        self.params.assign(pr)
        self.skills_in_use = used

    # ---- stepping ------------------------------------------------------------------------
    # The per-tick GPU work is a list of operations: a grid build (grid, points)
    # or a kernel launch (kernel, dim, inputs). The same lists run eagerly or are captured once
    # into a CUDA graph that covers one skill period (sensing plus ticks_per_skill physics ticks).
    def _sense_ops(self, captured: bool) -> list:
        c = self.cfg
        seed = c.seed * 1_000_003
        # In a graph the tick comes from a device counter that the graph advances itself.
        seed, tick = (_wrap_i32(seed), self._tick_dev) if captured else (_wrap_i32(seed + self.tick), self._tick_zero)
        ops = [(self.sense_grid, self.pos), *(self.objects.sense_ops(self) if self.objects is not None else []),
               (sensing.find_neighbors, self.n, [self.sense_grid.view, self.pos, self.n, self.sense_radius, self.k_nearest, c.neighbor_capacity, self.max_sense, self.nbr, self.nbr_dist, self.nbr_count, self.alive])]
        ops += [op for s in self.sensors.values() for op in s.stage_ops(self, "sense")]
        ops += [*self._skill_ops(seed, tick),
               (copy_vec3, self.n, [self.heading_next, self.heading])]
        for ext in self._extensions:
            if hasattr(ext, "sense_ops"):
                ops += ext.sense_ops(self)
        return ops

    def _skill_ops(self, seed: int, tick: wp.array) -> list:
        """One kernel per skill in use; each acts only on the agents running it (see skillkit).

        With graphs, the kernels of every skill launched so far run too (sorted by id, as skills_in_use is): a skill
        kernel that nobody runs changes nothing, and the captured graph is not redone each time the set of running
        skills changes."""
        c = self.cfg
        ctx = skillkit.SkillContext()
        ctx.pos, ctx.vel, ctx.heading = self.pos, self.vel, self.heading
        ctx.nbr, ctx.nbr_dist, ctx.nbr_count, ctx.capacity = self.nbr, self.nbr_dist, self.nbr_count, c.neighbor_capacity
        ctx.half_size, ctx.seed, ctx.tick, ctx.dt = c.half_size, seed, tick, 1.0 / c.skill_hz
        used = self.skills_in_use
        sids = sorted(self._skill_set.union(used)) if self._graph_on else used
        ops = []
        for sid in sids:
            try:
                spec = skillkit.get(sid)
                k = skillkit.kernel(spec)
                inputs = skillkit.bind_inputs(spec, self)
            except Exception:  # noqa: BLE001
                if sid in used:
                    raise
                self._skill_set.discard(sid)  # no longer launchable (e.g. unregistered); nobody runs it
                continue
            if k not in self._loaded:  # compile before a graph capture
                wp.load_module(k.module, device=c.device)
                self._loaded.add(k)
            ops.append((k, self.n, [ctx, sid, self.skill, self.alive, self.params, self.turn_rate, self.v_des, self.status,
                                    self.heading_next, *inputs]))
        if self._graph_on:
            self._skill_set.update(used)
        return ops

    def _physics_ops(self) -> list:
        c = self.cfg
        return [(self.phys_grid, self.pos),
                (contact_forces, self.n, [self.phys_grid.view, self.pos, self.vel, self.radius, self.mass, self.v_des, self.max_radius, c.k_contact, c.c_contact, c.k_drive, c.ground_damping, c.half_size, self.boxes, self.box_active, self.n_boxes, self.alive, self.force])] + \
            ([(contact_touch, self.n, [self.phys_grid.view, self.pos, self.vel, self.radius, self.mass, self.v_des, self.max_radius, c.k_contact, c.c_contact, c.k_drive, c.ground_damping, c.half_size, self.boxes, self.box_active, self.n_boxes, self.alive, self.force, self.heading, self._contact_acc, self._contact_sectors])] if self._contact_sectors else []) + \
            (self.objects.physics_ops(self) if self.objects is not None else []) + \
               [(integrate, self.n, [self.pos, self.vel, self.force, self.mass, self.dt])] + \
            [op for ext in self._extensions if hasattr(ext, "physics_ops") for op in ext.physics_ops(self)] + \
            [op for s in self.sensors.values() for op in s.stage_ops(self, "physics")]

    def _run(self, ops: list) -> None:
        for op in ops:
            if isinstance(op[0], Grid):
                op[0].build(op[1])
            else:
                wp.launch(op[0], dim=op[1], inputs=op[2], device=self.cfg.device)

    def _sense_and_act(self) -> None:
        self.last_sense_tick = self.tick
        self._run(self._sense_ops(False))

    def _physics(self) -> None:
        self._run(self._physics_ops())

    def step(self, n_ticks: int = 1) -> None:
        end = self.tick + n_ticks
        self._graph_ok = False  # host code ran since the last step
        while self.tick < end:
            if self.tick + self.ticks_per_skill <= end and self._graph_fits():
                self._launch_periods(self._periods_ahead(end))
                continue
            self._graph_ok = False
            if self.tick % self.ticks_per_skill == 0:
                self._sense_and_act()
            self._physics()
            self.tick += 1
            for o in self._observers:
                o.on_tick(self)

    # ---- graphs --------------------------------------------------------------------------
    MAX_PERIODS = 16  # skill periods one replayed graph covers at most on CUDA (a power of two)

    def _graph_fits(self) -> bool:
        """A whole skill period starts now and no observer needs to run inside it."""
        if not self._graph_on or self.tick % self.ticks_per_skill:
            return False
        t, k = self.tick, self.ticks_per_skill
        for o in self._observers:
            e = getattr(o, "every", None)
            if not isinstance(e, int) or e < 1 or (t + k - 1) // e != t // e:
                return False
        return True

    def _periods_ahead(self, end: int) -> int:
        """Whole skill periods from now that one graph covers: a power of two (so few lengths are ever captured), up
        to `end` and up to the next tick at which an observer acts (observers act only between periods, as with one
        period per graph). On the CPU one period: a longer graph saves nothing there and costs a capture each."""
        k = self.ticks_per_skill
        m = min((end - self.tick) // k, self._max_periods)
        for o in self._observers:
            e = o.every
            if e % k:
                return 1
            m = min(m, ((self.tick // e + 1) * e - self.tick) // k)
        return 1 << (max(m, 1).bit_length() - 1)

    def _launch_periods(self, m: int) -> None:
        """Replay m skill periods as one captured graph (captured for this m on first use)."""
        k = self.ticks_per_skill
        if not self._graph_ok:  # host code ran: the operations may have changed (arrays, skills, extensions)
            sense, phys = self._sense_ops(True), self._physics_ops()
            key = _ops_key(sense + phys)
            if key != self._graph_key:
                self._graphs, self._graph_key = {}, key
            self._graph_ops = (sense, phys)
            self._graph_ok = True
        g = self._graphs.get(m)
        if g is None:
            g = self._capture(*self._graph_ops, m)
            if g is None:
                return  # graphs turned off; the caller's loop goes on tick by tick
        self._graph = g
        if self._tick_dev_value != self.tick:
            self._tick_dev.assign(np.array([self.tick], np.int32))
        self.last_sense_tick = self.tick + (m - 1) * k
        wp.capture_launch(g)
        self.tick += m * k
        self._tick_dev_value = self.tick
        for o in self._observers:
            if self.tick % o.every == 0:
                self._graph_ok = False  # an observer may change what the next period runs
                o.on_tick(self)

    def _capture_ops(self, ops: list):
        with wp.ScopedCapture(device=self.cfg.device) as cap:
            self._run(ops)
        return cap.graph

    def _capture(self, sense: list, phys: list, m: int = 1):
        """m skill periods as one graph (None if capturing fails: graphs are then turned off)."""
        period = sense + phys * self.ticks_per_skill + [(advance_tick, 1, [self._tick_dev, self.ticks_per_skill])]
        try:
            g = self._capture_ops(period * m)
        except Exception as e:  # noqa: BLE001
            g = None
            if grid_mod.CONDITIONAL:  # was it the grids' conditional nodes (e.g. a driver without them)?
                grid_mod.CONDITIONAL = False
                try:
                    g = self._capture_ops(period * m)
                    warnings.warn(f"graph capture with conditional grid builds failed ({e}); without them it works, "
                                  "so grids now sort at every build")
                except Exception:  # noqa: BLE001
                    grid_mod.CONDITIONAL = True  # not the cause
            if g is None:
                if wp.get_device(self.cfg.device).is_cuda:
                    warnings.warn(f"CUDA graph capture failed, stepping without graphs: {e}")
                self._graph_on = False
                self._graphs, self._graph_key = {}, None
                return None
        self._graphs[m] = g
        self.captures += 1
        self._tick_dev_value = None
        return g

    def set_box_active(self, index: int, active: bool) -> None:
        """Switch an obstacle on or off during the run (the environment changes)."""
        self.env.active[index] = active
        a = self.box_active.numpy()
        a[index] = int(active)
        self.box_active.assign(a)
        self._build_repulsion()
        self.events.append({"time": self.time, "type": "box_active", "index": int(index), "active": bool(active)})

    def _build_repulsion(self) -> None:
        """Obstacle-avoidance field used by FLOCK and FORAGE (w_obstacle); rebuilt when boxes switch.

        With no active box it is a single zero cell, which the skills skip.
        """
        if not self.n_boxes:
            return
        if self.env.active.any():
            f, origin, cell = repulsion_field(self.cfg.half_size, self.env.boxes, self.env.active)
            grid, values = FieldGrid(origin, cell, f.shape[:2]), f
        else:
            grid, values = FieldGrid((0.0, 0.0), 1.0, (1, 1)), 0.0
        if "obstacle_repulsion" in self.fields:
            self.fields["obstacle_repulsion"].replace(grid, values)
        else:
            self.add_field("obstacle_repulsion", grid, values, dtype=wp.vec2,
                           description="push away from the nearest active obstacle, 1 at its surface, 0 beyond the margin")

    def add_objects(self, pos, shape="disc", radius=0.2, size=None, mass=1.0, friction=0.5, damping=1.0, angle=0.0,
                    fixed=False, type_id=0, config=None, shape_args: dict | None = None) -> np.ndarray:
        """Add objects that agents can push, grasp and carry (murmind.objects); returns their indices.

        pos (M, 2); shape "disc" (radius), "box" (size: half extents (hx, hy)) or a registered ObjectShape (kind
        "object_shape", with its options in shape_args); mass [kg]; friction: Coulomb
        coefficient against the ground; damping: viscous [1/s]; angle [rad]; fixed objects do not move. Every
        argument may be one value or one per object. config: murmind.objects.ObjectConfig, used by the first call.
        """
        from murmind import manipulation  # noqa: F401  (registers the manipulation skills)
        from murmind.objects import Objects

        if self.objects is None:
            self.objects = Objects(self, config)
        ids = self.objects.add(pos, shape, radius, size, mass, friction, damping, angle, fixed, type_id, shape_args)
        self.events.append({"time": self.time, "type": "objects_added", "ids": ids.tolist()})
        return ids

    def remove_objects(self, ids) -> None:
        """Remove objects (their holders let go); their slots are reused by later add_objects."""
        self.objects.remove(ids)
        self.events.append({"time": self.time, "type": "objects_removed", "ids": np.asarray(ids).tolist()})

    def set_resource_capacity(self, capacity: np.ndarray) -> None:
        """Change how much each resource cell can hold (the environment changes during the run)."""
        self.fields["resource_capacity"].set(capacity)

    def add_sensor(self, sensor, agents=None, types=None, **kwargs):
        """Mount a sensor (murmind.sensors) on `agents` (ids or bool mask), on agents of `types`, or on all.

        `sensor` is a Sensor or a registered name with constructor kwargs. Its outputs are then
        `world.sensors[sensor.name].outputs[...]`, updated inside step() before the skills run.
        """
        if isinstance(sensor, str):
            import murmind.sensors  # noqa: F401  (registers the built-in sensors)

            sensor = registry.get("sensor", sensor)(**kwargs)
        assert sensor.name not in self.sensors, f"a sensor named {sensor.name!r} is already attached"
        mask = np.zeros(self.n, bool)
        if agents is None and types is None:
            mask[:] = True
        if agents is not None:
            mask[np.asarray(agents)] = True
        if types is not None:
            mask |= np.isin(self.type_id, np.asarray(types))
        sensor.attach(self, mask)
        self.sensors[sensor.name] = sensor
        return sensor

    def attach(self, observer) -> None:
        """Register an observer (e.g. a Recorder) whose `on_tick(world)` runs after every tick.

        An observer with an integer attribute `every` acts only when `world.tick % every == 0`
        and may then be called only at those ticks, which lets the steps in between run as CUDA
        graphs. Without `every` it is called after every tick and graphs are not used.
        """
        self._observers.append(observer)
        observer.on_tick(self)

    def detach(self, observer) -> None:
        self._observers.remove(observer)

    @property
    def time(self) -> float:
        return self.tick * self.dt

    def sync(self) -> None:
        wp.synchronize_device(self.cfg.device)

    def observe(self) -> dict[str, float]:
        """Observer-side collective metrics (global view, never fed to agents)."""
        return self.metrics.compute(self.pos, self.vel, self.nbr, self.nbr_count, self.cfg.neighbor_capacity, self.alive)

    # ---- checkpoints (murmind.checkpoint) ------------------------------------------------
    def save(self, path, extra: dict | None = None, in_flight: str = "error") -> None:
        """Write everything that decides the future of this world to `path` (.mckpt)."""
        from murmind import checkpoint

        checkpoint.save(self, path, extra, in_flight)

    def snapshot(self, extra: dict | None = None, in_flight: str = "error") -> bytes:
        """The same as save(), in memory."""
        from murmind import checkpoint

        return checkpoint.snapshot(self, extra, in_flight)

    def restore(self, src, extra: dict | None = None, strict: bool = True, seed: int | None = None) -> dict:
        """Restore a checkpoint (path or bytes) into this world, built by the same code; with `seed`, fork it."""
        from murmind import checkpoint

        return checkpoint.restore(self, src, extra, strict, seed)

    def reseed(self, seed: int) -> None:
        """Switch to another random stream from here on (skill and sensor noise, and extensions,
        observers and field updates that have `reseed(seed)`), e.g. to fork a restored checkpoint."""
        self.cfg.seed = int(seed)
        for s in self.sensors.values():
            s.reseed(self.cfg.seed)
        for f in self.fields.values():
            if hasattr(f.update, "reseed"):
                f.update.reseed(self.cfg.seed)
        for o in [*self._extensions, *self._observers]:
            if hasattr(o, "reseed"):
                o.reseed(self.cfg.seed)

    # ---- population ----------------------------------------------------------------------
    @property
    def n_alive(self) -> int:
        return int(self.alive.numpy().sum())

    def kill(self, ids) -> None:
        """Remove agents: they stop, are no longer sensed or collided with, and stay where they are."""
        a = self.alive.numpy()
        a[ids] = 0
        self.alive.assign(a)
        v = self.vel.numpy()
        v[ids] = 0.0
        self.vel.assign(v)
        self.attr.on_kill(ids)

    def spawn(self, ids, pos, skill: Skill, params, energy=None, heading=None, **attributes) -> None:
        """Bring agents (dead slots) to life at `pos` (len(ids), 2) with a skill (one for all, or one per agent) and
        per-agent params.

        Attributes are set from keyword arguments by name (e.g. energy=..., battery=...), the
        others according to their `on_spawn`. Then every extension and observer that has
        `on_spawn(world, ids)` is told (e.g. Cognition gives each newborn a fresh mind).
        """
        ids = np.asarray(ids)
        if len(ids) == 0:
            return
        p = self.pos.numpy()
        p[ids, :2] = pos
        p[ids, 2] = 0.0
        self.pos.assign(p)
        v = self.vel.numpy()
        v[ids] = 0.0
        self.vel.assign(v)
        if heading is None:
            a = np.random.default_rng(self.tick).uniform(0, 2 * np.pi, len(ids))
            heading = np.c_[np.cos(a), np.sin(a)]
        h = self.heading.numpy()
        h[ids, :2] = heading
        h[ids, 2] = 0.0
        self.heading.assign(h)
        q = np.asarray(params, np.float32)
        if q.ndim == 1:
            q = np.tile(q, (len(ids), 1))
        if isinstance(skill, (str, int, np.integer, skillkit.SkillSpec, skillkit.Composite)):
            sk = np.full(len(ids), skillkit.get(skill).runs.id)
        else:
            sk = np.array([skillkit.get(s).runs.id for s in np.atleast_1d(skill).tolist()], np.int32)
        self.set_skills(ids, sk, q)
        if energy is not None and "energy" in self.attr:
            attributes["energy"] = energy
        self.attr.on_spawn(self, ids, attributes)
        a = self.alive.numpy()
        a[ids] = 1
        self.alive.assign(a)
        for s in self.sensors.values():
            s.reset(ids)
        for o in [*self._extensions, *self._observers]:
            if hasattr(o, "on_spawn"):
                o.on_spawn(self, ids)

    def agent_state(self) -> dict[str, np.ndarray]:
        """Per-agent state for analysis or for selection outside the simulation (observer side)."""
        return {"alive": self.alive.numpy().astype(bool), "pos": self.pos.numpy()[:, :2], "skill": self.skill.numpy(),
                "params": self.params.numpy().reshape(self.n, -1), **self.attr.numpy()}
