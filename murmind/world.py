"""World layer: agent state on the GPU, 2.5D disc physics, and the multi-rate step loop.

All agent properties are stored per agent (structure of arrays on the GPU), so a homogeneous
swarm is just the special case where every agent has the same values.

Rates: physics runs every tick; sensing and skills run every `physics_hz // skill_hz` ticks.
On CUDA devices one such skill period (sensing, skills and its physics ticks) is captured once
as a CUDA graph and replayed, which gives the same results with far fewer kernel launches.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import warp as wp

from murmind import ecology, metrics, sensing, skills
from murmind.ecology import EcologyConfig
from murmind.environment import Environment, repulsion_field
from murmind.grid import Grid, GridView, grid_bucket, grid_coord, grid_end
from murmind.skills import N_PARAMS, Skill, SkillParams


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
    cuda_graph: bool = True  # on CUDA devices, replay each skill period as one CUDA graph (same results, fewer launches)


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


def _ops_key(ops: list) -> tuple:
    """What a captured graph depends on: array addresses, grids and scalar arguments."""
    out = []
    for op in ops:
        for x in (op if isinstance(op[0], Grid) else (op[0], op[1], *op[2])):
            out.append(x.ptr if isinstance(x, wp.array) else x if isinstance(x, (int, float)) else id(x))
    return tuple(out)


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
        self.params = wp.zeros(n, dtype=SkillParams, device=d)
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
        nf = env.fields
        if nf is None:
            self.field_dir = wp.zeros(1, dtype=wp.vec2, device=d)
            self.field_dist = wp.zeros(1, dtype=float, device=d)
            self.field_meta = (0.0, 0.0, 1.0, 1, 1)
        else:
            self.field_dir = wp.array(nf.direction.reshape(-1, 2), dtype=wp.vec2, device=d)
            self.field_dist = wp.array(np.minimum(nf.distance, 1e9).reshape(-1), dtype=float, device=d)
            self.field_meta = (float(nf.origin[0]), float(nf.origin[1]), float(nf.cell), nf.direction.shape[2], nf.direction.shape[1])
        self.alive = wp.ones(n, dtype=int, device=d)
        eco = cfg.ecology
        self.energy = wp.full(n, eco.initial_energy if eco else 0.0, dtype=float, device=d)
        self.eaten = wp.zeros(n, dtype=float, device=d)  # resource eaten since birth
        self.age = wp.zeros(n, dtype=float, device=d)  # seconds since birth (counted when ecology is on)
        rf = env.resources
        if rf is None:
            self.res = wp.zeros(1, dtype=float, device=d)
            self.res_cap = self.res
            self.demand = wp.zeros(1, dtype=float, device=d)
            self.res_meta = (0.0, 0.0, 1.0, 1, 1)
            self.res_scale = 1.0
        else:
            cap = np.asarray(rf.capacity, np.float32)
            init = cap if rf.initial is None else np.asarray(rf.initial, np.float32)
            self.res = wp.array(init.reshape(-1), dtype=float, device=d)
            self.res_cap = wp.array(cap.reshape(-1), dtype=float, device=d)
            self.demand = wp.zeros(cap.size, dtype=float, device=d)
            self.res_meta = (float(rf.origin[0]), float(rf.origin[1]), float(rf.cell), cap.shape[1], cap.shape[0])
            self.res_scale = float(cap.max() if rf.scale is None else rf.scale)
        self.rep = wp.zeros(1, dtype=wp.vec2, device=d)
        self.rep_meta = (0.0, 0.0, 1.0, 1)
        self._build_repulsion()
        self.events: list[dict] = []  # environment changes, with their simulated time

        self.tick = 0
        self.last_sense_tick = -1  # skill status is fresh for skills assigned before this tick
        self._observers: list = []  # e.g. recorders; called after every physics tick
        self.ticks_per_skill = cfg.physics_hz // cfg.skill_hz
        self.dt = 1.0 / cfg.physics_hz
        self._tick_zero = wp.zeros(1, dtype=int, device=d)
        self._tick_dev = wp.zeros(1, dtype=int, device=d)  # current tick on the device, for captured graphs
        self._tick_dev_value = None
        self._graph_on = cfg.cuda_graph and wp.get_device(d).is_cuda
        self._graph = None
        self._graph_key = None
        if rf is not None and rf.update is not None:
            self.attach(_ResourceUpdater(self, rf))

    # ---- control -------------------------------------------------------------------------
    def set_skill(self, ids: np.ndarray | slice, skill: Skill, params) -> None:
        """Assign a skill and its parameters to a set of agents (params: (8,) or (len(ids), 8))."""
        sk = self.skill.numpy()
        pr = self.params.numpy()
        sk[ids] = int(skill)
        p = np.zeros(N_PARAMS, np.float32)
        q = np.asarray(params, np.float32)
        if q.ndim == 1:
            p[: len(q)] = q
            pr[ids] = p
        else:
            pr[ids, : q.shape[1]] = q
        self.skill.assign(sk)
        self.params.assign(pr)

    def set_skills(self, ids: np.ndarray, skill: np.ndarray, params: np.ndarray) -> None:
        """Assign a skill (len(ids),) and parameters (len(ids), <=8) to each listed agent, in one transfer."""
        if len(ids) == 0:
            return
        sk = self.skill.numpy()
        pr = self.params.numpy()
        sk[ids] = np.asarray(skill, np.int32)
        q = np.asarray(params, np.float32)
        pr[ids] = 0.0
        pr[ids, : q.shape[1]] = q
        self.skill.assign(sk)
        self.params.assign(pr)

    def assign_skills(self, skill: np.ndarray, params: np.ndarray) -> None:
        """Set every agent's skill (N,) and parameters (N, <=8) in one transfer."""
        p = np.zeros((self.n, N_PARAMS), np.float32)
        q = np.asarray(params, np.float32)
        p[:, : q.shape[1]] = q
        self.skill.assign(np.asarray(skill, np.int32))
        self.params.assign(p)

    # ---- stepping ------------------------------------------------------------------------
    # The per-tick GPU work is a list of operations: a grid build (grid, points)
    # or a kernel launch (kernel, dim, inputs). The same lists run eagerly or are captured once
    # into a CUDA graph that covers one skill period (sensing plus ticks_per_skill physics ticks).
    def _sense_ops(self, captured: bool) -> list:
        c = self.cfg
        seed = c.seed * 1_000_003
        # In a graph the tick comes from a device counter that the graph advances itself.
        seed, tick = (_wrap_i32(seed), self._tick_dev) if captured else (_wrap_i32(seed + self.tick), self._tick_zero)
        ops = [(self.sense_grid, self.pos),
               (sensing.find_neighbors, self.n, [self.sense_grid.view, self.pos, self.n, self.sense_radius, self.k_nearest, c.neighbor_capacity, self.max_sense, self.nbr, self.nbr_dist, self.nbr_count, self.alive]),
               (skills.run_skills, self.n, [self.pos, self.vel, self.heading, self.skill, self.params, self.nbr, self.nbr_dist, self.nbr_count, c.neighbor_capacity, c.half_size, seed, tick, self.field_dir, self.field_dist, *self.field_meta, self.rep, *self.rep_meta, self.res, *self.res_meta, self.res_scale, self.alive, self.v_des, self.status, self.turn_rate, 1.0 / c.skill_hz, self.heading_next]),
               (copy_vec3, self.n, [self.heading_next, self.heading])]
        if c.ecology is not None:
            ops += self._ecology_ops(1.0 / c.skill_hz)
        return ops

    def _ecology_ops(self, dt: float) -> list:
        e = self.cfg.ecology
        want = e.intake_rate * dt
        ops = []
        if self.env.resources is not None:
            ops.append((ecology.ask, self.n, [self.pos, self.alive, *self.res_meta, want, self.demand]))
        ops.append((ecology.feed, self.n, [self.pos, self.vel, self.alive, self.res, self.demand, *self.res_meta, want,
                                           e.base_cost, e.move_cost, e.max_energy, dt, self.energy, self.eaten, self.age,
                                           self.v_des]))
        if self.env.resources is not None:
            ops.append((ecology.regrow, self.res.shape[0], [self.res, self.res_cap, self.demand, self.env.resources.regrow, dt]))
        return ops

    def _physics_ops(self) -> list:
        c = self.cfg
        return [(self.phys_grid, self.pos),
                (contact_forces, self.n, [self.phys_grid.view, self.pos, self.vel, self.radius, self.mass, self.v_des, self.max_radius, c.k_contact, c.c_contact, c.k_drive, c.ground_damping, c.half_size, self.boxes, self.box_active, self.n_boxes, self.alive, self.force]),
                (integrate, self.n, [self.pos, self.vel, self.force, self.mass, self.dt])]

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
        while self.tick < end:
            if self.tick + self.ticks_per_skill <= end and self._graph_fits():
                self._launch_period()
                continue
            if self.tick % self.ticks_per_skill == 0:
                self._sense_and_act()
            self._physics()
            self.tick += 1
            for o in self._observers:
                o.on_tick(self)

    # ---- CUDA graph ----------------------------------------------------------------------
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

    def _launch_period(self) -> None:
        k = self.ticks_per_skill
        sense, phys = self._sense_ops(True), self._physics_ops()
        key = _ops_key(sense + phys)
        if self._graph is None or key != self._graph_key:
            if not self._capture(sense, phys, key):
                return  # graphs turned off; the caller's loop goes on tick by tick
        if self._tick_dev_value != self.tick:
            self._tick_dev.assign(np.array([self.tick], np.int32))
        self.last_sense_tick = self.tick
        wp.capture_launch(self._graph)
        self.tick += k
        self._tick_dev_value = self.tick
        for o in self._observers:
            if self.tick % o.every == 0:
                o.on_tick(self)

    def _capture(self, sense: list, phys: list, key: tuple) -> bool:
        self._graph = None
        try:
            with wp.ScopedCapture(device=self.cfg.device) as cap:
                self._run(sense + phys * self.ticks_per_skill + [(advance_tick, 1, [self._tick_dev, self.ticks_per_skill])])
        except Exception as e:  # noqa: BLE001
            warnings.warn(f"CUDA graph capture failed, stepping without graphs: {e}")
            self._graph_on = False
            return False
        self._graph, self._graph_key = cap.graph, key
        self._tick_dev_value = None
        return True

    def set_box_active(self, index: int, active: bool) -> None:
        """Switch an obstacle on or off during the run (the environment changes)."""
        self.env.active[index] = active
        a = self.box_active.numpy()
        a[index] = int(active)
        self.box_active.assign(a)
        self._build_repulsion()
        self.events.append({"time": self.time, "type": "box_active", "index": int(index), "active": bool(active)})

    def _build_repulsion(self) -> None:
        """Obstacle-avoidance grid used by FLOCK (its w_obstacle parameter); rebuilt when boxes switch."""
        if not self.n_boxes or not self.env.active.any():
            self.rep = wp.zeros(1, dtype=wp.vec2, device=self.cfg.device)
            self.rep_meta = (0.0, 0.0, 1.0, 1)
            return
        f, origin, cell = repulsion_field(self.cfg.half_size, self.env.boxes, self.env.active)
        self.rep = wp.array(f.reshape(-1, 2), dtype=wp.vec2, device=self.cfg.device)
        self.rep_meta = (float(origin[0]), float(origin[1]), float(cell), f.shape[0])

    def set_resource_capacity(self, capacity: np.ndarray) -> None:
        """Change how much each resource cell can hold (the environment changes during the run)."""
        self.res_cap.assign(np.asarray(capacity, np.float32).reshape(-1))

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

    def spawn(self, ids, pos, skill: Skill, params, energy=None, heading=None) -> None:
        """Bring agents (dead slots) to life at `pos` (len(ids), 2) with a skill and per-agent params."""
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
        self.set_skills(ids, np.full(len(ids), int(skill)), q)
        for arr, val in ((self.energy, energy), (self.eaten, 0.0), (self.age, 0.0)):
            x = arr.numpy()
            x[ids] = (self.cfg.ecology.initial_energy if self.cfg.ecology else 0.0) if val is None else val
            arr.assign(x)
        a = self.alive.numpy()
        a[ids] = 1
        self.alive.assign(a)

    def agent_state(self) -> dict[str, np.ndarray]:
        """Per-agent state for analysis or for selection outside the simulation (observer side)."""
        return {"alive": self.alive.numpy().astype(bool), "pos": self.pos.numpy()[:, :2], "energy": self.energy.numpy(),
                "eaten": self.eaten.numpy(), "age": self.age.numpy(), "skill": self.skill.numpy(),
                "params": self.params.numpy().reshape(self.n, -1)}


class _ResourceUpdater:
    """Applies a time-varying resource field: calls `field.update(t, dt)` `update_hz` times per second."""

    def __init__(self, world: World, field):
        self.field = field
        self.every = max(1, round(world.cfg.physics_hz / field.update_hz))

    def on_tick(self, world: World) -> None:
        if world.tick > 0 and world.tick % self.every == 0:
            world.set_resource_capacity(self.field.update(world.time, self.every * world.dt))
