"""Ecology: resources in the environment and energy in the agents.

A resource field is a grid. Each cell holds an amount that agents standing on it eat and that
grows back toward the cell's capacity. Agents on the same cell share what is there in
proportion to how much each asks for. An agent gains energy by eating and spends it to live and
to move (the cost grows with the square of its speed); when its energy runs out it dies. All
of this runs on the GPU at the skill rate. Who is born, and with which traits, is decided
elsewhere (see murmind.evolution), so the selection rule stays the user's choice.

Agents sense resources only where they stand (FORAGE samples the cells around itself).

The capacity may change during the run: give the field an `update(t, dt)` that returns the new
capacity, and the world applies it `update_hz` times per second. `random_resources` is one such
field, continuous in space and time, with a spatial scale, a time scale and a fixed total.

The ecology is a plugin built on attributes and fields (murmind.attributes, murmind.fields):
`Ecology.install` adds the per-agent attributes energy, eaten, age and generation, and the
fields "resource" (the amount in each cell, writable: agents eat it) and "resource_capacity"
(time-varying if the ResourceField has an update). Its kernels run at the skill rate after the
skills. A World built with `WorldConfig(ecology=...)` or `Environment(resources=...)` installs
it by itself.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import warp as wp

from murmind import registry
from murmind.fields import Field, FieldGrid, FieldView, field_cell


@dataclass
class ResourceField:
    capacity: np.ndarray  # (H, W) most a cell can hold
    origin: tuple[float, float]  # world coordinates of the lower-left corner of cell (0, 0)
    cell: float
    regrow: float = 0.02  # per second, as a fraction of what is missing
    initial: np.ndarray | None = None  # (H, W) amount at the start; default full
    update: Callable[[float, float], np.ndarray] | None = None  # (time, dt) -> new capacity (H, W)
    update_hz: float = 1.0
    scale: float | None = None  # amount FORAGE counts as plenty (slowing on food); default the largest capacity

    @property
    def total(self) -> float:
        return float(self.capacity.sum())


@dataclass
class EcologyConfig:
    intake_rate: float = 1.0  # most an agent can eat per second
    base_cost: float = 0.05  # energy per second to stay alive
    move_cost: float = 0.2  # energy per second per (m/s)^2 of speed
    max_energy: float = 10.0
    initial_energy: float = 2.0


def uniform_resources(half_size: float, total: float, cell: float = 1.0, regrow: float = 0.02) -> ResourceField:
    n = int(np.ceil(2 * half_size / cell))
    cap = np.full((n, n), total / (n * n), np.float32)
    return ResourceField(cap, (-half_size, -half_size), cell, regrow)


def random_resources(half_size: float, total: float, length: float, period: float | None = None, cover: float = 0.25,
                     contrast: float = 4.0, cell: float = 1.0, regrow: float = 0.02, update_hz: float = 1.0,
                     seed: int = 0) -> ResourceField:
    """A continuous random resource field with a fixed total.

    z is a smooth Gaussian random field: `length` [m] is its smoothing scale (the size of rich and
    poor areas) and `period` [s] how fast it changes (each Fourier mode is an Ornstein-Uhlenbeck
    process with this correlation time; None keeps the field fixed). The capacity is a logistic
    function of z, rich on a fraction `cover` of the area, with `contrast` setting how sharp the
    edges are (0 gives a uniform field), and is scaled so that it always sums to `total`.
    """
    rng = np.random.default_rng(seed)
    n = int(np.ceil(2 * half_size / cell))
    m = 2 * n  # generated on a larger periodic grid and cropped, so rich areas do not wrap at the walls
    k = 2 * np.pi * np.sqrt(np.fft.fftfreq(m, cell)[:, None] ** 2 + np.fft.rfftfreq(m, cell)[None, :] ** 2)
    filt = np.exp(-0.5 * (k * length) ** 2)
    filt[0, 0] = 0.0

    def noise():
        return rng.standard_normal(filt.shape) + 1j * rng.standard_normal(filt.shape)

    state = {"a": noise()}

    def capacity() -> np.ndarray:
        z = np.fft.irfft2(state["a"] * filt, s=(m, m))[:n, :n]
        z = (z - z.mean()) / max(z.std(), 1e-9)
        c = 1.0 / (1.0 + np.exp(-contrast * (z - np.quantile(z, 1.0 - cover))))
        return (c * (total / c.sum())).astype(np.float32)

    def update(t: float, dt: float) -> np.ndarray:
        rho = np.exp(-dt / period)
        state["a"] = rho * state["a"] + np.sqrt(1.0 - rho * rho) * noise()
        field.capacity = capacity()
        return field.capacity

    def state_dict() -> dict:  # for checkpoints (murmind.checkpoint)
        return {"a": state["a"], "rng": rng.bit_generator.state}

    def load_state_dict(d: dict) -> None:
        state["a"] = np.asarray(d["a"])
        rng.bit_generator.state = d["rng"]
        field.capacity = capacity()

    def reseed(s: int) -> None:
        rng.bit_generator.state = np.random.default_rng([seed, s]).bit_generator.state

    update.state_dict, update.load_state_dict, update.reseed = state_dict, load_state_dict, reseed
    cap = capacity()
    field = ResourceField(cap, (-half_size, -half_size), cell, regrow, update=update if period else None,
                          update_hz=update_hz, scale=float(np.quantile(cap, 1.0 - cover / 2)))
    return field


def patchy_resources(half_size: float, total: float, patches: int = 8, radius: float = 8.0, cell: float = 1.0,
                     regrow: float = 0.02, seed: int = 0, margin: float = 5.0) -> ResourceField:
    """The same total amount concentrated in `patches` discs of `radius` at random places."""
    rng = np.random.default_rng(seed)
    n = int(np.ceil(2 * half_size / cell))
    c = -half_size + (np.arange(n) + 0.5) * cell
    X, Y = np.meshgrid(c, c)
    mask = np.zeros((n, n), bool)
    centers = []
    lim = half_size - radius - margin
    for _ in range(patches):
        for _ in range(200):  # keep patches apart
            q = rng.uniform(-lim, lim, 2)
            if all(np.hypot(*(q - o)) > 2.2 * radius for o in centers):
                break
        centers.append(q)
        mask |= np.hypot(X - q[0], Y - q[1]) < radius
    cap = np.where(mask, 1.0, 0.0).astype(np.float32)
    cap *= total / cap.sum()
    return ResourceField(cap, (-half_size, -half_size), cell, regrow)


@wp.kernel
def ask(pos: wp.array(dtype=wp.vec3), alive: wp.array(dtype=int), res: FieldView, want: float,
        demand: wp.array(dtype=float)):
    i = wp.tid()
    if alive[i] == 0:
        return
    p = pos[i]
    wp.atomic_add(demand, field_cell(res.x0, res.y0, res.cell, res.w, res.h, p[0], p[1]), want)


@wp.kernel
def feed(pos: wp.array(dtype=wp.vec3), vel: wp.array(dtype=wp.vec3), alive: wp.array(dtype=int), res: FieldView,
         demand: wp.array(dtype=float), want: float, base_cost: float, move_cost: float, max_energy: float, dt: float,
         energy: wp.array(dtype=float), eaten: wp.array(dtype=float), age: wp.array(dtype=float),
         v_des: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    if alive[i] == 0:
        return
    p = pos[i]
    gain = float(0.0)
    if res.w > 1:
        k = field_cell(res.x0, res.y0, res.cell, res.w, res.h, p[0], p[1])
        d = demand[k]
        if d > 0.0:
            gain = want * wp.min(1.0, res.data[k] / d)
    v = vel[i]
    e = energy[i] + gain - (base_cost + move_cost * wp.dot(v, v)) * dt
    eaten[i] = eaten[i] + gain
    age[i] = age[i] + dt
    if e <= 0.0:
        alive[i] = 0
        e = 0.0
        vel[i] = wp.vec3(0.0, 0.0, 0.0)
        v_des[i] = wp.vec3(0.0, 0.0, 0.0)
    energy[i] = wp.min(e, max_energy)


@wp.kernel
def regrow(res: wp.array(dtype=float), cap: wp.array(dtype=float), demand: wp.array(dtype=float), rate: float,
           dt: float):
    k = wp.tid()
    r = res[k] - wp.min(res[k], demand[k])
    res[k] = r + rate * (cap[k] - r) * dt
    demand[k] = 0.0


@registry.register("extension", "ecology")
class Ecology:
    """Energy in the agents (attributes) and resources in the environment (fields), as one plugin.

    Either part may be absent: without a config agents have no energy (they never die), and
    without resources there is nothing to eat (agents only spend energy).
    """

    def __init__(self, config: EcologyConfig | None = None, resources: ResourceField | None = None):
        self.config, self.resources = config, resources
        self.demand = None

    def install(self, world) -> None:
        e, rf = self.config, self.resources
        d = world.cfg.device
        if rf is not None:
            cap = np.asarray(rf.capacity, np.float32)
            grid = FieldGrid(rf.origin, rf.cell, cap.shape)
            init = cap if rf.initial is None else np.asarray(rf.initial, np.float32)
            self.res = world.add_field("resource", grid, init=init, writable=True,
                                       description="amount of resource in each cell; agents eat it")
            self.cap = world.add_field("resource_capacity", grid, init=cap, update=rf.update, update_hz=rf.update_hz,
                                       description="most a cell can hold; the resource grows back toward it")
            self.demand = wp.zeros(cap.size, dtype=float, device=d)
            world.res_scale = float(cap.max() if rf.scale is None else rf.scale)
        else:
            self.res = Field("resource", FieldGrid((0.0, 0.0), 1.0, (1, 1)), device=d)  # nothing to eat
            self.demand = wp.zeros(1, dtype=float, device=d)
        if e is not None:
            world.add_attribute("energy", wp.float32, e.initial_energy, record=False, record_dtype=np.float16,
                                description="energy; the agent dies when it runs out")
            world.add_attribute("eaten", wp.float32, 0.0, record=False, description="resource eaten since birth")
            world.add_attribute("age", wp.float32, 0.0, record=False, description="seconds since birth")
            world.add_attribute("generation", **GENERATION)

    def sense_ops(self, world) -> list:
        e = self.config
        if e is None:
            return []
        dt = 1.0 / world.cfg.skill_hz
        want = e.intake_rate * dt
        a = world.attr
        ops = []
        if self.resources is not None:
            ops.append((ask, world.n, [world.pos, world.alive, self.res.view, want, self.demand]))
        ops.append((feed, world.n, [world.pos, world.vel, world.alive, self.res.view, self.demand, want, e.base_cost,
                                    e.move_cost, e.max_energy, dt, a["energy"], a["eaten"], a["age"], world.v_des]))
        if self.resources is not None:
            ops.append((regrow, self.res.data.shape[0], [self.res.data, self.cap.data, self.demand, self.resources.regrow, dt]))
        return ops


GENERATION = dict(dtype=wp.int32, default=0, record=False, description="number of ancestors (see murmind.evolution)")

registry.register("field", "uniform_resources", uniform_resources)
registry.register("field", "random_resources", random_resources)
registry.register("field", "patchy_resources", patchy_resources)
