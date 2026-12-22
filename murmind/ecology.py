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
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import warp as wp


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
def ask(pos: wp.array(dtype=wp.vec3), alive: wp.array(dtype=int), x0: float, y0: float, cell: float, w: int, h: int,
        want: float, demand: wp.array(dtype=float)):
    i = wp.tid()
    if alive[i] == 0:
        return
    p = pos[i]
    cx = wp.clamp(int((p[0] - x0) / cell), 0, w - 1)
    cy = wp.clamp(int((p[1] - y0) / cell), 0, h - 1)
    wp.atomic_add(demand, cy * w + cx, want)


@wp.kernel
def feed(pos: wp.array(dtype=wp.vec3), vel: wp.array(dtype=wp.vec3), alive: wp.array(dtype=int),
         res: wp.array(dtype=float), demand: wp.array(dtype=float), x0: float, y0: float, cell: float, w: int, h: int,
         want: float, base_cost: float, move_cost: float, max_energy: float, dt: float,
         energy: wp.array(dtype=float), eaten: wp.array(dtype=float), age: wp.array(dtype=float),
         v_des: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    if alive[i] == 0:
        return
    p = pos[i]
    gain = float(0.0)
    if w > 1:
        cx = wp.clamp(int((p[0] - x0) / cell), 0, w - 1)
        cy = wp.clamp(int((p[1] - y0) / cell), 0, h - 1)
        k = cy * w + cx
        d = demand[k]
        if d > 0.0:
            gain = want * wp.min(1.0, res[k] / d)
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
