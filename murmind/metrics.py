"""Collective-behavior metrics, computed on the observer side.

These use the global state and are for measurement only: they are never part of any agent's
observation.
"""

from __future__ import annotations

import numpy as np
import warp as wp


@wp.kernel
def _sums(
    pos: wp.array(dtype=wp.vec3),
    vel: wp.array(dtype=wp.vec3),
    alive: wp.array(dtype=int),
    out: wp.array(dtype=float),  # [sum ux, sum uy, sum speed, n moving, sum x, sum y, n alive]
):
    i = wp.tid()
    if alive[i] == 0:
        return
    wp.atomic_add(out, 6, 1.0)
    v = vel[i]
    s = wp.length(v)
    if s > 1.0e-3:
        wp.atomic_add(out, 0, v[0] / s)
        wp.atomic_add(out, 1, v[1] / s)
        wp.atomic_add(out, 3, 1.0)
    wp.atomic_add(out, 2, s)
    wp.atomic_add(out, 4, pos[i][0])
    wp.atomic_add(out, 5, pos[i][1])


@wp.kernel
def _local_order(
    vel: wp.array(dtype=wp.vec3),
    nbr: wp.array(dtype=int),
    nbr_count: wp.array(dtype=int),
    capacity: int,
    out: wp.array(dtype=float),  # [sum of local order, agents counted]
):
    # alignment of an agent with its own neighbors: |mean unit velocity of self + neighbors|
    i = wp.tid()
    c = nbr_count[i]
    if c == 0:
        return
    u = wp.vec3(0.0, 0.0, 0.0)
    v = vel[i]
    if wp.length(v) > 1.0e-3:
        u = u + wp.normalize(v)
    for m in range(c):
        w = vel[nbr[i * capacity + m]]
        if wp.length(w) > 1.0e-3:
            u = u + wp.normalize(w)
    wp.atomic_add(out, 0, wp.length(u) / float(c + 1))
    wp.atomic_add(out, 1, 1.0)


class Metrics:
    def __init__(self, n: int, device: str):
        self.n = n
        self.buf = wp.zeros(7, dtype=float, device=device)
        self.lbuf = wp.zeros(2, dtype=float, device=device)
        self.device = device

    def compute(self, pos, vel, nbr=None, nbr_count=None, capacity: int = 0, alive=None) -> dict[str, float]:
        if alive is None:
            alive = wp.ones(self.n, dtype=int, device=self.device)
        self.buf.zero_()
        wp.launch(_sums, dim=self.n, inputs=[pos, vel, alive, self.buf], device=self.device)
        s = self.buf.numpy().astype(np.float64)
        moving = max(s[3], 1.0)
        extra = {}
        if nbr is not None:
            self.lbuf.zero_()
            wp.launch(_local_order, dim=self.n, inputs=[vel, nbr, nbr_count, capacity, self.lbuf], device=self.device)
            lo = self.lbuf.numpy().astype(np.float64)
            # local order: 1 when every agent moves with its neighbors; ~1/sqrt(k+1) for random headings
            extra["local_order"] = float(lo[0] / max(lo[1], 1.0))
        return {
            **extra,
            # polarization: 1 when all agents move in the same direction, ~0 when headings are random
            "polarization": float(np.hypot(s[0], s[1]) / moving),
            "mean_speed": float(s[2] / max(s[6], 1.0)),
            "alive": int(s[6]),
        }
