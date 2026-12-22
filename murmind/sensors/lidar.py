"""Range finder: a planar lidar (or a ring of proximity sensors) as N beams over a field of view.

Each beam returns the distance from the agent's center to the first obstacle box, arena wall,
other agent's body (a disc) or object (murmind.objects) along it, or `max_range` when nothing is hit. Beams are spread over
`fov` around the heading: the whole circle (beam 0 straight ahead, counterclockwise) or, for a
narrower fov, from -fov/2 to +fov/2. Each beam is its own GPU thread: it looks up the boxes
(through the box index) and the other agents (through the world's sensing grid) near its own
ray, so the cost grows with the beams and the local density, not with the swarm.

Noise: Gaussian on each return (`noise`), each beam can lose its return (`beam_dropout`, reads
`max_range`), and the whole scan can drop out (`dropout`).
"""

from __future__ import annotations

import numpy as np
import warp as wp

from murmind.grid import GridView, grid_bucket, grid_coord, grid_end
from murmind.sensors.base import GaussianNoise, Sensor, sensor_start
from murmind.sensors.geometry import BoxIndex, box_cell, box_first, box_index, ray_box, ray_disc, ray_walls


@wp.kernel
def _scan(count: wp.array(dtype=int), every: int, mounted: wp.array(dtype=int), alive: wp.array(dtype=int),
          seed: int, dropout: float, valid: wp.array(dtype=int),
          grid: GridView, pos: wp.array(dtype=wp.vec3), heading: wp.array(dtype=wp.vec3),
          radius: wp.array(dtype=float), max_radius: float, see_agents: int, bidx: BoxIndex, half_size: float,
          n_beams: int, fov: float, max_range: float, std: float, rel: float, beam_drop: float,
          ranges: wp.array2d(dtype=float)):
    tid = wp.tid()  # one thread per beam
    i = tid // n_beams
    b = tid - i * n_beams
    if sensor_start(i, count, every, mounted, alive, seed, dropout, valid) == 0:
        return
    p = pos[i]
    h = heading[i]
    ang = wp.atan2(h[1], h[0])
    if fov >= 2.0 * wp.pi - 1.0e-6:
        ang = ang + float(b) * 2.0 * wp.pi / float(n_beams)
    elif n_beams > 1:
        ang = ang - 0.5 * fov + float(b) * fov / float(n_beams - 1)
    dx = wp.cos(ang)
    dy = wp.sin(ang)
    t = wp.min(max_range, ray_walls(p[0], p[1], dx, dy, half_size))
    # boxes that overlap the bounding box of the ray
    qx = wp.min(p[0], p[0] + t * dx)
    qy = wp.min(p[1], p[1] + t * dy)
    cx0 = box_cell(qx, bidx)
    cx1 = box_cell(wp.max(p[0], p[0] + t * dx), bidx)
    cy0 = box_cell(qy, bidx)
    cy1 = box_cell(wp.max(p[1], p[1] + t * dy), bidx)
    for cy in range(cy0, cy1 + 1):
        for cx in range(cx0, cx1 + 1):
            cc = cy * bidx.dim + cx
            for s in range(bidx.starts[cc], bidx.starts[cc + 1]):
                k = bidx.ids[s]
                if bidx.active[k] != 0:
                    bx = bidx.boxes[k]
                    if box_first(bx, qx, qy, cx, cy, bidx):
                        t = wp.min(t, ray_box(p[0], p[1], dx, dy, bx))
    # other agents' bodies near the (now possibly shorter) ray
    if see_agents != 0:
        ex = p[0] + t * dx
        ey = p[1] + t * dy
        x0 = grid_coord((wp.min(p[0], ex) - max_radius) * grid.inv)
        x1 = grid_end(x0, grid_coord((wp.max(p[0], ex) + max_radius) * grid.inv), grid.dim)
        y0 = grid_coord((wp.min(p[1], ey) - max_radius) * grid.inv)
        y1 = grid_end(y0, grid_coord((wp.max(p[1], ey) + max_radius) * grid.inv), grid.dim)
        for cy in range(y0, y1 + 1):
            for cx in range(x0, x1 + 1):
                bk = grid_bucket(cx, cy, grid.dim)
                for s in range(grid.starts[bk], grid.ends[bk]):
                    j = grid.ids[s]
                    if j != i and alive[j] != 0:
                        c = pos[j]
                        t = wp.min(t, ray_disc(p[0], p[1], dx, dy, c[0], c[1], radius[j]))
    if std > 0.0 or rel > 0.0 or beam_drop > 0.0:
        rng = wp.rand_init(seed + count[0], tid)
        u = wp.randf(rng)
        z = wp.randn(rng)
        if u < beam_drop:
            t = max_range
        elif t < max_range:
            t = wp.clamp(t + (std + rel * t) * z, 0.0, max_range)
    ranges[i, b] = t


class Lidar(Sensor):
    """2D lidar / proximity ring. Output: `ranges` (n_beams,) [m]."""

    def __init__(self, n_beams: int = 32, max_range: float = 8.0, fov: float = 6.283185307179586,
                 see_agents: bool = True, name: str = "lidar", rate_hz: float | None = None,
                 noise: GaussianNoise | None = None, beam_dropout: float = 0.0, dropout: float = 0.0):
        super().__init__(name, rate_hz, noise, dropout)
        self.n_beams, self.max_range, self.fov = n_beams, float(max_range), float(fov)
        self.see_agents, self.beam_dropout = see_agents, float(beam_dropout)

    def declare(self, world) -> dict:
        return {"ranges": (float, (self.n_beams,))}

    def angles(self):
        """Beam angles in the body frame."""
        if self.fov >= 2 * np.pi - 1e-6:
            return np.arange(self.n_beams) * 2 * np.pi / self.n_beams
        return np.linspace(-self.fov / 2, self.fov / 2, self.n_beams) if self.n_beams > 1 else np.zeros(1)

    def ops(self, w) -> list:
        return [*self._ops(w), *self._object_ops(w)]

    def _object_ops(self, w) -> list:
        if w.objects is None:
            return []
        from murmind.sensors.objects import lidar_objects

        return [(lidar_objects, self.n * self.n_beams, [*self.args(), w.objects.view, w.pos, w.heading, self.n_beams,
                                                         self.fov, self.max_range, self.noise.std, self.noise.rel,
                                                         self.outputs["ranges"]])]

    def describe(self, i: int, sectors: int = 8) -> list[dict]:
        """Agent i's scan for a prompt: the nearest return in each of `sectors` directions (body frame,
        counterclockwise from straight ahead), and the nearest overall."""
        if not self.read("valid")[i]:
            return []
        r = self.read("ranges")[i]
        a = np.degrees(self.angles())
        a = (a + 180.0) % 360.0 - 180.0
        if self.fov >= 2 * np.pi - 1e-6:
            edges = (np.arange(sectors) * 360.0 / sectors)
            sec = np.round(((a % 360.0) / (360.0 / sectors))).astype(int) % sectors
            centers = (edges + 180.0) % 360.0 - 180.0
        else:
            lo, hi = -np.degrees(self.fov) / 2, np.degrees(self.fov) / 2
            sectors = min(sectors, len(r))
            w = (hi - lo) / sectors
            sec = np.clip(((a - lo) / w).astype(int), 0, sectors - 1)
            centers = lo + (np.arange(sectors) + 0.5) * w
        out = []
        for k in range(sectors):
            m = sec == k
            if m.any():
                out.append({"bearing_deg": round(float(centers[k]), 1), "range": round(float(r[m].min()), 2),
                            "clear": bool(r[m].min() >= self.max_range)})
        j = int(np.argmin(r))
        out.append({"nearest": True, "bearing_deg": round(float(a[j]), 1), "range": round(float(r[j]), 2)})
        return out

    def _ops(self, w) -> list:
        return [(_scan, self.n * self.n_beams, [*self.args(), w.sense_grid.view, w.pos, w.heading, w.radius, w.max_radius,
                                 int(self.see_agents), box_index(w), w.cfg.half_size, self.n_beams,
                                 self.fov, self.max_range, self.noise.std, self.noise.rel, self.beam_dropout,
                                 self.outputs["ranges"]])]
