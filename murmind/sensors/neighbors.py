"""Neighbor sensor: the agent's neighbor list as a sensor would report it, with realism options.

The query is the world's (k_i nearest within the agent's own sensing radius r_i, ordered by
distance), but a neighbor counts only if it is visible: inside the field of view, and, if
enabled, not hidden behind an obstacle box or another agent's body. Visibility is checked before
a neighbor enters the list, so occluded agents are replaced by the next visible ones. Reported
range and bearing can carry Gaussian noise.

With the default settings (full circle, no occlusion, no noise) the list is exactly the world's
neighbor list. `max_range` replaces the agents' own sensing radius as the sensor's range. With
`holding=True` the sensor also reports, per slot, the object each seen neighbor holds
(murmind.objects, -1 none): a carried object is visible on the carrier. With `override=True` the visible list (with true distances) also replaces the
world's list that the built-in skills read, so their behavior feels the sensor's limits.
"""

from __future__ import annotations

import numpy as np
import warp as wp

from murmind.grid import GridView, grid_bucket, grid_coord, grid_end
from murmind.sensors.base import Sensor, sensor_start
from murmind.sensors.geometry import BoxIndex, agents_block, body_bearing, box_index, boxes_block, in_fov


@wp.kernel
def _neighbors(count: wp.array(dtype=int), every: int, mounted: wp.array(dtype=int), alive: wp.array(dtype=int),
               seed: int, dropout: float, valid: wp.array(dtype=int),
               grid: GridView, pos: wp.array(dtype=wp.vec3), heading: wp.array(dtype=wp.vec3),
               radius: wp.array(dtype=float), max_body: float, sense_radius: wp.array(dtype=float),
               k_nearest: wp.array(dtype=int), capacity: int, max_radius: float, fixed_r: float, fov: float,
               occ_boxes: int, occ_agents: int, bidx: BoxIndex, range_std: float, bearing_std: float, override: int,
               dist: wp.array(dtype=float), ids: wp.array2d(dtype=int), rng_out: wp.array2d(dtype=float),
               bearing: wp.array2d(dtype=float), rel_heading: wp.array2d(dtype=float), n_out: wp.array(dtype=int),
               w_nbr: wp.array(dtype=int), w_dist: wp.array(dtype=float), w_count: wp.array(dtype=int)):
    i = wp.tid()
    if sensor_start(i, count, every, mounted, alive, seed, dropout, valid) == 0:
        if override != 0 and alive[i] != 0 and mounted[i] != 0 and count[0] % every == 0:
            w_count[i] = 0  # the reading dropped out: the skills see nobody this period
        return
    p = pos[i]
    h = heading[i]
    r = sense_radius[i]
    if fixed_r > 0.0:
        r = fixed_r
    k = wp.min(k_nearest[i], capacity)
    base = i * capacity
    c = int(0)
    x0 = grid_coord((p[0] - max_radius) * grid.inv)
    x1 = grid_end(x0, grid_coord((p[0] + max_radius) * grid.inv), grid.dim)
    y0 = grid_coord((p[1] - max_radius) * grid.inv)
    y1 = grid_end(y0, grid_coord((p[1] + max_radius) * grid.inv), grid.dim)
    for cy in range(y0, y1 + 1):
        for cx in range(x0, x1 + 1):
            b = grid_bucket(cx, cy, grid.dim)
            for s in range(grid.starts[b], grid.ends[b]):
                j = grid.ids[s]
                if j != i and alive[j] != 0:
                    d = wp.length(pos[j] - p)
                    if d < r:
                        slot = int(-1)
                        if c < k:
                            slot = c
                        elif d < dist[base + k - 1]:
                            slot = k - 1
                        if slot >= 0 and not in_fov(body_bearing(h, pos[j] - p), fov):
                            slot = -1
                        if slot >= 0 and occ_boxes != 0:
                            if boxes_block(p, pos[j], bidx, -1) != 0:
                                slot = -1
                        if slot >= 0 and occ_agents != 0:
                            if agents_block(grid, pos, radius, alive, p, pos[j], i, j, max_body) != 0:
                                slot = -1
                        if slot >= 0:
                            if slot == c:
                                c += 1
                            while slot > 0 and (dist[base + slot - 1] > d or (dist[base + slot - 1] == d and ids[i, slot - 1] > j)):
                                ids[i, slot] = ids[i, slot - 1]
                                dist[base + slot] = dist[base + slot - 1]
                                slot -= 1
                            ids[i, slot] = j
                            dist[base + slot] = d
    n_out[i] = c
    rng = wp.rand_init(seed + count[0], i)
    for m in range(c):
        j = ids[i, m]
        e = pos[j] - p
        rr = dist[base + m]
        br = body_bearing(h, e)
        if range_std > 0.0 or bearing_std > 0.0:
            rr = wp.max(rr + range_std * wp.randn(rng), 0.0)
            br = br + bearing_std * wp.randn(rng)
            br = br - 2.0 * wp.pi * wp.floor((br + wp.pi) / (2.0 * wp.pi))
        rng_out[i, m] = rr
        bearing[i, m] = br
        hj = heading[j]
        rel_heading[i, m] = wp.atan2(h[0] * hj[1] - h[1] * hj[0], h[0] * hj[0] + h[1] * hj[1])
        if override != 0:
            w_nbr[base + m] = j
            w_dist[base + m] = dist[base + m]
    for m in range(c, capacity):
        ids[i, m] = -1
    if override != 0:
        w_count[i] = c


@wp.kernel
def _neighbor_holding(count: wp.array(dtype=int), every: int, mounted: wp.array(dtype=int), valid: wp.array(dtype=int),
                      ids: wp.array2d(dtype=int), n_out: wp.array(dtype=int), held: wp.array(dtype=int), capacity: int,
                      out: wp.array2d(dtype=int)):
    i = wp.tid()
    if count[0] % every != 0 or mounted[i] == 0 or valid[i] == 0:
        return
    for m in range(capacity):
        h = int(-1)
        if m < n_out[i]:
            h = held[ids[i, m]]
        out[i, m] = h


class Neighbors(Sensor):
    """Outputs per slot (world neighbor capacity K): `ids`, `range` [m], `bearing` [rad, body frame],
    `heading` (neighbor heading relative to own) and `count`; with `holding`, also `holding` (the object the
    neighbor holds, -1 none)."""

    def __init__(self, fov: float = 6.283185307179586, occlude_boxes: bool = False, occlude_agents: bool = False,
                 range_noise: float = 0.0, bearing_noise: float = 0.0, override: bool = False,
                 name: str = "neighbors", rate_hz: float | None = None, dropout: float = 0.0,
                 max_range: float | None = None, holding: bool = False):
        super().__init__(name, rate_hz, None, dropout)
        self.max_range, self.holding = (float(max_range) if max_range else 0.0), holding
        assert not (override and self.max_range), "override keeps the world's own sensing radius"
        self.fov, self.occlude_boxes, self.occlude_agents = float(fov), occlude_boxes, occlude_agents
        self.range_noise, self.bearing_noise, self.override = float(range_noise), float(bearing_noise), override

    def declare(self, world) -> dict:
        k = world.cfg.neighbor_capacity
        out = {"ids": (int, (k,)), "range": (float, (k,)), "bearing": (float, (k,)), "heading": (float, (k,)),
               "count": (int, ())}
        if self.holding:
            out["holding"] = (int, (k,))
        return out

    def setup(self, world) -> None:
        assert not self.override or self.every == 1, "override needs a reading every skill period"
        self.outputs["ids"].fill_(-1)
        if self.holding:
            self.outputs["holding"].fill_(-1)
        self._dist = wp.zeros(self.n * world.cfg.neighbor_capacity, dtype=float, device=self.device)

    def ops(self, w) -> list:
        from murmind.sensors.objects import objects_of

        o = self.outputs
        ops = [(_neighbors, self.n, [*self.args(), w.sense_grid.view, w.pos, w.heading, w.radius, w.max_radius,
                                      w.sense_radius, w.k_nearest, w.cfg.neighbor_capacity, max(w.max_sense, self.max_range),
                                      self.max_range, self.fov,
                                      int(self.occlude_boxes), int(self.occlude_agents), box_index(w), self.range_noise, self.bearing_noise, int(self.override), self._dist,
                                      o["ids"], o["range"], o["bearing"], o["heading"], o["count"], w.nbr, w.nbr_dist,
                                      w.nbr_count])]
        if self.holding:
            ops.append((_neighbor_holding, self.n, [self.count, self.every, self.mounted, self.valid, o["ids"], o["count"],
                                                    objects_of(w).held, w.cfg.neighbor_capacity, o["holding"]]))
        return ops

    def describe(self, i: int, type_names: dict | None = None) -> list[dict]:
        """Agent i's visible neighbors, nearest first, e.g. for a prompt (cognition.localize turns ids into handles)."""
        if not self.read("valid")[i]:
            return []
        out = []
        for m in range(int(self.read("count")[i])):
            j = int(self.read("ids")[i, m])
            t = int(self.world.type_id[j])
            out.append({"id": j, "type": (type_names or {}).get(t, t), "range": round(float(self.read("range")[i, m]), 2),
                        "bearing_deg": round(float(np.degrees(self.read("bearing")[i, m])), 1),
                        "heading_deg": round(float(np.degrees(self.read("heading")[i, m])), 1)})
            if self.holding:
                out[-1]["holding"] = int(self.read("holding")[i, m])
        return out
