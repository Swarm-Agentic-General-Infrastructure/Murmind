"""Semantic camera: the list of things an agent can see, for a foundation model's observation (O2).

Entities are other agents (with their type), obstacle boxes (at their nearest point) and objects
(murmind.objects, at their nearest point, with their type). An
entity is listed if it is within `max_range`, inside the field of view and, if enabled, not
hidden behind a box or another agent's body. The list holds the `k` nearest visible entities,
nearest first, with range and bearing (body frame, counterclockwise) that can carry noise.
`describe(i)` turns one agent's list into plain dicts for a prompt.
"""

from __future__ import annotations

import numpy as np
import warp as wp

from murmind.grid import GridView, grid_bucket, grid_coord, grid_end
from murmind.sensors.base import Sensor, sensor_start
from murmind.sensors.geometry import (BoxIndex, agents_block, body_bearing, box_cell, box_distance, box_first, box_index,
                                      boxes_block, in_fov)

AGENT = 0
BOX = 1
OBJECT = 2


@wp.func
def _insert(i: int, k: int, c: int, d: float, kind: int, ident: int, dist: wp.array2d(dtype=float),
            kinds: wp.array2d(dtype=int), idents: wp.array2d(dtype=int)):
    """Insert into the sorted list of length c (capacity k); returns the new length."""
    slot = c
    n = c
    if c < k:
        n = c + 1
    else:
        slot = k - 1
    while slot > 0 and dist[i, slot - 1] > d:
        dist[i, slot] = dist[i, slot - 1]
        kinds[i, slot] = kinds[i, slot - 1]
        idents[i, slot] = idents[i, slot - 1]
        slot -= 1
    dist[i, slot] = d
    kinds[i, slot] = kind
    idents[i, slot] = ident
    return n


@wp.kernel
def _look(count: wp.array(dtype=int), every: int, mounted: wp.array(dtype=int), alive: wp.array(dtype=int),
          seed: int, dropout: float, valid: wp.array(dtype=int),
          grid: GridView, pos: wp.array(dtype=wp.vec3), heading: wp.array(dtype=wp.vec3),
          radius: wp.array(dtype=float), max_body: float, type_id: wp.array(dtype=int),
          bidx: BoxIndex, k: int, fov: float, max_range: float, see_boxes: int, occ_boxes: int, occ_agents: int,
          range_std: float, bearing_std: float,
          dist: wp.array2d(dtype=float), kinds: wp.array2d(dtype=int), idents: wp.array2d(dtype=int),
          types: wp.array2d(dtype=int), rng_out: wp.array2d(dtype=float), bearing: wp.array2d(dtype=float),
          n_out: wp.array(dtype=int)):
    i = wp.tid()
    if sensor_start(i, count, every, mounted, alive, seed, dropout, valid) == 0:
        return
    p = pos[i]
    h = heading[i]
    c = int(0)
    if see_boxes != 0:
        qx = p[0] - max_range
        qy = p[1] - max_range
        cx0 = box_cell(qx, bidx)
        cx1 = box_cell(p[0] + max_range, bidx)
        cy0 = box_cell(qy, bidx)
        cy1 = box_cell(p[1] + max_range, bidx)
        for cy in range(cy0, cy1 + 1):
            for cx in range(cx0, cx1 + 1):
                cc = cy * bidx.dim + cx
                for s in range(bidx.starts[cc], bidx.starts[cc + 1]):
                    b = bidx.ids[s]
                    bx = bidx.boxes[b]
                    if bidx.active[b] != 0 and box_first(bx, qx, qy, cx, cy, bidx):
                        d = box_distance(p, bx)
                        if d < max_range and (c < k or d < dist[i, k - 1]):
                            q = wp.vec3(wp.clamp(p[0], bx[0], bx[2]), wp.clamp(p[1], bx[1], bx[3]), 0.0)
                            ok = d < 1.0e-6 or in_fov(body_bearing(h, q - p), fov)
                            if ok and occ_boxes != 0:
                                ok = boxes_block(p, q, bidx, b) == 0
                            if ok and occ_agents != 0:
                                ok = agents_block(grid, pos, radius, alive, p, q, i, -1, max_body) == 0
                            if ok:
                                c = _insert(i, k, c, d, 1, b, dist, kinds, idents)
    x0 = grid_coord((p[0] - max_range) * grid.inv)
    x1 = grid_end(x0, grid_coord((p[0] + max_range) * grid.inv), grid.dim)
    y0 = grid_coord((p[1] - max_range) * grid.inv)
    y1 = grid_end(y0, grid_coord((p[1] + max_range) * grid.inv), grid.dim)
    gx = grid_coord(p[0] * grid.inv)
    gy = grid_coord(p[1] * grid.inv)
    n_ring = wp.max(wp.max(gx - x0, x1 - gx), wp.max(gy - y0, y1 - gy))
    cell = 1.0 / grid.inv
    for r in range(n_ring + 1):  # rings of cells outward, so the search can stop early
        if c == k and float(r - 1) * cell > dist[i, k - 1]:
            break  # the list is full of entities nearer than this ring
        for cy in range(wp.max(y0, gy - r), wp.min(y1, gy + r) + 1):
            for cx in range(wp.max(x0, gx - r), wp.min(x1, gx + r) + 1):
                if wp.max(wp.abs(cx - gx), wp.abs(cy - gy)) == r:
                    bk = grid_bucket(cx, cy, grid.dim)
                    for s in range(grid.starts[bk], grid.ends[bk]):
                        j = grid.ids[s]
                        if j != i and alive[j] != 0:
                            e = pos[j] - p
                            d = wp.length(e)
                            if d < max_range and (c < k or d < dist[i, k - 1]):
                                ok = in_fov(body_bearing(h, e), fov)
                                if ok and occ_boxes != 0:
                                    ok = boxes_block(p, pos[j], bidx, -1) == 0
                                if ok and occ_agents != 0:
                                    ok = agents_block(grid, pos, radius, alive, p, pos[j], i, j, max_body) == 0
                                if ok:
                                    c = _insert(i, k, c, d, 0, j, dist, kinds, idents)
    n_out[i] = c
    rng = wp.rand_init(seed + count[0], i)
    for m in range(c):
        e = wp.vec3(0.0, 0.0, 0.0)
        t = int(-1)
        if kinds[i, m] == 0:
            j = idents[i, m]
            e = pos[j] - p
            t = type_id[j]
        else:
            bx = bidx.boxes[idents[i, m]]
            e = wp.vec3(wp.clamp(p[0], bx[0], bx[2]) - p[0], wp.clamp(p[1], bx[1], bx[3]) - p[1], 0.0)
        rr = dist[i, m]
        br = body_bearing(h, e)
        if range_std > 0.0 or bearing_std > 0.0:
            rr = wp.max(rr + range_std * wp.randn(rng), 0.0)
            br = br + bearing_std * wp.randn(rng)
            br = br - 2.0 * wp.pi * wp.floor((br + wp.pi) / (2.0 * wp.pi))
        types[i, m] = t
        rng_out[i, m] = rr
        bearing[i, m] = br
    for m in range(c, k):
        kinds[i, m] = -1
        idents[i, m] = -1
        types[i, m] = -1


class SemanticCamera(Sensor):
    """Outputs per slot (k): `kind` (-1 empty, 0 agent, 1 box, 2 object), `id` (agent id, box or object index), `type`
    (agent or object type_id, -1 for boxes), `range` [m], `bearing` [rad]; and `count`."""

    def __init__(self, k: int = 8, fov: float = 2.0944, max_range: float = 8.0, see_boxes: bool = True,
                 occlude_boxes: bool = True, occlude_agents: bool = True, range_noise: float = 0.0,
                 bearing_noise: float = 0.0, name: str = "camera", rate_hz: float | None = None, dropout: float = 0.0):
        super().__init__(name, rate_hz, None, dropout)
        self.k, self.fov, self.max_range = k, float(fov), float(max_range)
        self.see_boxes, self.occlude_boxes, self.occlude_agents = see_boxes, occlude_boxes, occlude_agents
        self.range_noise, self.bearing_noise = float(range_noise), float(bearing_noise)

    def declare(self, world) -> dict:
        k = self.k
        return {"kind": (int, (k,)), "id": (int, (k,)), "type": (int, (k,)), "range": (float, (k,)),
                "bearing": (float, (k,)), "count": (int, ())}

    def setup(self, world) -> None:
        for name in ("kind", "id", "type"):
            self.outputs[name].fill_(-1)
        self._dist = wp.zeros((self.n, self.k), dtype=float, device=self.device)
        self._type = wp.array(np.asarray(world.type_id, np.int32), dtype=int, device=self.device)

    def ops(self, w) -> list:
        return [*self._ops(w), *self._object_ops(w)]

    def _object_ops(self, w) -> list:
        if w.objects is None:
            return []
        from murmind.sensors.objects import camera_objects

        o = self.outputs
        return [(camera_objects, self.n, [*self.args(), w.objects.view, w.sense_grid.view, w.pos, w.heading, w.radius,
                                          w.max_radius, box_index(w), self.k, self.fov, self.max_range,
                                          int(self.occlude_boxes), int(self.occlude_agents), self.range_noise,
                                          self.bearing_noise, self._dist, o["kind"], o["id"], o["type"], o["range"],
                                          o["bearing"], o["count"]])]

    def _ops(self, w) -> list:
        o = self.outputs
        return [(_look, self.n, [*self.args(), w.sense_grid.view, w.pos, w.heading, w.radius, w.max_radius, self._type,
                                 box_index(w), self.k, self.fov, self.max_range,
                                 int(self.see_boxes), int(self.occlude_boxes), int(self.occlude_agents),
                                 self.range_noise, self.bearing_noise, self._dist, o["kind"], o["id"], o["type"],
                                 o["range"], o["bearing"], o["count"]])]

    def describe(self, i: int, type_names: dict | None = None) -> list[dict]:
        """Agent i's visible entities, nearest first, e.g. for a prompt."""
        if not self.read("valid")[i]:
            return []
        out = []
        for m in range(int(self.read("count")[i])):
            kind = int(self.read("kind")[i, m])
            e = {"kind": ("agent", "obstacle", "object")[kind], "range": round(float(self.read("range")[i, m]), 2),
                 "bearing_deg": round(float(np.degrees(self.read("bearing")[i, m])), 1)}
            if kind == AGENT:
                t = int(self.read("type")[i, m])
                e["id"] = int(self.read("id")[i, m])
                e["type"] = (type_names or {}).get(t, t)
            elif kind == OBJECT:
                e["object"] = int(self.read("id")[i, m])
                e["type"] = int(self.read("type")[i, m])
            out.append(e)
        return out
