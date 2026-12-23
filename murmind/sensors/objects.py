"""Object sensing: an object sensor, and objects in the lidar and the semantic camera.

`ObjectSensor` lists the k nearest objects (murmind.objects) within `max_range` and the field of
view, nearest first: range from the agent's center to the object's surface, bearing of its
center (body frame), size (radius of its bounding disc), type, how many agents hold it, and
which object the agent itself holds. Obstacle boxes can hide objects.

The lidar and the camera see objects through second kernels that run after their own and only
when the world has objects, so without objects their results are unchanged: a lidar beam is
cut short by the first object it hits, and the camera inserts the visible objects (kind 2) into
its list of entities. Objects do not hide agents or boxes from the camera.
"""

from __future__ import annotations

import numpy as np
import warp as wp

from murmind.grid import GridView, grid_bucket, grid_coord, grid_end
from murmind.objects import ObjectsView, closest_on_body, empty_view, rotate
from murmind.sensors.base import Sensor, sensor_start
from murmind.sensors.geometry import FAR, BoxIndex, agents_block, body_bearing, box_index, boxes_block, in_fov, ray_box, ray_disc

OBJECT = 2  # camera kind


def objects_of(world) -> ObjectsView:
    return world.objects.view if world.objects is not None else empty_view(world)


@wp.func
def object_range(p: wp.vec3, ob: ObjectsView, j: int):
    pt, n, sd = closest_on_body(p, ob.shape[j], ob.pos[j], ob.angle[j], ob.size[j])
    return wp.max(sd, 0.0)


@wp.func
def ray_object(ox: float, oy: float, dx: float, dy: float, ob: ObjectsView, j: int):
    c = ob.pos[j]
    s = ob.size[j]
    if ob.shape[j] == 0:
        return ray_disc(ox, oy, dx, dy, c[0], c[1], s[0])
    a = ob.angle[j]
    lo = rotate(-a, wp.vec3(ox - c[0], oy - c[1], 0.0))
    ld = rotate(-a, wp.vec3(dx, dy, 0.0))
    return ray_box(lo[0], lo[1], ld[0], ld[1], wp.vec4(-s[0], -s[1], s[0], s[1]))


@wp.kernel
def _sense_objects(count: wp.array(dtype=int), every: int, mounted: wp.array(dtype=int), alive: wp.array(dtype=int),
                   seed: int, dropout: float, valid: wp.array(dtype=int),
                   ob: ObjectsView, pos: wp.array(dtype=wp.vec3), heading: wp.array(dtype=wp.vec3), k: int,
                   fov: float, max_range: float, occ_boxes: int, bidx: BoxIndex, range_std: float, bearing_std: float,
                   ids: wp.array2d(dtype=int), types: wp.array2d(dtype=int), rng_out: wp.array2d(dtype=float),
                   bearing: wp.array2d(dtype=float), size: wp.array2d(dtype=float), holders: wp.array2d(dtype=int),
                   n_out: wp.array(dtype=int), holding: wp.array(dtype=int)):
    i = wp.tid()
    if sensor_start(i, count, every, mounted, alive, seed, dropout, valid) == 0:
        return
    p = pos[i]
    h = heading[i]
    c = int(0)
    g = ob.sense_grid  # the k nearest with ties by index: independent of the order of the visits
    rq = max_range + ob.max_bound + 1.0e-3
    x0 = grid_coord((p[0] - rq) * g.inv)
    x1 = grid_end(x0, grid_coord((p[0] + rq) * g.inv), g.dim)
    y0 = grid_coord((p[1] - rq) * g.inv)
    y1 = grid_end(y0, grid_coord((p[1] + rq) * g.inv), g.dim)
    if ob.n > 0:
        for cy in range(y0, y1 + 1):
            for cx in range(x0, x1 + 1):
                bk = grid_bucket(cx, cy, g.dim)
                for s in range(g.starts[bk], g.ends[bk]):
                    j = g.ids[s]
                    if ob.alive[j] != 0:
                        d = object_range(p, ob, j)
                        if d < max_range and (c < k or d < rng_out[i, k - 1] or (d == rng_out[i, k - 1] and j < ids[i, k - 1])):
                            ok = d <= 0.0 or in_fov(body_bearing(h, ob.pos[j] - p), fov)
                            if ok and occ_boxes != 0:
                                ok = boxes_block(p, ob.pos[j], bidx, -1) == 0
                            if ok:
                                slot = c
                                if c < k:
                                    c += 1
                                else:
                                    slot = k - 1
                                while slot > 0 and (rng_out[i, slot - 1] > d or (rng_out[i, slot - 1] == d and ids[i, slot - 1] > j)):
                                    rng_out[i, slot] = rng_out[i, slot - 1]
                                    ids[i, slot] = ids[i, slot - 1]
                                    slot -= 1
                                rng_out[i, slot] = d
                                ids[i, slot] = j
    n_out[i] = c
    holding[i] = ob.held[i]
    rng = wp.rand_init(seed + count[0], i)
    for m in range(c):
        j = ids[i, m]
        br = body_bearing(h, ob.pos[j] - p)
        rr = rng_out[i, m]
        if range_std > 0.0 or bearing_std > 0.0:
            rr = wp.max(rr + range_std * wp.randn(rng), 0.0)
            br = br + bearing_std * wp.randn(rng)
            br = br - 2.0 * wp.pi * wp.floor((br + wp.pi) / (2.0 * wp.pi))
        rng_out[i, m] = rr
        bearing[i, m] = br
        types[i, m] = ob.type_id[j]
        size[i, m] = ob.bound[j]
        holders[i, m] = ob.held_count[j]
    for m in range(c, k):
        ids[i, m] = -1
        types[i, m] = -1
        holders[i, m] = 0


class ObjectSensor(Sensor):
    """Nearest objects. Outputs per slot (k): `id` (object index, -1 empty), `type`, `range` [m, to the surface],
    `bearing` [rad, of the center], `size` [m, bounding radius], `holders`; and `count`, `holding` (own grip, -1 none)."""

    def __init__(self, k: int = 4, fov: float = 6.283185307179586, max_range: float = 5.0, occlude_boxes: bool = True,
                 range_noise: float = 0.0, bearing_noise: float = 0.0, name: str = "objects",
                 rate_hz: float | None = None, dropout: float = 0.0):
        super().__init__(name, rate_hz, None, dropout)
        self.k, self.fov, self.max_range, self.occlude_boxes = k, float(fov), float(max_range), occlude_boxes
        self.range_noise, self.bearing_noise = float(range_noise), float(bearing_noise)

    def declare(self, world) -> dict:
        k = self.k
        return {"id": (int, (k,)), "type": (int, (k,)), "range": (float, (k,)), "bearing": (float, (k,)),
                "size": (float, (k,)), "holders": (int, (k,)), "count": (int, ()), "holding": (int, ())}

    def setup(self, world) -> None:
        for name in ("id", "type", "holding"):
            self.outputs[name].fill_(-1)

    def ops(self, w) -> list:
        o = self.outputs
        return [(_sense_objects, self.n, [*self.args(), objects_of(w), w.pos, w.heading, self.k, self.fov, self.max_range,
                                          int(self.occlude_boxes), box_index(w), self.range_noise, self.bearing_noise,
                                          o["id"], o["type"], o["range"], o["bearing"], o["size"], o["holders"],
                                          o["count"], o["holding"]])]

    def describe(self, i: int, type_names: dict | None = None) -> list[dict]:
        """Agent i's objects, nearest first, e.g. for a prompt (cognition.localize turns ids into handles)."""
        if not self.read("valid")[i]:
            return []
        held = int(self.read("holding")[i])
        out = []
        for m in range(int(self.read("count")[i])):
            j = int(self.read("id")[i, m])
            t = int(self.read("type")[i, m])
            out.append({"object": j, "type": (type_names or {}).get(t, t), "range": round(float(self.read("range")[i, m]), 2),
                        "bearing_deg": round(float(np.degrees(self.read("bearing")[i, m])), 1),
                        "size": round(float(self.read("size")[i, m]), 2), "holders": int(self.read("holders")[i, m]),
                        "held_by_me": j == held})
        return out


# ---- lidar and camera -----------------------------------------------------------------------------
@wp.kernel
def lidar_objects(count: wp.array(dtype=int), every: int, mounted: wp.array(dtype=int), alive: wp.array(dtype=int),
                  seed: int, dropout: float, valid: wp.array(dtype=int),
                  ob: ObjectsView, pos: wp.array(dtype=wp.vec3), heading: wp.array(dtype=wp.vec3), n_beams: int,
                  fov: float, max_range: float, std: float, rel: float, ranges: wp.array2d(dtype=float)):
    """Cut each beam short at the first object it hits (after the lidar's own scan)."""
    tid = wp.tid()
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
    t = ranges[i, b]
    hit = float(FAR)
    g = ob.sense_grid  # the nearest hit: independent of the order of the visits
    ex = p[0] + t * dx
    ey = p[1] + t * dy
    mb = ob.max_bound + 1.0e-3
    x0 = grid_coord((wp.min(p[0], ex) - mb) * g.inv)
    x1 = grid_end(x0, grid_coord((wp.max(p[0], ex) + mb) * g.inv), g.dim)
    y0 = grid_coord((wp.min(p[1], ey) - mb) * g.inv)
    y1 = grid_end(y0, grid_coord((wp.max(p[1], ey) + mb) * g.inv), g.dim)
    for cy in range(y0, y1 + 1):
        for cx in range(x0, x1 + 1):
            bk = grid_bucket(cx, cy, g.dim)
            for s in range(g.starts[bk], g.ends[bk]):
                j = g.ids[s]
                if ob.alive[j] != 0:
                    hit = wp.min(hit, ray_object(p[0], p[1], dx, dy, ob, j))
    if hit < t:
        if std > 0.0 or rel > 0.0:
            r = wp.rand_init(seed + count[0], tid + 0x20000000)
            hit = wp.clamp(hit + (std + rel * hit) * wp.randn(r), 0.0, max_range)
        ranges[i, b] = hit


@wp.kernel
def camera_objects(count: wp.array(dtype=int), every: int, mounted: wp.array(dtype=int), alive: wp.array(dtype=int),
                   seed: int, dropout: float, valid: wp.array(dtype=int),
                   ob: ObjectsView, grid: GridView, pos: wp.array(dtype=wp.vec3), heading: wp.array(dtype=wp.vec3),
                   radius: wp.array(dtype=float), max_body: float, bidx: BoxIndex, k: int, fov: float, max_range: float,
                   occ_boxes: int, occ_agents: int, range_std: float, bearing_std: float,
                   dist: wp.array2d(dtype=float), kinds: wp.array2d(dtype=int), idents: wp.array2d(dtype=int),
                   types: wp.array2d(dtype=int), rng_out: wp.array2d(dtype=float), bearing: wp.array2d(dtype=float),
                   n_out: wp.array(dtype=int)):
    """Insert the visible objects (kind 2) into the camera's sorted list (after the camera's own kernel)."""
    i = wp.tid()
    if sensor_start(i, count, every, mounted, alive, seed, dropout, valid) == 0:
        return
    p = pos[i]
    h = heading[i]
    c = n_out[i]
    g = ob.grid
    rq = max_range + ob.max_bound
    x0 = grid_coord((p[0] - rq) * g.inv)
    x1 = grid_end(x0, grid_coord((p[0] + rq) * g.inv), g.dim)
    y0 = grid_coord((p[1] - rq) * g.inv)
    y1 = grid_end(y0, grid_coord((p[1] + rq) * g.inv), g.dim)
    rng = wp.rand_init(seed + count[0], i + 0x20000000)
    for cy in range(y0, y1 + 1):
        for cx in range(x0, x1 + 1):
            bk = grid_bucket(cx, cy, g.dim)
            for s in range(g.starts[bk], g.ends[bk]):
                j = g.ids[s]
                if ob.alive[j] != 0:
                    d = object_range(p, ob, j)
                    if d < max_range and (c < k or d < dist[i, k - 1]):
                        e = ob.pos[j] - p
                        ok = d <= 0.0 or in_fov(body_bearing(h, e), fov)
                        if ok and occ_boxes != 0:
                            ok = boxes_block(p, ob.pos[j], bidx, -1) == 0
                        if ok and occ_agents != 0:
                            ok = agents_block(grid, pos, radius, alive, p, ob.pos[j], i, -1, max_body) == 0
                        if ok:
                            slot = c
                            if c < k:
                                c += 1
                            else:
                                slot = k - 1
                            while slot > 0 and dist[i, slot - 1] > d:
                                dist[i, slot] = dist[i, slot - 1]
                                kinds[i, slot] = kinds[i, slot - 1]
                                idents[i, slot] = idents[i, slot - 1]
                                types[i, slot] = types[i, slot - 1]
                                rng_out[i, slot] = rng_out[i, slot - 1]
                                bearing[i, slot] = bearing[i, slot - 1]
                                slot -= 1
                            rr = d
                            br = body_bearing(h, e)
                            if range_std > 0.0 or bearing_std > 0.0:
                                rr = wp.max(rr + range_std * wp.randn(rng), 0.0)
                                br = br + bearing_std * wp.randn(rng)
                                br = br - 2.0 * wp.pi * wp.floor((br + wp.pi) / (2.0 * wp.pi))
                            dist[i, slot] = d
                            kinds[i, slot] = 2
                            idents[i, slot] = j
                            types[i, slot] = ob.type_id[j]
                            rng_out[i, slot] = rr
                            bearing[i, slot] = br
    n_out[i] = c
