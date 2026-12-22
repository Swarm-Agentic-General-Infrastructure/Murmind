"""Planar geometry for sensors: rays and segments against boxes, discs and the arena walls.

Obstacle boxes are looked up through a `BoxIndex`, a fixed grid over the arena listing the boxes
that overlap each cell, so a query only meets the boxes near the agent. A query over a rectangle
visits each box once: in the cell that holds the lower-left corner of the box's overlap with the
rectangle (`box_first`). Boxes do not move; switching one on or off is read from the world's
live `box_active`.
"""

from __future__ import annotations

import numpy as np
import warp as wp

from murmind.grid import GridView, grid_bucket, grid_coord, grid_end

FAR = wp.constant(1.0e30)


@wp.struct
class BoxIndex:
    boxes: wp.array(dtype=wp.vec4)
    active: wp.array(dtype=int)
    starts: wp.array(dtype=int)  # CSR over cells: boxes of cell c are ids[starts[c]:starts[c + 1]]
    ids: wp.array(dtype=int)
    x0: float  # lower-left corner of the grid (both axes)
    inv: float  # 1 / cell size
    dim: int  # cells per side


def box_index(world) -> BoxIndex:
    """The world's box index, built once and shared by its sensors."""
    idx = world.__dict__.get("_box_index")
    if idx is not None:
        return idx
    half, boxes = world.cfg.half_size, world.env.boxes.reshape(-1, 4)
    cell = max(4.0, 2.0 * half / 1024)
    dim = max(1, int(np.ceil(2.0 * half / cell)))
    cl = lambda v: np.clip(np.floor((v + half) / cell).astype(int), 0, dim - 1)  # noqa: E731
    cells, ids = [], []
    for k, (x0, y0, x1, y1) in enumerate(boxes):
        cx, cy = np.meshgrid(np.arange(cl(x0), cl(x1) + 1), np.arange(cl(y0), cl(y1) + 1))
        cells.append((cy * dim + cx).ravel())
        ids.append(np.full(cx.size, k))
    cells = np.concatenate(cells) if cells else np.zeros(0, int)
    ids = np.concatenate(ids) if ids else np.zeros(0, int)
    order = np.argsort(cells, kind="stable")
    starts = np.searchsorted(cells[order], np.arange(dim * dim + 1)).astype(np.int32)
    d = world.cfg.device
    idx = BoxIndex()
    idx.boxes, idx.active = world.boxes, world.box_active
    idx.starts = wp.array(starts, dtype=int, device=d)
    idx.ids = wp.array(np.r_[ids[order], 0].astype(np.int32), dtype=int, device=d)
    idx.x0, idx.inv, idx.dim = -half, 1.0 / cell, dim
    world._box_index = idx
    return idx


@wp.func
def box_cell(v: float, idx: BoxIndex):
    return wp.clamp(int(wp.floor((v - idx.x0) * idx.inv)), 0, idx.dim - 1)


@wp.func
def box_first(b: wp.vec4, qx: float, qy: float, cx: int, cy: int, idx: BoxIndex):
    """True in exactly one of the cells a rectangle query with lower-left corner (qx, qy) visits for box b."""
    return box_cell(wp.max(b[0], qx), idx) == cx and box_cell(wp.max(b[1], qy), idx) == cy


@wp.func
def body_bearing(h: wp.vec3, d: wp.vec3):
    """Angle of d in the body frame of heading h (counterclockwise, 0 straight ahead)."""
    return wp.atan2(h[0] * d[1] - h[1] * d[0], h[0] * d[0] + h[1] * d[1])


@wp.func
def wrap_angle(a: float):
    return a - 2.0 * wp.pi * wp.floor((a + wp.pi) / (2.0 * wp.pi))


@wp.func
def in_fov(bearing: float, fov: float):
    return fov >= 2.0 * wp.pi or wp.abs(bearing) <= 0.5 * fov


@wp.func
def ray_box(ox: float, oy: float, dx: float, dy: float, b: wp.vec4):
    """Distance along the unit ray to box b (xmin, ymin, xmax, ymax); 0 from inside; FAR on a miss."""
    t0 = float(-FAR)
    t1 = float(FAR)
    if wp.abs(dx) < 1.0e-9:
        if ox < b[0] or ox > b[2]:
            return FAR
    else:
        a = (b[0] - ox) / dx
        c = (b[2] - ox) / dx
        t0 = wp.max(t0, wp.min(a, c))
        t1 = wp.min(t1, wp.max(a, c))
    if wp.abs(dy) < 1.0e-9:
        if oy < b[1] or oy > b[3]:
            return FAR
    else:
        a = (b[1] - oy) / dy
        c = (b[3] - oy) / dy
        t0 = wp.max(t0, wp.min(a, c))
        t1 = wp.min(t1, wp.max(a, c))
    if t1 < wp.max(t0, 0.0):
        return FAR
    return wp.max(t0, 0.0)


@wp.func
def ray_walls(ox: float, oy: float, dx: float, dy: float, half: float):
    t = float(FAR)
    if dx > 1.0e-9:
        t = wp.min(t, (half - ox) / dx)
    elif dx < -1.0e-9:
        t = wp.min(t, (-half - ox) / dx)
    if dy > 1.0e-9:
        t = wp.min(t, (half - oy) / dy)
    elif dy < -1.0e-9:
        t = wp.min(t, (-half - oy) / dy)
    return wp.max(t, 0.0)


@wp.func
def ray_disc(ox: float, oy: float, dx: float, dy: float, cx: float, cy: float, r: float):
    """Distance along the unit ray to the first crossing of a disc; FAR on a miss or behind."""
    ex = cx - ox
    ey = cy - oy
    s = ex * dx + ey * dy
    q = ex * ex + ey * ey - s * s
    if q > r * r:
        return FAR
    t = s - wp.sqrt(r * r - q)
    if t < 0.0:
        return FAR
    return t


@wp.func
def box_distance(p: wp.vec3, b: wp.vec4):
    dx = p[0] - wp.clamp(p[0], b[0], b[2])
    dy = p[1] - wp.clamp(p[1], b[1], b[3])
    return wp.sqrt(dx * dx + dy * dy)


@wp.func
def boxes_block(a: wp.vec3, b: wp.vec3, idx: BoxIndex, skip: int):
    """1 if an active box (other than `skip`) cuts the segment a-b."""
    d = b - a
    ln = wp.sqrt(d[0] * d[0] + d[1] * d[1])
    if ln < 1.0e-9:
        return 0
    dx = d[0] / ln
    dy = d[1] / ln
    qx = wp.min(a[0], b[0])
    qy = wp.min(a[1], b[1])
    cx0 = box_cell(qx, idx)
    cx1 = box_cell(wp.max(a[0], b[0]), idx)
    cy0 = box_cell(qy, idx)
    cy1 = box_cell(wp.max(a[1], b[1]), idx)
    for cy in range(cy0, cy1 + 1):
        for cx in range(cx0, cx1 + 1):
            c = cy * idx.dim + cx
            for s in range(idx.starts[c], idx.starts[c + 1]):
                k = idx.ids[s]
                if k != skip and idx.active[k] != 0:
                    bx = idx.boxes[k]
                    if box_first(bx, qx, qy, cx, cy, idx):
                        if ray_box(a[0], a[1], dx, dy, bx) < ln:
                            return 1
    return 0


@wp.func
def agents_block(grid: GridView, pos: wp.array(dtype=wp.vec3), radius: wp.array(dtype=float),
                 alive: wp.array(dtype=int), a: wp.vec3, b: wp.vec3, i: int, j: int, max_radius: float):
    """1 if the body of an agent other than i and j cuts the segment a-b."""
    d = b - a
    ln = wp.sqrt(d[0] * d[0] + d[1] * d[1])
    if ln < 1.0e-9:
        return 0
    dx = d[0] / ln
    dy = d[1] / ln
    m = 0.5 * (a + b)
    rq = 0.5 * ln + max_radius  # any disc that cuts the segment has its center this close to the midpoint
    x0 = grid_coord((m[0] - rq) * grid.inv)
    x1 = grid_end(x0, grid_coord((m[0] + rq) * grid.inv), grid.dim)
    y0 = grid_coord((m[1] - rq) * grid.inv)
    y1 = grid_end(y0, grid_coord((m[1] + rq) * grid.inv), grid.dim)
    for cy in range(y0, y1 + 1):
        for cx in range(x0, x1 + 1):
            bk = grid_bucket(cx, cy, grid.dim)
            for s in range(grid.starts[bk], grid.ends[bk]):
                k = grid.ids[s]
                if k != i and k != j and alive[k] != 0:
                    c = pos[k]
                    if ray_disc(a[0], a[1], dx, dy, c[0], c[1], radius[k]) < ln:
                        return 1
    return 0
