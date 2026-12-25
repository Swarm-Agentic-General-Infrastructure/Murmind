"""Uniform hash grid for local neighbor queries in the plane.

Points are bucketed by the square cell they fall in; cells wrap onto a dim x dim table, so the
arena may be larger than the table. A query visits the cells that overlap a disc, row by row,
and within a cell the points in index order (the same order as warp.HashGrid, so results are
unchanged). The build is made of kernel launches, a sort and a memset only, so it can be
captured in a CUDA graph and replayed. For up to a few thousand points on a CUDA device the
sort is replaced by one launch that puts every point at its rank in the same order (the same ids
and ranges as the sort).

Queries are written out in the kernels that use them:

    x0 = grid_coord((p[0] - r) * g.inv)
    x1 = grid_end(x0, grid_coord((p[0] + r) * g.inv), g.dim)
    (same for y)
    for cy in range(y0, y1 + 1):
        for cx in range(x0, x1 + 1):
            b = grid_bucket(cx, cy, g.dim)
            for s in range(g.starts[b], g.ends[b]):
                j = g.ids[s]
"""

from __future__ import annotations

import numpy as np
import warp as wp


@wp.struct
class GridView:
    ids: wp.array(dtype=int)  # point indices sorted by bucket
    starts: wp.array(dtype=int)  # first sorted slot of each bucket
    ends: wp.array(dtype=int)  # one past the last
    inv: float  # 1 / cell size
    dim: int  # buckets per side


@wp.func
def grid_coord(v: float):
    return int(wp.floor(v))


@wp.func
def grid_end(start: int, end: int, dim: int):
    # never visit a bucket twice
    if end - start >= dim:
        return start + dim - 1
    return end


@wp.func
def grid_bucket(cx: int, cy: int, dim: int):
    x = cx % dim
    if x < 0:
        x = x + dim
    y = cy % dim
    if y < 0:
        y = y + dim
    return y * dim + x


@wp.kernel
def _bucket_points(pos: wp.array(dtype=wp.vec3), inv: float, dim: int, keys: wp.array(dtype=int), ids: wp.array(dtype=int)):
    i = wp.tid()
    p = pos[i]
    keys[i] = grid_bucket(grid_coord(p[0] * inv), grid_coord(p[1] * inv), dim)
    ids[i] = i


@wp.kernel
def _bucket_live_points(pos: wp.array(dtype=wp.vec3), alive: wp.array(dtype=int), inv: float, dim: int,
                        keys: wp.array(dtype=int), ids: wp.array(dtype=int)):
    i = wp.tid()
    p = pos[i]
    k = dim * dim  # past the last bucket: sorted to the end and left out of the ranges
    if alive[i] != 0:
        k = grid_bucket(grid_coord(p[0] * inv), grid_coord(p[1] * inv), dim)
    keys[i] = k
    ids[i] = i


@wp.kernel
def _bucket_ranges(keys: wp.array(dtype=int), n: int, skip: int, starts: wp.array(dtype=int), ends: wp.array(dtype=int)):
    i = wp.tid()
    c = keys[i]
    if i == 0:
        if c != skip:
            starts[c] = 0
    else:
        prev = keys[i - 1]
        if c != prev:
            if c != skip:
                starts[c] = i
            ends[prev] = i
    if i == n - 1 and c != skip:
        ends[c] = n


@wp.kernel
def _rank_points(keys: wp.array(dtype=int), n: int, skip: int, ids: wp.array(dtype=int), starts: wp.array(dtype=int),
                 ends: wp.array(dtype=int)):
    """Point t goes to its rank in the order (bucket, index), which is where the stable sort puts it; the first point
    of a bucket writes the bucket's range (the ranges are cleared before, so empty buckets keep 0, 0)."""
    t = wp.tid()
    k = keys[t]
    less = int(0)
    before = int(0)
    same = int(0)
    for j in range(n):
        kj = keys[j]
        if kj < k:
            less += 1
        elif kj == k:
            same += 1
            if j < t:
                before += 1
    ids[less + before] = t
    if before == 0 and k != skip:
        starts[k] = less
        ends[k] = less + same


RANK_POINTS = 4096  # on CUDA devices, grids over at most this many points are built by rank (_rank_points)


class Grid:
    """Hash grid over `n` points with square cells of side `cell`, for an arena of half side `half_size`. With `alive`
    (an int array over the points) only the points with alive != 0 are put in the grid."""

    def __init__(self, n: int, cell: float, half_size: float, device, alive: wp.array | None = None,
                 by_rank: bool | None = None):
        self.n = n
        self.device = device
        self.alive = alive
        side = int(np.ceil(2.0 * half_size / cell)) + 2  # the whole arena without wrapping, if affordable
        dim = max(8, min(side, int(np.ceil(np.sqrt(4.0 * n)))))  # at most about 4 buckets per point
        self.keys = wp.zeros(2 * n, dtype=int, device=device)  # twice the size: scratch for the sort
        self.ids = wp.zeros(2 * n, dtype=int, device=device)
        self.ranges = wp.zeros(2 * dim * dim, dtype=int, device=device)  # starts then ends, cleared together
        self.starts = self.ranges[: dim * dim]
        self.ends = self.ranges[dim * dim :]
        self.end_bit = max(1, int(dim * dim - (alive is None)).bit_length())
        self.view = GridView()
        self.view.ids = self.ids
        self.view.starts = self.starts
        self.view.ends = self.ends
        self.view.inv = float(np.float32(1.0) / np.float32(cell))
        self.view.dim = dim
        # by_rank: the build without the sort, by each point's rank (_rank_points: the same ids and ranges; O(n) work per
        # point, three launches and no temporary memory); by default on CUDA devices for up to RANK_POINTS points, where
        # the sort's launches, copies and temporary allocations cost more than the work
        if by_rank is None:
            by_rank = wp.get_device(device).is_cuda and n <= RANK_POINTS
        self.by_rank = bool(by_rank)

    def build(self, pos: wp.array) -> None:
        v = self.view
        if self.alive is None:
            wp.launch(_bucket_points, dim=self.n, inputs=[pos, v.inv, v.dim, self.keys, self.ids], device=self.device)
        else:
            wp.launch(_bucket_live_points, dim=self.n, inputs=[pos, self.alive, v.inv, v.dim, self.keys, self.ids],
                      device=self.device)
        if self.by_rank:
            self.ranges.zero_()
            wp.launch(_rank_points, dim=self.n, inputs=[self.keys, self.n, -1 if self.alive is None else v.dim * v.dim,
                                                         self.ids, self.starts, self.ends], device=self.device)
            return
        wp.utils.radix_sort_pairs(self.keys, self.ids, self.n, 0, self.end_bit)
        self.ranges.zero_()
        wp.launch(_bucket_ranges, dim=self.n, inputs=[self.keys, self.n, -1 if self.alive is None else v.dim * v.dim,
                                                       self.starts, self.ends], device=self.device)
