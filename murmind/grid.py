"""Uniform hash grid for local neighbor queries in the plane.

Points are bucketed by the square cell they fall in; cells wrap onto a dim x dim table, so the
arena may be larger than the table. A query visits the cells that overlap a disc, row by row,
and within a cell the points in index order (the same order as warp.HashGrid, so results are
unchanged). The build is made of kernel launches, a sort and a memset only, so it can be
captured in a CUDA graph and replayed. For few points on a CUDA device it is one launch that
puts every point at its rank in the same order (the same ids and ranges as the sort).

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


@wp.func
def _point_key(pos: wp.array(dtype=wp.vec3), alive: wp.array(dtype=int), use_alive: int, j: int, inv: float, dim: int):
    p = pos[j]
    if use_alive != 0 and alive[j] == 0:
        return dim * dim
    return grid_bucket(grid_coord(p[0] * inv), grid_coord(p[1] * inv), dim)


@wp.kernel
def _rank_build(pos: wp.array(dtype=wp.vec3), alive: wp.array(dtype=int), use_alive: int, n: int, inv: float, dim: int,
                ids: wp.array(dtype=int), starts: wp.array(dtype=int), ends: wp.array(dtype=int)):
    """The whole build in one launch, for few points: point t goes to its rank in the order (bucket, index), which is
    where the stable sort puts it; bucket t gets the range of the points before and in it (0, 0 when empty)."""
    t = wp.tid()
    if t < n:
        k = _point_key(pos, alive, use_alive, t, inv, dim)
        r = int(0)
        for j in range(n):
            kj = _point_key(pos, alive, use_alive, j, inv, dim)
            if kj < k or (kj == k and j < t):
                r += 1
        ids[r] = t
    if t < dim * dim:
        lo = int(0)
        c = int(0)
        for j in range(n):
            kj = _point_key(pos, alive, use_alive, j, inv, dim)
            if kj < t:
                lo += 1
            elif kj == t:
                c += 1
        if c > 0:
            starts[t] = lo
            ends[t] = lo + c
        else:
            starts[t] = 0
            ends[t] = 0


RANK_WORK = 1 << 19  # points x max(points, buckets) up to which a CUDA build is one launch (_rank_build)


class Grid:
    """Hash grid over `n` points with square cells of side `cell`, for an arena of half side `half_size`. With `alive`
    (an int array over the points) only the points with alive != 0 are put in the grid."""

    def __init__(self, n: int, cell: float, half_size: float, device, alive: wp.array | None = None,
                 one_launch: bool | None = None):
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
        # one_launch: the build as one kernel launch (_rank_build, the same result); by default on CUDA devices for
        # few points, where a launch costs more than the work (the sort is several launches)
        if one_launch is None:
            one_launch = wp.get_device(device).is_cuda and n * max(n, dim * dim) <= RANK_WORK
        self.one_launch = bool(one_launch)
        self._no_alive = wp.zeros(1, dtype=int, device=device) if self.one_launch and alive is None else None

    def build(self, pos: wp.array) -> None:
        v = self.view
        if self.one_launch:
            al = self.alive if self.alive is not None else self._no_alive
            wp.launch(_rank_build, dim=max(self.n, v.dim * v.dim),
                      inputs=[pos, al, int(self.alive is not None), self.n, v.inv, v.dim, self.ids, self.starts, self.ends],
                      device=self.device)
            return
        if self.alive is None:
            wp.launch(_bucket_points, dim=self.n, inputs=[pos, v.inv, v.dim, self.keys, self.ids], device=self.device)
        else:
            wp.launch(_bucket_live_points, dim=self.n, inputs=[pos, self.alive, v.inv, v.dim, self.keys, self.ids],
                      device=self.device)
        wp.utils.radix_sort_pairs(self.keys, self.ids, self.n, 0, self.end_bit)
        self.ranges.zero_()
        wp.launch(_bucket_ranges, dim=self.n, inputs=[self.keys, self.n, -1 if self.alive is None else v.dim * v.dim,
                                                       self.starts, self.ends], device=self.device)
