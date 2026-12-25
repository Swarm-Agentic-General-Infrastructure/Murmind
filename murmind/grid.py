"""Uniform hash grid for local neighbor queries in the plane.

Points are bucketed by the square cell they fall in; cells wrap onto a dim x dim table, so the
arena may be larger than the table. A query visits the cells that overlap a disc, row by row,
and within a cell the points in index order (the same order as warp.HashGrid, so results are
unchanged). The build is made of kernel launches, a sort and a memset only, so it can be
captured in a CUDA graph and replayed. For a few hundred points on a CUDA device the sort is
replaced by one launch that puts every point at its rank in the same order (the same ids and
ranges as the sort). A grid made with `skip_unchanged` compares each point's bucket with the one
of its last build and sorts only when one differs (a conditional node, in a captured graph; outside
one every build sorts, so eager stepping never waits for the device): the ids and
ranges depend on the buckets only, so they are then still right (for points that rarely change
cells, such as objects lying on the ground).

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

from types import SimpleNamespace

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
    """The ranges from the sorted keys, one thread per point (the ranges cleared before)."""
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
def _bucket_search(keys: wp.array(dtype=int), n: int, starts: wp.array(dtype=int), ends: wp.array(dtype=int)):
    """The range of bucket b in the sorted keys (0, 0 when empty), found by binary search: no clearing before."""
    b = wp.tid()
    lo = int(0)
    hi = n
    while lo < hi:
        mid = (lo + hi) // 2
        if keys[mid] < b:
            lo = mid + 1
        else:
            hi = mid
    s = lo
    hi = n
    while lo < hi:
        mid = (lo + hi) // 2
        if keys[mid] <= b:
            lo = mid + 1
        else:
            hi = mid
    if lo > s:
        starts[b] = s
        ends[b] = lo
    else:
        starts[b] = 0
        ends[b] = 0


@wp.kernel
def _bucket_changes(pos: wp.array(dtype=wp.vec3), alive: wp.array(dtype=int), use_alive: int, inv: float, dim: int,
                    last: wp.array(dtype=int), changed: wp.array(dtype=int)):
    """Each point's bucket (dim * dim when not alive) into `last`; changed[0] = 1 if any differs from before."""
    i = wp.tid()
    k = dim * dim
    if use_alive == 0 or alive[i] != 0:
        p = pos[i]
        k = grid_bucket(grid_coord(p[0] * inv), grid_coord(p[1] * inv), dim)
    if last[i] != k:
        last[i] = k
        changed[0] = 1


@wp.kernel
def _keys_from(last: wp.array(dtype=int), keys: wp.array(dtype=int), ids: wp.array(dtype=int),
               changed: wp.array(dtype=int)):
    i = wp.tid()
    keys[i] = last[i]
    ids[i] = i
    if i == 0:
        changed[0] = 0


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


RANK_POINTS = 256  # on CUDA devices, grids over at most this many points are built by rank (_rank_points)
SEARCH_BUCKETS = 8192  # on CUDA devices, grids of at most this many buckets find their ranges by binary search
CONDITIONAL = True  # grids with skip_unchanged skip the sort when no point changed buckets (False: always sort)


class Grid:
    """Hash grid over `n` points with square cells of side `cell`, for an arena of half side `half_size`. With `alive`
    (an int array over the points) only the points with alive != 0 are put in the grid. With `skip_unchanged` a build
    in which no point changed its bucket keeps the last ids and ranges (the same result)."""

    def __init__(self, n: int, cell: float, half_size: float, device, alive: wp.array | None = None,
                 by_rank: bool | None = None, skip_unchanged: bool = False, search: bool | None = None):
        self.n = n
        self.device = device
        self._dev = wp.get_device(device)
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
        # point); by default on CUDA devices for up to RANK_POINTS points, where the sort's launches cost more than that
        if by_rank is None:
            by_rank = wp.get_device(device).is_cuda and n <= RANK_POINTS
        self.by_rank = bool(by_rank)
        # search: after the sort, every bucket finds its range by binary search (one launch, no clearing) rather than
        # the points marking where buckets change; by default on CUDA devices for up to SEARCH_BUCKETS buckets, where
        # the memset (a node of its own) costs more than the search, which grows with the buckets
        if search is None:
            search = wp.get_device(device).is_cuda and dim * dim <= SEARCH_BUCKETS
        self.search = bool(search)
        # buckets of the last build and whether one changed since; in a plain namespace, which checkpoints do not save
        # (forget() after the ids are replaced from outside, e.g. by a restored checkpoint)
        self._last = SimpleNamespace(keys=wp.full(n, -2, dtype=int, device=device),
                                     changed=wp.ones(1, dtype=int, device=device),
                                     alive=alive if alive is not None else wp.zeros(1, dtype=int, device=device)) \
            if skip_unchanged else None

    def forget(self) -> None:
        """Sort at the next build whatever the buckets."""
        if self._last is not None:
            self._last.keys.fill_(-2)

    def build(self, pos: wp.array) -> None:
        v = self.view
        if self._last is not None and CONDITIONAL and self._dev.is_capturing:  # outside a graph: no host sync
            la = self._last
            wp.launch(_bucket_changes, dim=self.n, inputs=[pos, la.alive, int(self.alive is not None), v.inv, v.dim,
                                                           la.keys, la.changed], device=self.device)
            wp.capture_if(la.changed, on_true=self._order_last)
            return
        if self.alive is None:
            wp.launch(_bucket_points, dim=self.n, inputs=[pos, v.inv, v.dim, self.keys, self.ids], device=self.device)
        else:
            wp.launch(_bucket_live_points, dim=self.n, inputs=[pos, self.alive, v.inv, v.dim, self.keys, self.ids],
                      device=self.device)
        if self._last is not None:
            self._last.keys.fill_(-2)  # built without it: the next conditional build sorts
        self._order()

    def _order_last(self) -> None:
        la = self._last
        wp.launch(_keys_from, dim=self.n, inputs=[la.keys, self.keys, self.ids, la.changed], device=self.device)
        self._order()

    def _order(self) -> None:
        """ids and ranges from the bucket of every point (in keys, ids = 0..n-1)."""
        v = self.view
        if self.by_rank:
            self.ranges.zero_()
            wp.launch(_rank_points, dim=self.n, inputs=[self.keys, self.n, -1 if self.alive is None else v.dim * v.dim,
                                                         self.ids, self.starts, self.ends], device=self.device)
            return
        wp.utils.radix_sort_pairs(self.keys, self.ids, self.n, 0, self.end_bit)
        if self.search:
            wp.launch(_bucket_search, dim=v.dim * v.dim, inputs=[self.keys, self.n, self.starts, self.ends],
                      device=self.device)
        else:
            self.ranges.zero_()
            wp.launch(_bucket_ranges, dim=self.n, inputs=[self.keys, self.n, -1 if self.alive is None else v.dim * v.dim,
                                                           self.starts, self.ends], device=self.device)
