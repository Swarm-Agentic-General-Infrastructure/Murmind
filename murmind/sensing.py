"""Local neighbor sensing on the GPU.

Each agent sees at most k_i nearest agents within its own sensing radius r_i. A large k with a
radius gives metric neighbors; a small k (for example 7) gives topological neighbors as in
starling flocks. Both live in one kernel, and k_i and r_i are per agent.
"""

from __future__ import annotations

import warp as wp

from murmind.grid import GridView, grid_bucket, grid_coord, grid_end


@wp.kernel
def find_neighbors(
    grid: GridView,
    pos: wp.array(dtype=wp.vec3),
    n_agents: int,
    sense_radius: wp.array(dtype=float),
    k_nearest: wp.array(dtype=int),
    capacity: int,
    max_radius: float,
    nbr: wp.array(dtype=int),
    nbr_dist: wp.array(dtype=float),
    nbr_count: wp.array(dtype=int),
    alive: wp.array(dtype=int),
):
    i = wp.tid()
    if i >= n_agents:
        return
    if alive[i] == 0:
        nbr_count[i] = 0
        return
    p = pos[i]
    r = sense_radius[i]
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
                if j != i and j < n_agents and alive[j] != 0:
                    d = wp.length(pos[j] - p)
                    if d < r:
                        slot = int(-1)
                        if c < k:
                            slot = c
                            c += 1
                        elif d < nbr_dist[base + k - 1]:
                            slot = k - 1
                        if slot >= 0:
                            # insertion sort: keep the list ordered by distance (ties broken by index)
                            while slot > 0 and (nbr_dist[base + slot - 1] > d or (nbr_dist[base + slot - 1] == d and nbr[base + slot - 1] > j)):
                                nbr[base + slot] = nbr[base + slot - 1]
                                nbr_dist[base + slot] = nbr_dist[base + slot - 1]
                                slot -= 1
                            nbr[base + slot] = j
                            nbr_dist[base + slot] = d
    nbr_count[i] = c
