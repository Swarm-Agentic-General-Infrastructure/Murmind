"""Environment: static obstacles and navigation fields.

Obstacles are axis-aligned boxes that collide with agents. Each box can be switched on or off
during a run, so the environment itself can change (a blocked aisle, a closed door).

A navigation field is what an agent's map tells it: for every cell of a grid, the direction
of the shortest obstacle-free path to one goal, and the remaining path length. Fields are
computed once, offline. Different agents may hold different fields for the same goal (an
outdated map and an updated one), which is how knowledge enters the swarm locally.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class NavFields:
    origin: tuple[float, float]  # world coordinates of the lower-left corner of cell (0, 0)
    cell: float
    direction: np.ndarray  # (F, H, W, 2) unit vectors, zero where unreachable
    distance: np.ndarray  # (F, H, W) path length to the goal, inf where unreachable

    @property
    def n_fields(self) -> int:
        return len(self.direction)


@dataclass
class Environment:
    boxes: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), np.float32))  # (M, 4) xmin ymin xmax ymax
    active: np.ndarray | None = None  # (M,) bool, default all on
    fields: NavFields | None = None
    resources: object | None = None  # murmind.ecology.ResourceField

    def __post_init__(self):
        self.boxes = np.asarray(self.boxes, np.float32).reshape(-1, 4)
        if self.active is None:
            self.active = np.ones(len(self.boxes), bool)
        self.active = np.asarray(self.active, bool)


_STEPS = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]


def occupancy(half_size: float, boxes: np.ndarray, cell: float, inflate: float) -> tuple[np.ndarray, tuple[float, float]]:
    """Boolean (H, W) grid over the square arena, True where blocked (boxes grown by `inflate`)."""
    n = int(np.ceil(2 * half_size / cell))
    c = -half_size + (np.arange(n) + 0.5) * cell
    x, y = np.meshgrid(c, c)
    occ = (np.abs(x) > half_size - inflate) | (np.abs(y) > half_size - inflate)
    for x0, y0, x1, y1 in np.asarray(boxes).reshape(-1, 4):
        occ |= (x > x0 - inflate) & (x < x1 + inflate) & (y > y0 - inflate) & (y < y1 + inflate)
    return occ, (-half_size, -half_size)


def clearance_map(half_size: float, boxes: np.ndarray, cell: float) -> tuple[np.ndarray, tuple[float, float]]:
    """Distance from each cell center to the nearest obstacle or wall (0 inside an obstacle)."""
    n = int(np.ceil(2 * half_size / cell))
    c = -half_size + (np.arange(n) + 0.5) * cell
    x, y = np.meshgrid(c, c)
    d = np.minimum(half_size - np.abs(x), half_size - np.abs(y))
    for x0, y0, x1, y1 in np.asarray(boxes).reshape(-1, 4):
        dx = np.maximum(np.maximum(x0 - x, x - x1), 0)
        dy = np.maximum(np.maximum(y0 - y, y - y1), 0)
        d = np.minimum(d, np.hypot(dx, dy))
    return d.astype(np.float32), (-half_size, -half_size)


def nav_fields(half_size: float, boxes: np.ndarray, goals: list, cell: float = 0.5, clearance: float = 2.5,
               clearance_cost: float = 4.0) -> NavFields:
    """Shortest-path fields to each goal on an 8-connected grid.

    goals: one entry per field, each an (x, y) point or a list of points (any of them counts).
    Moving through a cell closer than `clearance` to an obstacle costs up to `1 + clearance_cost`
    times more, so paths run down the middle of corridors instead of hugging walls, and an
    agent pushed against an obstacle still has a way out.
    """
    clear, origin = clearance_map(half_size, boxes, cell)
    occ = clear <= 0.0
    mult = (1.0 + clearance_cost * np.clip(1.0 - clear / clearance, 0.0, 1.0) ** 2).astype(np.float32)
    h, w = occ.shape
    f = len(goals)
    dist = np.full((f, h, w), np.inf, np.float32)
    for k, g in enumerate(goals):
        for gx, gy in np.atleast_2d(np.asarray(g, float)):
            j = int((gx - origin[0]) / cell)
            i = int((gy - origin[1]) / cell)
            assert not occ[i, j], f"goal {k} at ({gx}, {gy}) is inside an obstacle"
            dist[k, i, j] = 0.0
    free = ~occ
    # Vectorized relaxation over all fields at once until nothing changes.
    while True:
        best = dist.copy()
        for di, dj in _STEPS:
            cost = cell * (1.41421356 if di and dj else 1.0)
            shifted = np.full_like(dist, np.inf)
            shifted[:, max(di, 0):h + min(di, 0), max(dj, 0):w + min(dj, 0)] = \
                dist[:, max(-di, 0):h + min(-di, 0), max(-dj, 0):w + min(-dj, 0)]
            np.minimum(best, shifted + cost * mult, out=best)
        best[:, ~free] = np.inf
        if np.array_equal(best, dist):
            break
        dist = best
    # Direction: toward the neighbor cell with the smallest remaining distance.
    direction = np.zeros((f, h, w, 2), np.float32)
    best = dist.copy()
    for di, dj in _STEPS:
        shifted = np.full_like(dist, np.inf)
        shifted[:, max(-di, 0):h + min(-di, 0), max(-dj, 0):w + min(-dj, 0)] = \
            dist[:, max(di, 0):h + min(di, 0), max(dj, 0):w + min(dj, 0)]
        better = shifted < best
        best = np.where(better, shifted, best)
        norm = np.hypot(di, dj)
        direction[better] = (dj / norm, di / norm)
    return NavFields(origin=origin, cell=cell, direction=direction, distance=dist)


def repulsion_field(half_size: float, boxes: np.ndarray, active: np.ndarray | None = None, cell: float = 0.25,
                    margin: float = 1.5) -> tuple[np.ndarray, tuple[float, float], float]:
    """Grid of push-away vectors near obstacles, for local obstacle avoidance.

    In each cell the vector points away from the nearest active box, with length 1 at the box
    surface (and inside it) falling to 0 at `margin`. Each box only touches the cells around it,
    so the cost grows with the number of boxes, not with the arena. The arena walls are not
    included (skills handle them separately).
    """
    n = int(np.ceil(2 * half_size / cell))
    origin = (-half_size, -half_size)
    clear = np.full((n, n), np.inf, np.float32)
    vec = np.zeros((n, n, 2), np.float32)
    boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
    on = np.ones(len(boxes), bool) if active is None else np.asarray(active, bool)
    for (x0, y0, x1, y1), a in zip(boxes, on):
        if not a:
            continue
        j0, j1 = [int(np.clip(np.floor((v - origin[0]) / cell), 0, n)) for v in (x0 - margin, x1 + margin + cell)]
        i0, i1 = [int(np.clip(np.floor((v - origin[1]) / cell), 0, n)) for v in (y0 - margin, y1 + margin + cell)]
        if j1 <= j0 or i1 <= i0:
            continue
        x = origin[0] + (np.arange(j0, j1) + 0.5) * cell
        y = origin[1] + (np.arange(i0, i1) + 0.5) * cell
        X, Y = np.meshgrid(x, y)
        dx = np.where(X < x0, X - x0, np.where(X > x1, X - x1, 0.0))
        dy = np.where(Y < y0, Y - y0, np.where(Y > y1, Y - y1, 0.0))
        d = np.hypot(dx, dy)
        inside = d == 0
        if inside.any():  # push out through the nearest face
            faces = np.stack([X - x0, x1 - X, Y - y0, y1 - Y])
            k = faces.argmin(0)
            ux = np.select([k == 0, k == 1], [-1.0, 1.0], 0.0)
            uy = np.select([k == 2, k == 3], [-1.0, 1.0], 0.0)
        else:
            ux = uy = np.zeros_like(d)
        safe = np.maximum(d, 1e-6)
        dirx = np.where(inside, ux, dx / safe)
        diry = np.where(inside, uy, dy / safe)
        win = clear[i0:i1, j0:j1]
        closer = d < win
        win[closer] = d[closer]
        vec[i0:i1, j0:j1, 0][closer] = dirx[closer]
        vec[i0:i1, j0:j1, 1][closer] = diry[closer]
    strength = np.clip(1.0 - clear / margin, 0.0, 1.0)
    return (vec * strength[..., None]).astype(np.float32), origin, cell
