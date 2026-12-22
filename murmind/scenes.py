"""Parametric scenes: environments generated from a few parameters and a seed.

The environment is an experimental variable, so a scene is described by its generator and
parameters, and the same parameters and seed always give the same scene. `Scene.params` is
saved with every result and recording.

    scene = pillars(half_size=60, coverage=0.15, size=3.0, seed=1, keep_clear=[(0, 0, 10)])
    pos = scene.sample_free(2000, rng)
    world = World(WorldConfig(half_size=scene.half_size), AgentSpec(pos=pos), scene.env)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from murmind import registry
from murmind.environment import Environment


@dataclass
class Scene:
    half_size: float
    env: Environment
    params: dict = field(default_factory=dict)

    @property
    def free_area(self) -> float:
        b = self.env.boxes[self.env.active]
        return (2 * self.half_size) ** 2 - float(((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])).sum())

    def blocked(self, xy: np.ndarray, clearance: float = 0.0) -> np.ndarray:
        """True for points inside an active box (grown by `clearance`) or closer than it to a wall."""
        xy = np.atleast_2d(xy)
        out = (np.abs(xy) > self.half_size - clearance).any(1)
        for x0, y0, x1, y1 in self.env.boxes[self.env.active]:
            out |= (xy[:, 0] > x0 - clearance) & (xy[:, 0] < x1 + clearance) & \
                   (xy[:, 1] > y0 - clearance) & (xy[:, 1] < y1 + clearance)
        return out

    def sample_free(self, n: int, rng: np.random.Generator, region: tuple | None = None,
                    clearance: float = 0.3) -> np.ndarray:
        """n points uniformly in free space; `region` is a disc (x, y, r) or a box (x0, y0, x1, y1)."""
        pts = np.zeros((0, 2))
        for _ in range(200):
            m = max(2 * (n - len(pts)), 64)
            if region is None:
                c = rng.uniform(-self.half_size, self.half_size, (m, 2))
            elif len(region) == 3:
                x, y, r = region
                a, rad = rng.uniform(0, 2 * np.pi, m), r * np.sqrt(rng.uniform(0, 1, m))
                c = np.c_[x + rad * np.cos(a), y + rad * np.sin(a)]
            else:
                x0, y0, x1, y1 = region
                c = np.c_[rng.uniform(x0, x1, m), rng.uniform(y0, y1, m)]
            pts = np.r_[pts, c[~self.blocked(c, clearance)]]
            if len(pts) >= n:
                return pts[:n]
        raise ValueError(f"could not place {n} agents in free space; the region is too small or too blocked")


def _clear_of(boxes: np.ndarray, keep_clear) -> np.ndarray:
    """Drop boxes that overlap any keep-clear disc (x, y, r)."""
    keep = np.ones(len(boxes), bool)
    for x, y, r in keep_clear or []:
        dx = np.maximum(np.maximum(boxes[:, 0] - x, x - boxes[:, 2]), 0)
        dy = np.maximum(np.maximum(boxes[:, 1] - y, y - boxes[:, 3]), 0)
        keep &= np.hypot(dx, dy) > r
    return boxes[keep]


def open_arena(half_size: float) -> Scene:
    return Scene(half_size, Environment(), {"generator": "open_arena", "half_size": half_size})


def pillars(half_size: float, coverage: float, size: float = 3.0, jitter: float = 0.5, seed: int = 0,
            keep_clear: list | None = None, margin: float = 2.0) -> Scene:
    """Square pillars covering about `coverage` of the arena.

    Pillars sit on a square lattice whose spacing gives the coverage, each shifted at random by
    up to `jitter` of the free gap, so they never overlap and a passage always remains. Pillars
    are kept `margin` away from the walls and out of the `keep_clear` discs (x, y, r).
    """
    params = {"generator": "pillars", "half_size": half_size, "coverage": coverage, "size": size,
              "jitter": jitter, "seed": seed, "keep_clear": keep_clear or []}
    if coverage <= 0:
        return Scene(half_size, Environment(), params)
    if coverage >= 0.8:
        raise ValueError("coverage must be below 0.8")
    rng = np.random.default_rng(seed)
    spacing = size / np.sqrt(coverage)
    gap = spacing - size
    lim = half_size - margin - size / 2
    c = np.arange(-lim, lim + 1e-9, spacing)
    c += (lim - c[-1]) / 2  # center the lattice
    X, Y = np.meshgrid(c, c)
    ctr = np.c_[X.ravel(), Y.ravel()] + rng.uniform(-0.5, 0.5, (X.size, 2)) * jitter * gap
    boxes = _clear_of(np.c_[ctr - size / 2, ctr + size / 2].astype(np.float32), keep_clear)
    params["coverage_actual"] = round(float(len(boxes) * size * size / (2 * half_size) ** 2), 4)
    return Scene(half_size, Environment(boxes=boxes), params)


def wall_with_gaps(half_size: float, gaps: int = 1, gap: float = 4.0, thickness: float = 1.0,
                   axis: str = "y", position: float = 0.0, seed: int = 0) -> Scene:
    """A wall across the arena with `gaps` openings of width `gap`: a bottleneck.

    axis "y" puts a vertical wall at x = position; "x" a horizontal one at y = position.
    Openings are evenly spaced along the wall.
    """
    params = {"generator": "wall_with_gaps", "half_size": half_size, "gaps": gaps, "gap": gap,
              "thickness": thickness, "axis": axis, "position": position, "seed": seed}
    L = 2 * half_size
    centers = -half_size + L * (np.arange(gaps) + 0.5) / gaps if gaps else np.zeros(0)
    edges = np.r_[-half_size, np.ravel(np.c_[centers - gap / 2, centers + gap / 2]), half_size].reshape(-1, 2)
    segs = [(a, b) for a, b in edges if b - a > 1e-6]
    t = thickness / 2
    if axis == "y":
        boxes = [(position - t, a, position + t, b) for a, b in segs]
    else:
        boxes = [(a, position - t, b, position + t) for a, b in segs]
    return Scene(half_size, Environment(boxes=np.array(boxes, np.float32)), params)


def combine(*scenes: Scene) -> Scene:
    """One scene with the boxes of all given scenes (same arena)."""
    h = scenes[0].half_size
    assert all(abs(s.half_size - h) < 1e-6 for s in scenes), "scenes must share the arena"
    boxes = np.concatenate([s.env.boxes for s in scenes]) if scenes else np.zeros((0, 4))
    return Scene(h, Environment(boxes=boxes), {"generator": "combine", "parts": [s.params for s in scenes]})


for _f in (open_arena, pillars, wall_with_gaps):
    registry.register("scene", _f.__name__, _f, description=(_f.__doc__ or "").split("\n")[0])
