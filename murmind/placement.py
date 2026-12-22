"""Placement of objects over the arena, from uniform to clustered, reproducible from a seed.

    xy = scatter(500, half_size=30.0, clustering=0.8, clusters=6, seed=1, keep_out=((0, 0), 5.0))
    world.add_objects(xy, radius=0.06, mass=0.2)

`scatter` is a Poisson cluster process (Thomas process) with one knob: `clustering` in [0, 1] is the
share of the points that lie in clusters; the rest are uniform. 0 is uniform (complete spatial
randomness), 1 puts every point into `clusters` Gaussian piles of standard deviation `spread`.
`sunflower` packs points in a disc (e.g. robots in a nest). `distribution` gives the three seed distributions of Hecker and Moses (2015, the CPFA): "random"
(uniform), "clustered" (`clusters` large dense piles, default 4) and "power_law" (pile sizes 1, 4,
16, 64, ... with the same number of seeds in every size class: many single seeds, a few large
piles). `from_density` draws points from any density over a grid, for example the capacity of
murmind.ecology.random_resources (a smooth random field with a length scale and a contrast).

Both keep the points inside the walls (`margin`), outside the `keep_out` discs (e.g. the nest)
and, with `min_dist`, at least that far apart (so objects do not start overlapping).
"""

from __future__ import annotations

import numpy as np

from murmind import registry


def _ok(p: np.ndarray, half: float, margin: float, keep_out) -> np.ndarray:
    good = np.all(np.abs(p) <= half - margin, axis=1)
    for c, r in keep_out:
        good &= np.hypot(*(p - np.asarray(c, float)).T) >= r
    return good


def _keep_out(keep_out) -> list:
    if keep_out is None:
        return []
    if len(keep_out) == 2 and np.isscalar(keep_out[1]):
        return [keep_out]
    return list(keep_out)


def _spaced(p: np.ndarray, min_dist: float, redraw, tries: int = 50) -> np.ndarray:
    """Greedy: keep points at least min_dist from those kept before; redraw(k) replaces rejected ones."""
    if min_dist <= 0:
        return p
    cell = min_dist
    grid: dict[tuple, list] = {}
    out = np.empty_like(p)

    def free(q) -> bool:
        cx, cy = int(np.floor(q[0] / cell)), int(np.floor(q[1] / cell))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for r in grid.get((cx + dx, cy + dy), ()):
                    if (r[0] - q[0]) ** 2 + (r[1] - q[1]) ** 2 < min_dist * min_dist:
                        return False
        return True

    for k in range(len(p)):
        q = p[k]
        for _ in range(tries):
            if free(q):
                break
            q = redraw(k)
        out[k] = q
        grid.setdefault((int(np.floor(q[0] / cell)), int(np.floor(q[1] / cell))), []).append(q)
    return out


def scatter(n: int, half_size: float, clustering: float = 0.0, clusters: int = 8, spread: float | None = None,
            seed: int = 0, keep_out=None, margin: float = 0.5, min_dist: float = 0.0) -> np.ndarray:
    """n points (n, 2): a share `clustering` in `clusters` Gaussian piles (std `spread`, default 4% of the arena
    width), the rest uniform. keep_out: ((x, y), r) or a list of them. Deterministic in `seed`."""
    assert 0.0 <= clustering <= 1.0, "clustering is a share in [0, 1]"
    rng = np.random.default_rng(seed)
    ko = _keep_out(keep_out)
    spread = 0.08 * half_size if spread is None else float(spread)

    def uniform(k: int) -> np.ndarray:
        out = np.zeros((0, 2))
        while len(out) < k:
            c = rng.uniform(-half_size + margin, half_size - margin, (2 * k + 8, 2))
            out = np.r_[out, c[_ok(c, half_size, margin, ko)]]
        return out[:k]

    k_cl = int(round(clustering * n))
    centers = np.zeros((0, 2))
    if k_cl:
        grow = [(c, r + spread) for c, r in ko]  # piles start clear of the keep-out discs
        while len(centers) < clusters:
            c = rng.uniform(-half_size + margin + spread, half_size - margin - spread, (4 * clusters, 2))
            centers = np.r_[centers, c[_ok(c, half_size, margin + spread, grow)]]
        centers = centers[:clusters]
    which = rng.integers(0, max(clusters, 1), k_cl)

    def pile(j: int) -> np.ndarray:
        while True:
            q = centers[j] + spread * rng.standard_normal(2)
            if _ok(q[None], half_size, margin, ko)[0]:
                return q

    pts = np.array([pile(j) for j in which]).reshape(-1, 2)
    pts = np.r_[pts, uniform(n - k_cl)]
    owner = np.r_[which, np.full(n - k_cl, -1)]
    perm = rng.permutation(n)
    pts, owner = pts[perm], owner[perm]
    return _spaced(pts, min_dist, lambda k: pile(owner[k]) if owner[k] >= 0 else uniform(1)[0]).astype(np.float32)


def from_density(n: int, density: np.ndarray, origin, cell: float, half_size: float, seed: int = 0, keep_out=None,
                 margin: float = 0.5, min_dist: float = 0.0) -> np.ndarray:
    """n points (n, 2) drawn from a density over a grid (h, w) with lower-left corner `origin` and cell size `cell`."""
    rng = np.random.default_rng(seed)
    ko = _keep_out(keep_out)
    dens = np.clip(np.asarray(density, np.float64), 0.0, None)
    prob = dens.ravel() / dens.sum()
    w = dens.shape[1]

    def draw(k: int) -> np.ndarray:
        out = np.zeros((0, 2))
        while len(out) < k:
            c = rng.choice(len(prob), 2 * k + 8, p=prob)
            q = np.c_[origin[0] + (c % w + rng.random(len(c))) * cell, origin[1] + (c // w + rng.random(len(c))) * cell]
            out = np.r_[out, q[_ok(q, half_size, margin, ko)]]
        return out[:k]

    return _spaced(draw(n), min_dist, lambda k: draw(1)[0]).astype(np.float32)


def random_field(n: int, half_size: float, length: float, cover: float = 0.25, contrast: float = 4.0, seed: int = 0,
                 cell: float = 0.5, **kw) -> np.ndarray:
    """n points from the density of murmind.ecology.random_resources: rich patches of size ~`length` covering `cover`
    of the arena; `contrast` 0 is uniform, larger makes the patches sharper."""
    from murmind.ecology import random_resources

    rf = random_resources(half_size, 1.0, length, cover=cover, contrast=contrast, cell=cell, seed=seed)
    return from_density(n, rf.capacity, rf.origin, rf.cell, half_size, seed=seed + 1, **kw)


def piles(n: int, half_size: float, sizes, seed: int = 0, keep_out=None, margin: float = 0.5, spacing: float = 0.3,
          min_dist: float = 0.0) -> np.ndarray:
    """Dense piles of the given sizes (sum n): pile centers uniform, seeds about `spacing` apart in each pile
    (Gaussian with the matching width)."""
    rng = np.random.default_rng(seed)
    ko = _keep_out(keep_out)
    sizes = [int(k) for k in sizes if k > 0]
    assert sum(sizes) == n, "pile sizes must add up to n"
    sig = [spacing * np.sqrt(k / np.pi) / 2.0 for k in sizes]
    centers = []
    for sg in sig:
        while True:
            c = rng.uniform(-half_size + margin + 2 * sg, half_size - margin - 2 * sg, 2)
            if _ok(c[None], half_size, margin + 2 * sg, [(q, r + 2 * sg) for q, r in ko])[0]:
                centers.append(c)
                break
    owner = np.repeat(np.arange(len(sizes)), sizes)

    def draw(j: int) -> np.ndarray:
        while True:
            q = centers[j] + sig[j] * rng.standard_normal(2)
            if _ok(q[None], half_size, margin, ko)[0]:
                return q

    pts = np.array([draw(j) for j in owner]).reshape(-1, 2)
    return _spaced(pts, min_dist, lambda k: draw(owner[k])).astype(np.float32)


def power_law_sizes(n: int, base: int = 4) -> list[int]:
    """Pile sizes 1, base, base^2, ... with about n / classes seeds per class (the rest as single seeds)."""
    k = 1
    while base ** k <= n / (k + 1):
        k += 1
    per = n // k
    sizes = []
    for c in range(k):
        s = base ** c
        sizes += [s] * (per // s)
    return sizes + [1] * (n - sum(sizes))


DISTRIBUTIONS = ("random", "clustered", "power_law")


def distribution(name: str, n: int, half_size: float, seed: int = 0, clusters: int = 4, spacing: float = 0.3, **kw) -> np.ndarray:
    """The seed distributions of Hecker and Moses (2015): "random", "clustered" (`clusters` equal piles) or "power_law"."""
    if name == "random":
        return scatter(n, half_size, 0.0, seed=seed, **kw)
    if name == "clustered":
        sizes = [n // clusters + (1 if j < n % clusters else 0) for j in range(clusters)]
    elif name == "power_law":
        sizes = power_law_sizes(n)
    else:
        raise ValueError(f"unknown distribution {name!r}; one of {DISTRIBUTIONS}")
    return piles(n, half_size, sizes, seed=seed, spacing=spacing, **kw)


def sunflower(n: int, spacing: float = 0.8, center=(0.0, 0.0)) -> np.ndarray:
    """n positions packed in a disc (sunflower spiral), about `spacing` apart."""
    k = np.arange(n) + 0.5
    r = spacing * np.sqrt(k / np.pi)
    a = k * np.pi * (3.0 - np.sqrt(5.0))
    return np.c_[center[0] + r * np.cos(a), center[1] + r * np.sin(a)].astype(np.float32)


for _f in (scatter, distribution, random_field, piles, sunflower):
    registry.register("placement", _f.__name__, _f, description=(_f.__doc__ or "").strip().split("\n")[0])
