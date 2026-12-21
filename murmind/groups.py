"""Groups in a swarm, from the local neighbor graph (observer side, never fed to agents).

Two agents are linked when one senses the other, they are closer than `link_dist` and their
headings differ by less than `max_angle`. A group is a connected set of linked agents. With
max_angle = pi the heading is ignored and groups are purely spatial clusters.
"""

from __future__ import annotations

import numpy as np


def connected_components(n: int, src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Component label (the smallest member index) of each of n nodes, for undirected edges."""
    lab = np.arange(n)
    if len(src) == 0:
        return lab
    while True:
        a, b = lab[src], lab[dst]
        m = np.minimum(a, b)
        new = lab.copy()
        np.minimum.at(new, a, m)  # hook each root onto the smallest root it touches
        np.minimum.at(new, b, m)
        while True:  # pointer jumping until every node points at its root
            nxt = new[new]
            if np.array_equal(nxt, new):
                break
            new = nxt
        if np.array_equal(new, lab):
            return lab
        lab = new


def group_labels(pos: np.ndarray, heading: np.ndarray, nbr: np.ndarray, nbr_count: np.ndarray,
                 link_dist: float = 1.6, max_angle: float = np.pi / 4) -> np.ndarray:
    """pos, heading: (N, 2); nbr: (N, capacity) neighbor ids (-1 unused); nbr_count: (N,)."""
    n, cap = nbr.shape
    i = np.repeat(np.arange(n), cap)
    j = nbr.reshape(-1)
    ok = (np.tile(np.arange(cap), n) < np.repeat(nbr_count, cap)) & (j >= 0)
    i, j = i[ok], j[ok]
    d = np.linalg.norm(pos[i] - pos[j], axis=1)
    keep = d < link_dist
    if max_angle < np.pi:
        h = heading / np.maximum(np.linalg.norm(heading, axis=1, keepdims=True), 1e-9)
        keep &= (h[i] * h[j]).sum(1) > np.cos(max_angle)
    return connected_components(n, i[keep], j[keep])


def group_stats(labels: np.ndarray, min_size: int = 5, alive: np.ndarray | None = None) -> dict[str, float]:
    """Number of groups of at least min_size, share of agents in them, and the largest group's share.
    With `alive`, dead agents are left out (shares are of the living)."""
    if alive is not None:
        labels = labels[np.asarray(alive, bool)]
    if len(labels) == 0:
        return {"groups": 0, "in_groups": 0.0, "largest_group": 0.0, "mean_group_size": 0.0}
    size = np.bincount(labels)
    size = size[size > 0]
    big = size[size >= min_size]
    n = len(labels)
    return {"groups": int(len(big)), "in_groups": float(big.sum() / n) if len(big) else 0.0,
            "largest_group": float(size.max() / n), "mean_group_size": float(big.mean()) if len(big) else 0.0}
