"""Agent colors: by cluster (with colors that follow a group over time), by type, heading or any recorded value.

A color rule turns one frame into an (N, 3) uint8 array and a legend. Integer values get a
categorical palette, float values a colormap over a range fixed for the whole video (given, or
taken from the first frame drawn), headings a cyclic hue.
"""

from __future__ import annotations

import colorsys
from dataclasses import dataclass, field

import numpy as np

NB = 10  # cluster colors; index NB is the gray of agents outside any group
HUES = np.array([[int(255 * v) for v in colorsys.hsv_to_rgb((k * 3 % NB) / NB, 0.72, 0.95)] for k in range(NB)]
                + [[118, 121, 126]], np.uint8)
GRAY = HUES[NB]
CATEGORICAL = np.array([[66, 146, 222], [240, 138, 56], [92, 186, 96], [226, 84, 96], [170, 120, 220],
                        [236, 200, 72], [70, 196, 196], [214, 120, 186], [150, 150, 150], [160, 110, 76]], np.uint8)

# colormap anchors (perceptually ordered); interpolated to a 256-entry table
_MAPS = {
    "viridis": [(68, 1, 84), (59, 82, 139), (33, 145, 140), (94, 201, 98), (253, 231, 37)],
    "magma": [(0, 0, 4), (81, 18, 124), (183, 55, 121), (252, 137, 97), (252, 253, 191)],
    "cool": [(40, 60, 110), (50, 130, 190), (90, 200, 200), (220, 245, 230)],
    "food": [(36, 38, 41), (40, 62, 48), (48, 96, 60), (76, 140, 80)],  # dark floor to green, for resources
    "diverging": [(70, 120, 220), (230, 230, 230), (225, 80, 70)],
}


def colormap(name: str = "viridis", n: int = 256) -> np.ndarray:
    """(n, 3) uint8 lookup table."""
    a = np.asarray(_MAPS[name], np.float64)
    x = np.linspace(0, 1, len(a))
    t = np.linspace(0, 1, n)
    return np.stack([np.interp(t, x, a[:, c]) for c in range(3)], 1).round().astype(np.uint8)


def hex_rgb(s: str) -> np.ndarray:
    s = s.lstrip("#")
    return np.array([int(s[i:i + 2], 16) for i in (0, 2, 4)], np.uint8)


def as_rgb(c) -> np.ndarray:
    """"#rrggbb" or an (r, g, b) sequence as a uint8 array."""
    return hex_rgb(c) if isinstance(c, str) else np.asarray(c, np.uint8)


class ClusterTracker:
    """Cluster labels with colors that follow a group from frame to frame.

    Agents within `r` meters whose headings differ by less than `angle` are linked; connected
    groups of at least `min_size` get one of NB colors, the rest gray. A group keeps the color of
    the group most of its members belonged to in the previous frame; a new group takes the color
    least used nearby. Needs scipy.
    """

    def __init__(self, r: float = 1.6, angle: float = np.pi / 4, min_size: int = 5, near: float = 15.0):
        self.r, self.angle, self.min_size, self.near = r, angle, min_size, near
        self.lab = None
        self.col = None
        self.ids = None

    def reset(self) -> None:
        self.lab = self.col = self.ids = None

    def __call__(self, xy: np.ndarray, yaw: np.ndarray, ids: np.ndarray) -> np.ndarray:
        """Color index (0..NB, NB is gray) per agent; ids are the agents' indices (to match frames)."""
        from murmind._optional import need

        need("scipy.spatial", "viz", "cluster colors")
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        from scipy.spatial import cKDTree

        n = len(xy)
        if n < 2:
            return np.full(n, NB)
        pr = cKDTree(xy).query_pairs(self.r, output_type="ndarray")
        if yaw is not None:
            dy = np.abs((yaw[pr[:, 0]] - yaw[pr[:, 1]] + np.pi) % (2 * np.pi) - np.pi)
            pr = pr[dy < self.angle]
        _, lab = connected_components(coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(n, n)), directed=False)
        size = np.bincount(lab)
        order = np.argsort(lab, kind="stable")
        bounds = np.r_[0, np.cumsum(size)]
        cen = np.zeros((len(size), 2))
        np.add.at(cen, lab, xy)
        cen /= size[:, None]
        col = np.full(len(size), NB)
        prev = None
        if self.lab is not None:  # previous label of each current agent, -1 if it was not there
            prev = np.full(ids.max() + 1 if len(ids) else 0, -1)
            keep = self.ids < len(prev)
            prev[self.ids[keep]] = self.lab[keep]
            prev = prev[ids]
        taken, done = set(), []
        for c in np.argsort(-size, kind="stable"):
            if size[c] < self.min_size:
                break
            mem = order[bounds[c]:bounds[c + 1]]
            if prev is not None:
                p = prev[mem]
                p = p[p >= 0]
                if len(p):
                    m = int(np.bincount(p).argmax())
                    if m not in taken and m < len(self.col) and self.col[m] < NB:
                        taken.add(m)
                        col[c] = self.col[m]
                        done.append(c)
                        continue
            cnt = np.zeros(NB)
            if done:
                dd = np.array(done)
                cnt += np.bincount(col[dd], minlength=NB + 1)[:NB]
                close = np.linalg.norm(cen[dd] - cen[c], axis=1) < self.near
                np.add.at(cnt, col[dd[close]], 10)
            col[c] = int(np.argmin(cnt + 1e-3 * np.arange(NB)))
            done.append(c)
        self.lab, self.col, self.ids = lab, col, ids
        return col[lab]


@dataclass
class Legend:
    """What a color rule means: categorical entries, or a colorbar with its range."""

    title: str = ""
    entries: list = field(default_factory=list)  # (label, rgb)
    lut: np.ndarray | None = None
    lo: float = 0.0
    hi: float = 1.0


class ColorRule:
    """Colors agents by `by`:

    "cluster"          groups moving together (ClusterTracker), gray for agents alone
    "type"             the static type_id
    "heading"          a cyclic hue of the yaw
    "speed"            |vel| with a colormap
    "#rrggbb"          one color for all
    <field>            any recorded per-agent field or attribute; integer fields are categories
    <field>:k / trait  column k of a multi-column field, or a trait name from info["traits"] (params)

    labels: names of integer categories {value: name} (by="skill": the recording's skill names unless given). palette: their colors {value: rgb or "#rrggbb"},
    `default` for the other values (gray unless given); the legend lists the palette. vmin, vmax: range
    of a continuous color (default from the first frame drawn: 2nd and 98th percentile). cmap: colormap name.
    range_from: take the range of another rule (the same scale in panels side by side).
    """

    def __init__(self, by: str = "cluster", labels: dict | None = None, vmin: float | None = None,
                 vmax: float | None = None, cmap: str = "viridis", tracker: ClusterTracker | None = None,
                 range_from: ColorRule | None = None, palette: dict | None = None, default=None):
        self.palette = {int(k): as_rgb(v) for k, v in (palette or {}).items()}
        self.default = GRAY if default is None else as_rgb(default)
        self.by, self.labels, self.vmin, self.vmax, self.cmap = by, labels or {}, vmin, vmax, cmap
        self.range_from = range_from
        self.tracker = tracker or ClusterTracker()
        self.lut = colormap(cmap)
        self.legend = Legend(title=by)
        self._cats: list = []

    def reset(self) -> None:
        self.tracker.reset()

    def values(self, rec, frame: dict) -> np.ndarray | None:
        by = self.by
        if by == "type":
            return rec.static["type_id"]
        if by == "speed":
            return np.hypot(*frame["vel"].astype(np.float32).T)
        if by in frame:
            return frame[by]
        name, _, k = by.partition(":")
        if name in frame and k.isdigit():
            return frame[name][:, int(k)]
        traits = rec.meta.get("info", {}).get("traits") or []
        if by in traits and "params" in frame:
            return frame["params"][:, traits.index(by)]
        raise KeyError(f"cannot color by {by!r}: recorded fields are {list(rec.fields)}, traits {traits}")

    def __call__(self, rec, frame: dict, idx: np.ndarray) -> np.ndarray:
        """Colors of the agents idx (the ones drawn) in this frame."""
        n = len(idx)
        if self.by.startswith("#"):
            self.legend = Legend()
            return np.broadcast_to(hex_rgb(self.by), (n, 3))
        if self.by == "cluster":
            xy = frame["pos"][idx].astype(np.float64)
            yaw = frame["yaw"][idx].astype(np.float64) if "yaw" in frame else None
            self.legend = Legend("", [("", HUES[0]), ("", HUES[3]), ("groups moving together", HUES[6]), ("alone", GRAY)])
            return HUES[self.tracker(xy, yaw, idx)]
        if self.by == "heading":
            yaw = frame["yaw"][idx].astype(np.float64)
            h = (yaw / (2 * np.pi)) % 1.0
            self.legend = Legend("heading", [("E", self._hue(0.0)), ("N", self._hue(0.25)), ("W", self._hue(0.5)),
                                             ("S", self._hue(0.75))])
            return self._hue(h)
        v = np.asarray(self.values(rec, frame))[idx]
        if self.palette:
            self.legend = Legend(self.by, [(self._label(rec, c), rgb) for c, rgb in self.palette.items()])
            out = np.empty((n, 3), np.uint8)
            out[:] = self.default
            for c, rgb in self.palette.items():
                out[v == c] = rgb
            return out
        if np.issubdtype(v.dtype, np.integer) and (self.labels or len(np.unique(v)) <= len(CATEGORICAL)):
            for x in np.unique(v):
                if x not in self._cats:
                    self._cats.append(int(x))
            self._cats.sort()
            pal = {c: CATEGORICAL[i % len(CATEGORICAL)] for i, c in enumerate(self._cats)}
            self.legend = Legend(self.by, [(self._label(rec, c), pal[c]) for c in self._cats])
            out = np.empty((n, 3), np.uint8)
            for c in np.unique(v):
                out[v == c] = pal[int(c)]
            return out
        v = v.astype(np.float64)
        if self.range_from is not None and self.range_from.vmin is not None:
            self.vmin, self.vmax = self.range_from.vmin, self.range_from.vmax
        if self.vmin is None or self.vmax is None:
            fin = v[np.isfinite(v)]
            lo, hi = (np.percentile(fin, [2, 98]) if len(fin) else (0.0, 1.0))
            self.vmin = float(lo) if self.vmin is None else self.vmin
            self.vmax = float(hi if hi > lo else lo + 1.0) if self.vmax is None else self.vmax
        self.legend = Legend(self.by, lut=self.lut, lo=self.vmin, hi=self.vmax)
        t = np.clip((v - self.vmin) / (self.vmax - self.vmin), 0, 1)
        return self.lut[np.nan_to_num(t * (len(self.lut) - 1)).astype(np.int64)]

    def _label(self, rec, c: int) -> str:
        """A category's name: from `labels`, else the skill name for by="skill" (the recording's skill table)."""
        if c in self.labels:
            return str(self.labels[c])
        if self.by == "skill" and hasattr(rec, "skill_name"):
            return rec.skill_name(c)
        return str(c)

    @staticmethod
    def _hue(h) -> np.ndarray:
        scalar = np.ndim(h) == 0
        h = np.atleast_1d(np.asarray(h, np.float64))
        rgb = np.stack([np.clip(np.abs(((h * 6 + o) % 6) - 3) - 1, 0, 1) for o in (0, 4, 2)], -1)  # hsv with s=v=1
        out = (255 * (0.25 + 0.7 * rgb)).round().astype(np.uint8)
        return out[0] if scalar else out
