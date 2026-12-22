"""A numpy raster canvas in world coordinates: discs, boxes, line segments and grid images.

Everything is drawn vectorized at `ss` times the output resolution and averaged down, which
smooths the edges, so 10,000 agents take a few milliseconds. Shapes drawn later cover earlier
ones; within one call, agents later in the arrays are drawn on top.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass
class View:
    """The world window of a panel: center and half width in meters (the height follows the panel's aspect)."""

    cx: float
    cy: float
    half_w: float


class Canvas:
    def __init__(self, w: int, h: int, view: View, ss: int = 2, bg=(25, 26, 28), fill: bool = True):
        self.w, self.h, self.ss, self.view = w, h, ss, view
        self.W, self.H = w * ss, h * ss
        self.img = np.empty((self.H, self.W, 3), np.uint8)
        if fill:
            self.img.reshape(-1, 3)[:] = np.asarray(bg, np.uint8)
        self.scale = self.W / (2 * view.half_w)  # pixels per meter
        self._offsets: dict = {}

    @property
    def px_per_m(self) -> float:
        return self.scale / self.ss

    def to_px(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xy = np.asarray(xy, np.float64)
        return (xy[..., 0] - self.view.cx) * self.scale + self.W / 2, (self.view.cy - xy[..., 1]) * self.scale + self.H / 2

    def to_world(self, px: np.ndarray, py: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return (px - self.W / 2) / self.scale + self.view.cx, self.view.cy - (py - self.H / 2) / self.scale

    def visible(self, xy: np.ndarray, margin_m: float = 0.0) -> np.ndarray:
        hw, hh = self.W / 2 / self.scale + margin_m, self.H / 2 / self.scale + margin_m
        return (np.abs(xy[:, 0] - self.view.cx) <= hw) & (np.abs(xy[:, 1] - self.view.cy) <= hh)

    # ---- primitives --------------------------------------------------------------------------
    def _disc(self, r: float) -> np.ndarray:
        """Flat pixel offsets of a disc of radius r pixels (quantized to a quarter pixel)."""
        q = round(r * 4) / 4
        if q not in self._offsets:
            k = int(np.ceil(q))
            dy, dx = np.mgrid[-k:k + 1, -k:k + 1]
            m = dx * dx + dy * dy <= max(q, 0.5) ** 2
            self._offsets[q] = (dy[m], dx[m])
        return self._offsets[q]

    def _stamp(self, px, py, r_px, rgb, alpha=None) -> None:
        """Discs of radius r_px (scalar or per point) at pixel centers px, py; rgb (n, 3) or (3,); alpha scalar or per point."""
        px = np.round(px).astype(np.int32)
        py = np.round(py).astype(np.int32)
        n = len(px)
        rgb = np.broadcast_to(np.asarray(rgb, np.uint8), (n, 3))
        rq = np.broadcast_to(np.round(np.asarray(r_px, np.float32) * 4) / 4, (n,))
        if alpha is not None:
            alpha = np.broadcast_to((np.asarray(alpha, np.float32) * 256).astype(np.uint16), (n,))
        flat = self.img.reshape(-1, 3)
        for r in np.unique(rq):
            sel = slice(None) if len(rq) and rq[0] == rq[-1] and (rq == r).all() else np.flatnonzero(rq == r)
            dy, dx = self._disc(r)
            x = px[sel, None] + dx[None, :].astype(np.int32)
            y = py[sel, None] + dy[None, :].astype(np.int32)
            ok = ((x >= 0) & (x < self.W) & (y >= 0) & (y < self.H)).ravel()
            lin = (y * self.W + x).ravel()[ok]
            src = np.repeat(np.arange(n, dtype=np.int32)[sel], len(dx))[ok]
            if alpha is None:
                flat[lin] = rgb[src]
            else:
                a = alpha[src][:, None]
                flat[lin] = ((flat[lin] * (256 - a) + rgb[src] * a) >> 8).astype(np.uint8)

    def discs(self, xy: np.ndarray, radius, rgb, min_px: float = 1.6, alpha=None) -> None:
        """Agents as filled discs: radius in meters, at least min_px output pixels."""
        px, py = self.to_px(xy)
        r = np.maximum(np.asarray(radius, np.float64) * self.scale, min_px * self.ss)
        self._stamp(px, py, r, rgb, alpha)

    def segments(self, p0: np.ndarray, p1: np.ndarray, rgb, width_px: float = 1.0, alpha=None, budget: int = 400_000) -> None:
        """Line segments p0 -> p1 (world, (n, 2)), drawn as runs of small discs (at most about `budget` in all)."""
        if not len(p0):
            return
        x0, y0 = self.to_px(p0)
        x1, y1 = self.to_px(p1)
        step = max(1.0, 0.7 * width_px * self.ss)
        m = int(np.clip(np.ceil(np.percentile(np.hypot(x1 - x0, y1 - y0), 95) / step), 1, max(8, budget // len(x0)))) + 1
        t = np.linspace(0, 1, m)[None, :]
        n = len(x0)
        rgb = np.broadcast_to(np.asarray(rgb, np.uint8), (n, 3))
        if alpha is not None and np.ndim(alpha):
            alpha = np.repeat(np.asarray(alpha, np.float32), m)
        self._stamp((x0[:, None] + (x1 - x0)[:, None] * t).ravel(), (y0[:, None] + (y1 - y0)[:, None] * t).ravel(),
                    0.5 * width_px * self.ss, np.repeat(rgb, m, 0), alpha)

    def boxes(self, xy: np.ndarray, angle: np.ndarray, half: np.ndarray, rgb, min_px: float = 1.0, alpha=None) -> None:
        """Filled oriented boxes: centers (n, 2), angles (n,) and half extents (n, 2) in meters, each side at least
        min_px output pixels; filled with a grid of small discs one pixel apart."""
        n = len(xy)
        if not n:
            return
        px, py = self.to_px(xy)
        hw = np.maximum(np.asarray(half, np.float64) * self.scale, 0.5 * min_px * self.ss) - 0.5
        step = 1.0
        nx, ny = np.ceil(2 * hw[:, 0] / step).astype(int) + 1, np.ceil(2 * hw[:, 1] / step).astype(int) + 1
        c, s = np.cos(angle), np.sin(angle)
        rgb = np.broadcast_to(np.asarray(rgb, np.uint8), (n, 3))
        if alpha is not None:
            alpha = np.broadcast_to(np.asarray(alpha, np.float32), (n,))
        for gx, gy in np.unique(np.c_[nx, ny], axis=0):
            sel = np.flatnonzero((nx == gx) & (ny == gy))
            u, v = np.meshgrid(np.linspace(-1, 1, gx), np.linspace(-1, 1, gy))
            u, v = u.ravel()[None] * hw[sel, :1], v.ravel()[None] * hw[sel, 1:]
            ox = u * c[sel, None] - v * s[sel, None]
            oy = -(u * s[sel, None] + v * c[sel, None])  # pixel y points down
            k = u.shape[1]
            self._stamp((px[sel, None] + ox).ravel(), (py[sel, None] + oy).ravel(), 1.0, np.repeat(rgb[sel], k, 0),
                        None if alpha is None else np.repeat(alpha[sel], k))

    def rects(self, boxes: np.ndarray, rgb, alpha: float | None = None) -> None:
        """Axis-aligned boxes (n, 4) = xmin, ymin, xmax, ymax in meters."""
        for b in np.asarray(boxes, np.float64).reshape(-1, 4):
            xa, ya = self.to_px(b[None, [0, 3]])
            xb, yb = self.to_px(b[None, [2, 1]])
            i0, i1 = int(np.clip(np.round(xa[0]), 0, self.W)), int(np.clip(np.round(xb[0]), 0, self.W))
            j0, j1 = int(np.clip(np.round(ya[0]), 0, self.H)), int(np.clip(np.round(yb[0]), 0, self.H))
            if i1 <= i0 or j1 <= j0:
                continue
            reg = self.img[j0:j1, i0:i1]
            reg[:] = rgb if alpha is None else (reg * (1 - alpha) + np.asarray(rgb) * alpha).astype(np.uint8)

    def grid_layer(self, rgb: np.ndarray, origin, cell: float, alpha: float | np.ndarray = 1.0, smooth: bool = True):
        """Resample a grid of colored cells (h, w, 3) to this canvas, for `blend`. Row 0 is the lowest
        y (the layout of murmind.fields); smooth: bilinear, else nearest cell. alpha: scalar or per cell."""
        gh, gw = rgb.shape[:2]
        x0, y1 = self.to_px(np.array([origin[0], origin[1] + gh * cell]))
        x1, y0 = self.to_px(np.array([origin[0] + gw * cell, origin[1]]))
        i0, i1 = int(np.clip(np.floor(x0), 0, self.W)), int(np.clip(np.ceil(x1), 0, self.W))
        j0, j1 = int(np.clip(np.floor(y1), 0, self.H)), int(np.clip(np.ceil(y0), 0, self.H))
        if i1 <= i0 or j1 <= j0:
            return None
        wx, wy = self.to_world(np.arange(i0, i1) + 0.5, np.arange(j0, j1) + 0.5)
        fx, fy = (wx - origin[0]) / cell, (wy - origin[1]) / cell
        m = ((fy >= 0) & (fy < gh))[:, None] & ((fx >= 0) & (fx < gw))[None, :]
        a = np.broadcast_to(np.asarray(alpha, np.float32), (gh, gw))
        src = np.concatenate([rgb.astype(np.float32), a[..., None]], -1)
        if smooth:
            fx, fy = np.clip(fx - 0.5, 0, gw - 1), np.clip(fy - 0.5, 0, gh - 1)
            cx = np.minimum(fx.astype(np.int64), max(gw - 2, 0))
            cy = np.minimum(fy.astype(np.int64), max(gh - 2, 0))
            ux, uy = (fx - cx)[None, :, None], (fy - cy)[:, None, None]
            cx1, cy1 = np.minimum(cx + 1, gw - 1), np.minimum(cy + 1, gh - 1)
            top = src[cy][:, cx] * (1 - ux) + src[cy][:, cx1] * ux
            bot = src[cy1][:, cx] * (1 - ux) + src[cy1][:, cx1] * ux
            out = top * (1 - uy) + bot * uy
        else:
            cx, cy = np.clip(fx.astype(np.int64), 0, gw - 1), np.clip(fy.astype(np.int64), 0, gh - 1)
            out = src[cy][:, cx]
        out[~m] = 0
        return (j0, j1, i0, i1), out[..., :3].round().astype(np.uint16), (out[..., 3:] * 256).round().astype(np.uint16)

    def blend(self, layer) -> None:
        """Draw a layer made by grid_layer."""
        if layer is None:
            return
        (j0, j1, i0, i1), src, a = layer
        reg = self.img[j0:j1, i0:i1]
        reg[:] = ((reg * (256 - a) + src * a) >> 8).astype(np.uint8)

    def grid_image(self, rgb: np.ndarray, origin, cell: float, alpha: float | np.ndarray = 1.0, smooth: bool = True) -> None:
        self.blend(self.grid_layer(rgb, origin, cell, alpha, smooth))

    def image(self) -> Image.Image:
        im = Image.fromarray(self.img)
        return im.reduce(self.ss) if self.ss > 1 else im
