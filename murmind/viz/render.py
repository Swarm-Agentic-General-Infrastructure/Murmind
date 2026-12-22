"""Top-down video of one or more recordings: layers, cameras, panels side by side, and a small HUD.

A Panel draws one recording through a stack of layers (floor, field heat map, obstacles,
trails, agents, sensor rays, captions, ...) seen through a camera (the whole arena, following
an agent, or keyframes for a zoom or pullback). A Renderer puts panels side by side at the same
simulated time, adds titles, the time and the legends, and writes PNG frames, an MP4 or a GIF.

    from murmind.viz import Panel, Renderer, render
    render("run.mrec", "run.mp4", color="cluster", trails=10)                  # one call
    Renderer([Panel(a, title="uniform"), Panel(b, title="patches")]).render("cmp.gif", every=5)

A recording of a world with objects or regions (murmind.objects, murmind.regions) also shows
them: the regions under everything else, the objects over the agents (those being carried in
their own color), and the objects delivered to each region next to the time.

A layer is any object with `draw(ctx)` (and optionally `reset()` and `legend`); ctx carries the
recording, the frame's fields, the canvas, the agents drawn and their colors, so new per-entity
layers (objects, messages, ...) are small classes.
"""

from __future__ import annotations

import json
import sys
import time as _time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from murmind.recording import Recording
from murmind.viz.canvas import Canvas, View
from murmind.viz.color import CATEGORICAL, ColorRule, Legend, as_rgb, colormap, hex_rgb

_FONTS = ("DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf",
          "/Library/Fonts/Arial.ttf", "C:/Windows/Fonts/arial.ttf")
_font_cache: dict = {}


def font(px: int) -> ImageFont.ImageFont:
    if px not in _font_cache:
        f = None
        for name in _FONTS:
            try:
                f = ImageFont.truetype(name, px)
                break
            except OSError:
                continue
        _font_cache[px] = f or ImageFont.load_default(px)
    return _font_cache[px]


@dataclass
class Style:
    bg: tuple = (25, 26, 28)
    floor: tuple = (36, 38, 41)
    obstacle: tuple = (96, 99, 106)
    text: tuple = (240, 240, 240)
    muted: tuple = (165, 168, 172)
    agent_px: float = 1.6  # smallest disc radius in output pixels
    ss: int = 2  # supersampling


@dataclass
class Ctx:
    """What a layer sees when it draws one frame of one panel."""

    rec: Recording
    frame: dict
    index: int
    t: float
    canvas: Canvas
    style: Style
    alive: np.ndarray  # (N,) bool
    idx: np.ndarray  # agents drawn: alive, in view
    colors: np.ndarray  # (len(idx), 3) uint8
    labels: list = field(default_factory=list)  # (x, y output pixels, text, rgb) drawn on top at output resolution


def _xy(frame: dict) -> np.ndarray:
    return frame["pos"].astype(np.float64)


def _alive(frame: dict, n: int) -> np.ndarray:
    return frame["alive"].astype(bool) if "alive" in frame else np.ones(n, bool)


# ---- layers --------------------------------------------------------------------------------------
class Layer:
    legend: Legend | None = None

    def reset(self) -> None:
        pass

    def key(self, ctx: Ctx):
        """A hashable that changes whenever the layer would draw differently, or None if it changes every
        frame. Leading layers with keys form a background that is drawn once and reused."""
        return None

    def draw(self, ctx: Ctx) -> None:
        raise NotImplementedError


class Floor(Layer):
    def __init__(self, color=None):
        self.color = color

    def key(self, ctx):
        return ("floor", self.color)

    def draw(self, ctx):
        h = ctx.rec.half_size
        ctx.canvas.rects(np.array([[-h, -h, h, h]]), self.color or ctx.style.floor)


class FieldLayer(Layer):
    """A heat map under the agents.

    source: the name of a field snapshot in the recording (Recorder(maps=...)), a static array
    (h, w) over the arena, or a callable t -> array (to regenerate a field the run did not
    record). Multi-layer fields show `layer`, vec2 fields their magnitude. origin, cell: the grid
    (default: the recorded grid, or the arena); a recording without the named snapshot shows none.
    The color range is fixed over the video (given, or from the first frame); alpha: opacity over
    the floor, "value" makes low values transparent.
    smooth: bilinear between cell centers, else square cells.
    """

    def __init__(self, source: str | np.ndarray | Callable, cmap: str = "food", layer: int = 0, vmin=None, vmax=None,
                 alpha: float | str = "value", origin=None, cell=None, title: str | None = None, smooth: bool = True):
        self.source, self.layer, self.vmin, self.vmax, self.alpha, self.smooth = source, layer, vmin, vmax, alpha, smooth
        self._cache = self._last = None
        self.lut, self.origin, self.cell = colormap(cmap), origin, cell
        name = source if isinstance(source, str) else "field"
        self.legend = Legend(title or name, lut=self.lut)

    def _values(self, ctx) -> tuple[np.ndarray, tuple, float]:
        if self._last is not None and self._last[0] == (id(ctx.rec), ctx.t):
            return self._last[1]
        self._last = ((id(ctx.rec), ctx.t), self._load(ctx))
        return self._last[1]

    def _load(self, ctx) -> tuple[np.ndarray, tuple, float]:
        grid = {}
        if isinstance(self.source, str):
            v, grid = ctx.rec.map_at(self.source, ctx.t)
        elif callable(self.source):
            v = self.source(ctx.t)
        else:
            v = self.source
        v = np.asarray(v, np.float32)
        if v.ndim == 4 or (v.ndim == 3 and v.shape[-1] == 2):  # vec2
            v = np.hypot(v[..., 0], v[..., 1])
        if v.ndim == 3:
            v = v[self.layer]
        h = ctx.rec.half_size
        origin = self.origin or grid.get("origin") or (-h, -h)
        cell = self.cell or grid.get("cell") or 2 * h / v.shape[1]
        return v, origin, cell

    def _missing(self, ctx) -> bool:
        return isinstance(self.source, str) and self.source not in ctx.rec.maps

    def key(self, ctx):
        if self._missing(ctx):
            return ("field", None)
        if callable(self.source) and not isinstance(self.source, str):
            return None
        v, origin, cell = self._values(ctx)
        return ("field", hash(v.tobytes()), v.shape, tuple(origin), cell)

    def draw(self, ctx):
        if self._missing(ctx):  # this recording has no such snapshot (e.g. one of several panels)
            self.legend = None
            return
        v, origin, cell = self._values(ctx)
        if self.vmin is None:
            self.vmin = float(np.nanmin(v))
        if self.vmax is None:
            self.vmax = float(np.nanmax(v)) if np.nanmax(v) > self.vmin else self.vmin + 1.0
        self.legend.lo, self.legend.hi = self.vmin, self.vmax
        cv = ctx.canvas
        key = (hash(v.tobytes()), v.shape, tuple(origin), cell, cv.W, cv.H, cv.view.cx, cv.view.cy, cv.view.half_w)
        if self._cache is None or self._cache[0] != key:  # resampling is the slow part; the same field and view reuse it
            t = np.clip((v - self.vmin) / (self.vmax - self.vmin), 0, 1)
            rgb = self.lut[np.nan_to_num(t * (len(self.lut) - 1)).astype(np.int64)]
            a = np.sqrt(t) if self.alpha == "value" else float(self.alpha)
            self._cache = (key, cv.grid_layer(rgb, origin, cell, a, self.smooth))
        cv.blend(self._cache[1])


class Obstacles(Layer):
    """Obstacle boxes that are on at this time (recorded switch events are replayed)."""

    def __init__(self, color=None):
        self.color = color

    def key(self, ctx):
        return ("obstacles", self.color, ctx.rec.box_active_at(ctx.t).tobytes())

    def draw(self, ctx):
        b = ctx.rec.boxes
        if len(b):
            ctx.canvas.rects(b[ctx.rec.box_active_at(ctx.t)], self.color or ctx.style.obstacle)


class Trails(Layer):
    """The path of each agent over the last `length` frames drawn, fading out, in the agent's color.

    seconds: instead, the path over the last `seconds` of simulated time, read from the recording
    at `points` positions whatever frames are drawn (smooth trails in a time-lapse).
    """

    def __init__(self, length: int = 10, width: float = 1.0, fade: float = 0.8, jump: float | None = None,
                 seconds: float | None = None, points: int = 12):
        self.length, self.width, self.fade, self.jump = length, width, fade, jump
        self.seconds, self.points = seconds, points
        self.hist: deque = deque(maxlen=length + 1)
        self._past: dict = {}

    def reset(self):
        self.hist.clear()
        self._past.clear()

    def _recorded(self, ctx) -> list:
        """(xy, alive) at recorded frames over the last `seconds`, oldest first, ending with this frame."""
        rec, fps = ctx.rec, ctx.rec.fps
        stride = max(1, int(round(self.seconds * fps / self.points)))
        ks = list(range(ctx.index, max(ctx.index - int(round(self.seconds * fps)), 0) - 1, -stride))[::-1]
        past = {}
        for k in ks[:-1]:
            if k not in self._past:
                fr = rec.frame(k)
                self._past[k] = (_xy(fr), _alive(fr, rec.n_agents))
            past[k] = self._past[k]
        self._past = past
        return [past[k] for k in ks[:-1]] + [(_xy(ctx.frame), ctx.alive)]

    def draw(self, ctx):
        xy, alive = _xy(ctx.frame), ctx.alive
        if self.seconds is None:
            self.hist.append((xy, alive))
            hs, length = list(self.hist), self.length
        else:
            hs = self._recorded(ctx)
            length = max(1, len(hs) - 1)
        if len(hs) < 2:
            return
        n = len(xy)
        col = np.zeros((n, 3), np.uint8)
        col[ctx.idx] = ctx.colors
        jump = self.jump or 0.2 * ctx.rec.half_size
        q0, q1, c, al = [], [], [], []
        for k in range(len(hs) - 1):  # oldest first, so newer pieces cover older ones
            (p0, a0), (p1, a1) = hs[k], hs[k + 1]
            ok = a0 & a1 & alive & (np.hypot(*(p1 - p0).T) < jump)
            ok[ok] &= ctx.canvas.visible(p1[ok], margin_m=jump)
            s = np.flatnonzero(ok)
            age = (len(hs) - 1 - k) / length
            q0.append(p0[s]), q1.append(p1[s]), c.append(col[s])
            al.append(np.full(len(s), self.fade * (1 - age) ** 1.5 + 0.05, np.float32))
        ctx.canvas.segments(np.concatenate(q0), np.concatenate(q1), np.concatenate(c), self.width, alpha=np.concatenate(al))


class Agents(Layer):
    """Agents as discs of their recorded radius (at least Style.agent_px), optionally with a heading tick."""

    def __init__(self, heading: bool = False, scale: float = 1.0, min_px: float | None = None):
        self.heading, self.scale, self.min_px = heading, scale, min_px

    def draw(self, ctx):
        xy = _xy(ctx.frame)[ctx.idx]
        r = ctx.rec.static["radius"][ctx.idx].astype(np.float64) * self.scale
        ctx.canvas.discs(xy, r, ctx.colors, min_px=self.min_px or ctx.style.agent_px)
        if self.heading and "yaw" in ctx.frame:
            yaw = ctx.frame["yaw"][ctx.idx].astype(np.float64)
            L = np.maximum(2.0 * r, 2.5 * ctx.style.agent_px / ctx.canvas.px_per_m)
            tip = xy + L[:, None] * np.stack([np.cos(yaw), np.sin(yaw)], 1)
            ctx.canvas.segments(xy, tip, ctx.colors, 0.8)


def _ring(canvas: Canvas, xy: np.ndarray, r_m: np.ndarray, rgb, width=1.0, alpha=None, n: int = 28) -> None:
    a = np.linspace(0, 2 * np.pi, n + 1)
    c, s = np.cos(a), np.sin(a)
    p = xy[:, None, :] + r_m[:, None, None] * np.stack([c, s], -1)[None]
    p0, p1 = p[:, :-1].reshape(-1, 2), p[:, 1:].reshape(-1, 2)
    rgb = np.repeat(np.broadcast_to(np.asarray(rgb, np.uint8), (len(xy), 3)), n, 0)
    canvas.segments(p0, p1, rgb, width, alpha=alpha)


class Objects(Layer):
    """Objects of the recording (murmind.objects): discs and oriented boxes of their recorded size.

    color: "type" (a color per object type), or one color for all. carried: the color of objects
    that agents hold (None: as the others); they are drawn last. min_px: the smallest disc radius
    (or box side) in output pixels. A recording without objects shows none.
    """

    def __init__(self, color="type", carried="#ff6056", min_px: float = 1.2, labels: dict | None = None):
        self.by = color
        self.color = None if isinstance(color, str) and color == "type" else as_rgb(color)
        self.carried = None if carried is None else as_rgb(carried)
        self.min_px, self.labels = min_px, labels or {}
        self._types: list = []
        self.legend = None

    def draw(self, ctx):
        fr = ctx.frame
        if "obj_pos" not in fr:
            return
        xy = fr["obj_pos"].astype(np.float64)
        size = fr["obj_size"].astype(np.float64)
        on = fr["obj_alive"].astype(bool)
        on[on] &= ctx.canvas.visible(xy[on], margin_m=float(size.max()) if len(size) else 0.0)
        i = np.flatnonzero(on)
        held = fr["obj_holders"][i] > 0
        if self.color is None:
            ty = fr["obj_type"][i].astype(np.int64)
            for x in np.unique(ty):
                if int(x) not in self._types:
                    self._types.append(int(x))
            self._types.sort()
            pal = {t: CATEGORICAL[(k + 5) % len(CATEGORICAL)] for k, t in enumerate(self._types)}
            col = np.empty((len(i), 3), np.uint8)
            for t in np.unique(ty):
                col[ty == t] = pal[int(t)]
            entries = [(f"object {self.labels.get(t, t)}" if len(pal) > 1 else "object", rgb) for t, rgb in pal.items()]
        else:
            col = np.broadcast_to(self.color, (len(i), 3)).copy()
            entries = [("object", self.color)]
        if self.carried is not None:
            col[held] = self.carried
            entries.append(("carried", self.carried))
        self.legend = Legend("", entries)
        order = np.argsort(held, kind="stable")  # carried ones on top
        i, col = i[order], col[order]
        box = fr["obj_shape"][i] == 1
        d = ~box
        ctx.canvas.discs(xy[i[d]], size[i[d], 0], col[d], min_px=self.min_px)
        if box.any():
            b = i[box]
            ctx.canvas.boxes(xy[b], fr["obj_angle"][b].astype(np.float64), size[b], col[box], min_px=2 * self.min_px)


class Regions(Layer):
    """Regions of the recording (murmind.regions), e.g. a nest: discs and boxes, faintly filled and outlined.
    A recording without regions shows none."""

    def __init__(self, color="#a08660", fill_alpha: float = 0.18, outline: float = 1.0):
        self.color, self.fill_alpha, self.outline = as_rgb(color), fill_alpha, outline

    def key(self, ctx):
        return ("regions", tuple(self.color), self.fill_alpha, self.outline)

    def draw(self, ctx):
        cv = ctx.canvas
        for r in ctx.rec.regions:
            if r["shape"] == "polygon":  # outline only
                for ring in r["rings"]:
                    c = np.asarray(ring, np.float64)
                    cv.segments(c, np.roll(c, -1, 0), self.color, max(self.outline, 1.0))
            elif r["shape"] == "box":
                x0, y0, x1, y1 = r["box"]
                cv.rects(np.array([r["box"]]), self.color, alpha=self.fill_alpha)
                if self.outline:
                    c = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float64)
                    cv.segments(c, np.roll(c, -1, 0), self.color, self.outline)
            else:
                xy, rad = np.array([r["center"]], np.float64), float(r["radius"])
                cv.discs(xy, rad, self.color, min_px=0.0, alpha=self.fill_alpha)
                if self.outline:
                    n = int(np.clip(rad * cv.scale / 3, 24, 256))
                    _ring(cv, xy, np.array([rad]), self.color, self.outline, n=n)


class Pulses(Layer):
    """A ring that grows and fades around agents just after an event, e.g. sending a message.

    field: a recorded per-agent field with the simulated time of each agent's latest event (e.g.
    Recorder(extra={"sent_at": (fn, np.float32)})). The ring shows for `hold` seconds after the
    event and grows to `radius` meters (e.g. the radio range). A recording without the field shows none.
    """

    def __init__(self, field: str, hold: float = 2.0, radius: float = 3.0, color="#58c4f5", width: float = 1.0,
                 alpha: float = 0.9):
        self.field, self.hold, self.radius, self.width, self.alpha = field, hold, radius, width, alpha
        self.color = as_rgb(color)

    def draw(self, ctx):
        if self.field not in ctx.frame:
            return
        age = ctx.t - ctx.frame[self.field].astype(np.float64)
        a = np.flatnonzero(ctx.alive & (age >= 0) & (age < self.hold))
        if not len(a):
            return
        u = age[a] / self.hold
        n = 32
        _ring(ctx.canvas, _xy(ctx.frame)[a], self.radius * (0.4 + 0.6 * np.sqrt(u)), self.color, self.width,
              alpha=np.repeat(self.alpha * (1.0 - 0.8 * u), n), n=n)


class Rings(Layer):
    """A ring around selected agents (e.g. the one a camera follows, or model agents)."""

    def __init__(self, agents, color="#f5f5f5", radius_px: float = 7.0, width: float = 1.2):
        self.agents, self.color, self.radius_px, self.width = np.atleast_1d(agents), hex_rgb(color), radius_px, width

    def draw(self, ctx):
        a = self.agents[ctx.alive[self.agents]]
        if len(a):
            _ring(ctx.canvas, _xy(ctx.frame)[a], np.full(len(a), self.radius_px / ctx.canvas.px_per_m), self.color, self.width)


class Rays(Layer):
    """Range-sensor beams of selected agents from a recorded output, e.g. Recorder(extra=lidar.record_fields()).

    field: the recorded (N, beams) ranges, e.g. "lidar.ranges". angles: beam angles in the body
    frame (Lidar.angles()); default evenly over `fov` like Lidar. agents: which agents (default
    all whose ranges are nonzero). Hits (range below the largest) get a dot.
    """

    def __init__(self, field: str = "lidar.ranges", agents=None, angles=None, fov: float = 2 * np.pi,
                 color="#ffd166", alpha: float = 0.7):
        self.field, self.agents, self.angles, self.fov = field, agents, angles, fov
        self.color, self.alpha = hex_rgb(color), alpha
        self.max_range = None

    def draw(self, ctx):
        rng = ctx.frame[self.field].astype(np.float64)
        nb = rng.shape[1]
        if self.angles is None:
            self.angles = (np.arange(nb) * 2 * np.pi / nb if self.fov >= 2 * np.pi - 1e-6
                           else np.linspace(-self.fov / 2, self.fov / 2, nb))
        a = (np.flatnonzero(rng.max(1) > 0) if self.agents is None else np.atleast_1d(self.agents))
        a = a[ctx.alive[a]]
        if not len(a):
            return
        self.max_range = max(self.max_range or 0.0, float(rng.max()))
        xy = _xy(ctx.frame)[a]
        yaw = ctx.frame["yaw"][a].astype(np.float64)[:, None] + np.asarray(self.angles)[None]
        r = rng[a]
        end = xy[:, None, :] + r[..., None] * np.stack([np.cos(yaw), np.sin(yaw)], -1)
        p0 = np.repeat(xy, nb, 0)
        ctx.canvas.segments(p0, end.reshape(-1, 2), self.color, 1.0, alpha=self.alpha)
        hit = (r < 0.999 * self.max_range).ravel()
        ctx.canvas.discs(end.reshape(-1, 2)[hit], 0.0, self.color, min_px=1.3)


class FovWedge(Layer):
    """The field of view of selected agents (e.g. a camera): two edges and an arc."""

    def __init__(self, agents, fov: float, range: float, color="#8ecae6", alpha: float = 0.7):
        self.agents, self.fov, self.range, self.color, self.alpha = np.atleast_1d(agents), fov, range, hex_rgb(color), alpha

    def draw(self, ctx):
        a = self.agents[ctx.alive[self.agents]]
        if not len(a):
            return
        xy = _xy(ctx.frame)[a]
        yaw = ctx.frame["yaw"][a].astype(np.float64)
        ang = yaw[:, None] + np.linspace(-self.fov / 2, self.fov / 2, 25)[None]
        arc = xy[:, None, :] + self.range * np.stack([np.cos(ang), np.sin(ang)], -1)
        p0 = np.concatenate([xy, xy, arc[:, :-1].reshape(-1, 2)])
        p1 = np.concatenate([arc[:, 0], arc[:, -1], arc[:, 1:].reshape(-1, 2)])
        ctx.canvas.segments(p0, p1, self.color, 0.9, alpha=self.alpha)


def _call_text(c: dict) -> str:
    args = c.get("args") or {}
    s = ", ".join(f"{k}={round(v, 1) if isinstance(v, float) else v}" for k, v in args.items())
    return f"{c.get('skill')}({s})" if s else str(c.get("skill"))


def read_decisions(path: str | Path) -> dict[int, list[tuple[float, str]]]:
    """Per agent, its decisions from a DecisionLog file (murmind.records) as (time, short text)."""
    out: dict[int, list] = {}
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if "type" in r or "agent" not in r:
                continue
            d = r.get("decision")
            if d is None:
                text = "(invalid answer)" if r.get("error") else ""
            else:
                text = " > ".join(_call_text(c) for c in d.get("skill_calls", []))
                msgs = [m.get("text", "") for m in d.get("messages", [])]
                if msgs:
                    m = msgs[0] if len(msgs[0]) <= 36 else msgs[0][:35] + "…"
                    text = (text + "  " if text else "") + f'"{m}"'
            if text:
                out.setdefault(int(r["agent"]), []).append((float(r["t"]), text))
    for v in out.values():
        v.sort(key=lambda x: x[0])
    return out


class Captions(Layer):
    """The latest skill call or message of model agents, as a caption next to the agent.

    log: a DecisionLog file or its parsed form (read_decisions). An agent's caption shows for
    `hold` seconds after its decision; at most `max_items` (the most recent) at a time. agents:
    only these agents.
    """

    def __init__(self, log, agents=None, hold: float = 6.0, max_items: int = 6, ring: bool = True,
                 color="#f5f5f5", max_chars: int = 48):
        self.dec = read_decisions(log) if isinstance(log, (str, Path)) else log
        if agents is not None:
            keep = set(np.atleast_1d(agents).tolist())
            self.dec = {a: v for a, v in self.dec.items() if a in keep}
        self.hold, self.max_items, self.ring, self.color, self.max_chars = hold, max_items, ring, hex_rgb(color), max_chars
        self._t = {a: np.array([x[0] for x in v]) for a, v in self.dec.items()}

    def draw(self, ctx):
        now = []
        for a, ts in self._t.items():
            k = np.searchsorted(ts, ctx.t, "right") - 1
            if k >= 0 and ctx.t - ts[k] <= self.hold and ctx.alive[a]:
                now.append((ts[k], a, self.dec[a][k][1]))
        now.sort(reverse=True)
        now = now[: self.max_items]
        if not now:
            return
        a = np.array([x[1] for x in now])
        xy = _xy(ctx.frame)[a]
        vis = ctx.canvas.visible(xy)
        if self.ring:
            _ring(ctx.canvas, xy[vis], np.full(vis.sum(), 6.0 / ctx.canvas.px_per_m), self.color, 1.2)
        px, py = ctx.canvas.to_px(xy)
        ss = ctx.canvas.ss
        for (td, _, text), x, y, v in zip(now, px, py, vis):
            if v:
                if len(text) > self.max_chars:
                    text = text[: self.max_chars - 1] + "…"
                ctx.labels.append((x / ss + 9, y / ss - 9, text, tuple(self.color)))


# ---- cameras -------------------------------------------------------------------------------------
class Camera:
    """The whole arena (with a small margin)."""

    def __init__(self, margin: float = 0.02):
        self.margin = margin

    def reset(self):
        pass

    def view(self, rec: Recording, frame: dict, t: float, aspect: float) -> View:
        h = rec.half_size * (1 + self.margin)
        return View(0.0, 0.0, h * max(1.0, aspect))


class Follow(Camera):
    """Follow one agent with a window `half_width` meters wide; smooth in (0, 1) lags the motion."""

    def __init__(self, agent: int, half_width: float = 10.0, smooth: float = 0.0):
        self.agent, self.half_width, self.smooth = agent, half_width, smooth
        self.c = None

    def reset(self):
        self.c = None

    def view(self, rec, frame, t, aspect):
        p = frame["pos"][self.agent].astype(np.float64)
        alive = _alive(frame, len(frame["pos"]))[self.agent]
        if self.c is None:
            self.c = p
        elif alive:
            self.c = self.smooth * self.c + (1 - self.smooth) * p
        return View(float(self.c[0]), float(self.c[1]), self.half_width)


class Keyframes(Camera):
    """A scripted camera: keys (t, cx, cy, half_width) interpolated in time (eased; the width
    geometrically), e.g. a zoom from one robot out to the whole swarm."""

    def __init__(self, keys):
        k = np.asarray(keys, np.float64).reshape(-1, 4)
        self.keys = k[np.argsort(k[:, 0], kind="stable")]

    def view(self, rec, frame, t, aspect):
        k = self.keys
        if t <= k[0, 0] or len(k) == 1:
            c = k[0]
        elif t >= k[-1, 0]:
            c = k[-1]
        else:
            j = int(np.searchsorted(k[:, 0], t, "right") - 1)
            u = (t - k[j, 0]) / (k[j + 1, 0] - k[j, 0])
            u = u * u * (3 - 2 * u)
            c = np.r_[0, k[j, 1:3] + u * (k[j + 1, 1:3] - k[j, 1:3]), k[j, 3] * (k[j + 1, 3] / k[j, 3]) ** u]
        return View(float(c[1]), float(c[2]), float(c[3]))


# ---- panel and renderer --------------------------------------------------------------------------
class Panel:
    """One recording seen through a camera, drawn with a stack of layers.

    color: a ColorRule or its `by` string (see ColorRule). Without `layers` the default stack is
    Floor, FieldLayer(field) if given, Regions if recorded, Obstacles, Trails(trails) if trails > 0,
    Agents(heading), Objects if recorded, and then `extra` layers (rays, captions, ...). objects,
    regions: True for the default layer, a layer to use instead, or False for none.
    """

    def __init__(self, rec: str | Path | Recording, color: str | ColorRule = "cluster", layers: list | None = None,
                 camera: Camera | None = None, title: str | None = None, trails: int = 0, field=None,
                 heading: bool = False, extra: list | None = None, style: Style | None = None,
                 objects: bool | Layer = True, regions: bool | Layer = True):
        self.rec = rec if isinstance(rec, Recording) else Recording(rec)
        self.color = color if isinstance(color, ColorRule) else ColorRule(color)
        self.style = style or Style()
        if layers is None:
            layers = [Floor()]
            if field is not None:
                layers.append(field if isinstance(field, Layer) else FieldLayer(field))
            if regions and self.rec.regions:
                layers.append(regions if isinstance(regions, Layer) else Regions())
            layers.append(Obstacles())
            if trails:
                layers.append(trails if isinstance(trails, Layer) else Trails(trails))
            layers.append(Agents(heading=heading))
            if objects and self.rec.n_objects:
                layers.append(objects if isinstance(objects, Layer) else Objects())
        self.layers = layers + list(extra or [])
        self.camera = camera or Camera()
        self.title = title
        self.times = self.rec.times()
        self.last_ctx: Ctx | None = None
        self._bg = None

    def reset(self) -> None:
        self.color.reset()
        self.camera.reset()
        for layer in self.layers:
            layer.reset()

    def index_at(self, t: float) -> int:
        return int(np.clip(np.searchsorted(self.times, t + 1e-9, "right") - 1, 0, len(self.times) - 1))

    def draw(self, t: float, w: int, h: int) -> Image.Image:
        i = self.index_at(t)
        fr = self.rec.frame(i)
        tf = float(fr["time"])
        view = self.camera.view(self.rec, fr, tf, w / h)
        cv = Canvas(w, h, view, self.style.ss, self.style.bg, fill=False)
        alive = _alive(fr, self.rec.n_agents)
        idx = np.flatnonzero(alive)
        colors = self.color(self.rec, fr, idx)  # on all alive agents, so cluster tracking sees the whole swarm
        vis = cv.visible(_xy(fr)[idx], margin_m=1.0)
        ctx = Ctx(self.rec, fr, i, tf, cv, self.style, alive, idx[vis], np.asarray(colors)[vis])
        keys = []
        for layer in self.layers:  # the background: leading layers that say when they change
            k = layer.key(ctx)
            if k is None:
                break
            keys.append(k)
        bg_key = (w, h, view.cx, view.cy, view.half_w, *keys)
        if self._bg is not None and self._bg[0] == bg_key:
            np.copyto(cv.img, self._bg[1])
        else:
            cv.img.reshape(-1, 3)[:] = np.asarray(self.style.bg, np.uint8)
            for layer in self.layers[: len(keys)]:
                layer.draw(ctx)
            self._bg = (bg_key, cv.img.copy())
        for layer in self.layers[len(keys):]:
            layer.draw(ctx)
        img = cv.image()
        if ctx.labels:
            d = ImageDraw.Draw(img, "RGBA")
            f = font(max(10, round(h / 56)))
            placed = []
            for x, y, text, rgb in ctx.labels:  # move a label down past the ones already placed; drop it if it does not fit
                for _ in range(8):
                    x0, y0, x1, y1 = d.textbbox((x, y), text, font=f, anchor="lm")
                    box = (x0 - 4, y0 - 3, x1 + 4, y1 + 3)
                    hit = next((b for b in placed if box[0] < b[2] and b[0] < box[2] and box[1] < b[3] and b[1] < box[3]), None)
                    if hit is None:
                        break
                    y += hit[3] - box[1] + 1
                if hit is None and box[3] <= h:
                    placed.append(box)
                    d.rectangle(box, fill=(0, 0, 0, 150))
                    d.text((x, y), text, font=f, fill=rgb, anchor="lm")
        self.last_ctx = ctx
        return img

    def legends(self) -> list[Legend]:
        lg = self.color.legend
        out = [lg] if lg and (lg.entries or lg.lut is not None) else []
        return out + [layer.legend for layer in self.layers if getattr(layer, "legend", None) is not None]


def delivered_text(rec: Recording, frame: dict) -> str:
    """"   delivered: N" (one delivering region) or "   delivered: nest N, depot M" from a recorded frame."""
    got = [(r["name"], int(frame["region_count"][k])) for k, r in enumerate(rec.regions) if r.get("deliver")]
    if not got:
        return ""
    return f"   delivered: {got[0][1]:,}" if len(got) == 1 else "   delivered: " + ", ".join(f"{n} {c:,}" for n, c in got)


def fmt_time(t: float) -> str:
    if t < 120:
        return f"t = {t:.1f} s"
    if t < 7200:
        return f"t = {t / 60:.1f} min"
    return f"t = {t / 3600:.2f} h"


class Renderer:
    """Panels side by side at the same simulated time, with titles, time and legends.

    size: (width, height) of each panel in pixels (an int is a square). The time axis is that of
    the first panel's recording; the other panels show their latest frame at or before each time.
    """

    def __init__(self, panels: list[Panel], size: int | tuple[int, int] = 720, title: str | None = None,
                 hud: bool = True, gap: int = 16):
        self.panels = panels
        self.pw, self.ph = (size, size) if isinstance(size, int) else size
        self.title, self.hud, self.gap = title, hud, gap
        self.style = panels[0].style
        u = self.ph / 720
        self.f_title, self.f_text, self.f_small = font(round(20 * u)), font(round(15 * u)), font(round(13 * u))
        self.pad = round(14 * u) if hud else 0
        titled = title or any(p.title for p in panels)
        self.top = round(44 * u) if hud and titled else self.pad
        self.bottom = round(62 * u) if hud else 0
        self.W = len(panels) * self.pw + (len(panels) - 1) * gap + 2 * self.pad
        self.H = self.top + self.ph + self.bottom
        self.W += self.W % 2
        self.H += self.H % 2

    def times(self, every: int = 1, start: float | None = None, end: float | None = None) -> np.ndarray:
        t = self.panels[0].times
        sel = np.ones(len(t), bool)
        if start is not None:
            sel &= t >= start - 1e-9
        if end is not None:
            sel &= t <= end + 1e-9
        return t[sel][:: max(1, every)]

    def frame(self, t: float, dt: float | None = None, fps: float | None = None) -> Image.Image:
        img = Image.new("RGB", (self.W, self.H), self.style.bg)
        d = ImageDraw.Draw(img)
        u = self.ph / 720
        for k, p in enumerate(self.panels):
            x = self.pad + k * (self.pw + self.gap)
            img.paste(p.draw(t, self.pw, self.ph), (x, self.top))
            if not self.hud:
                continue
            if p.title:
                d.text((x + self.pw / 2, self.top - round(12 * u)), p.title, font=self.f_title, fill=self.style.text, anchor="ms")
            ctx = p.last_ctx
            line = fmt_time(ctx.t)
            if dt and fps:
                sp = dt * fps
                line += "   (real time)" if abs(sp - 1) < 0.15 else f"   ({sp:.3g}x)"
            if "alive" in ctx.frame:
                line += f"   {int(ctx.alive.sum()):,} alive"
            if "region_count" in ctx.frame:
                line += delivered_text(p.rec, ctx.frame)
            y = self.top + self.ph + round(20 * u)
            d.text((x, y), line, font=self.f_text, fill=self.style.muted, anchor="ls")
            lx = x
            for lg in p.legends():
                lx = self._legend(img, d, lx, y + round(24 * u), lg, u) + round(22 * u)
        if self.hud and self.title:
            d.text((self.W / 2, self.top - round(12 * u)) if len(self.panels) == 1 and not self.panels[0].title
                   else (self.W / 2, round(22 * u)), self.title, font=self.f_title, fill=self.style.text, anchor="ms")
        return img

    def _legend(self, img: Image.Image, d: ImageDraw.ImageDraw, x: float, y: float, lg: Legend, u: float) -> float:
        f, col = self.f_small, self.style.muted
        if lg.title:
            d.text((x, y), lg.title, font=f, fill=col, anchor="ls")
            x = d.textbbox((x, y), lg.title, font=f, anchor="ls")[2] + round(10 * u)
        if lg.lut is not None:
            w, hh = round(110 * u), round(9 * u)
            lo = f"{lg.lo:.3g}"
            d.text((x, y), lo, font=f, fill=col, anchor="ls")
            x = d.textbbox((x, y), lo, font=f, anchor="ls")[2] + round(6 * u)
            bar = Image.fromarray(np.repeat(lg.lut[None, np.linspace(0, len(lg.lut) - 1, w).astype(int)], hh, 0))
            img.paste(bar, (int(x), int(y - hh - round(1 * u))))
            x += w + round(6 * u)
            hi = f"{lg.hi:.3g}"
            d.text((x, y), hi, font=f, fill=col, anchor="ls")
            return d.textbbox((x, y), hi, font=f, anchor="ls")[2]
        r = round(5 * u)
        for label, rgb in lg.entries:
            d.ellipse((x, y - 2 * r - round(1 * u), x + 2 * r, y - round(1 * u)), fill=tuple(int(c) for c in rgb))
            if not label:
                x += 2 * r + round(3 * u)
                continue
            x += 2 * r + round(5 * u)
            d.text((x, y), label, font=f, fill=col, anchor="ls")
            x = d.textbbox((x, y), label, font=f, anchor="ls")[2] + round(12 * u)
        return x

    def render(self, out: str | Path, every: int = 1, start: float | None = None, end: float | None = None,
               fps: float = 10.0, gif_width: int | None = None, frames_dir: str | Path | None = None,
               progress: bool = True) -> Path:
        """Write all frames (every k-th recorded frame between start and end) to out (.mp4, .gif or a directory)."""
        from murmind.viz.encode import FrameWriter

        ts = self.times(every, start, end)
        for p in self.panels:
            p.reset()
        wall = _time.time()
        with FrameWriter(out, fps, gif_width=gif_width, frames_dir=frames_dir) as w:
            for k, t in enumerate(ts):
                dt = (ts[min(k + 1, len(ts) - 1)] - ts[max(k - 1, 0)]) / max(1, min(k + 1, len(ts) - 1) - max(k - 1, 0))
                w.write(self.frame(float(t), dt, fps))
                if progress and (k % 25 == 0 or k == len(ts) - 1):
                    print(f"\rframe {k + 1}/{len(ts)}  {(k + 1) / (_time.time() - wall):.1f} frames/s", end="", file=sys.stderr)
            path = w.close()
        if progress:
            print(file=sys.stderr)
        return path


def render(recordings, out: str | Path, color: str = "cluster", trails: int = 0, every: int = 1, size: int = 720,
           titles=None, field=None, heading: bool = False, camera: Camera | None = None, extra=None,
           title: str | None = None, objects: bool | Layer = True, regions: bool | Layer = True, **kw) -> Path:
    """Render one recording, or several side by side, to out (.mp4, .gif or a directory of PNGs)."""
    recs = [recordings] if isinstance(recordings, (str, Path, Recording)) else list(recordings)
    titles = titles or [None] * len(recs)
    panels = [Panel(r, color=color, trails=trails, field=field, heading=heading, title=tt,
                    camera=camera if len(recs) == 1 else None, extra=extra, objects=objects, regions=regions)
              for r, tt in zip(recs, titles)]
    return Renderer(panels, size=size, title=title).render(out, every=every, **kw)
