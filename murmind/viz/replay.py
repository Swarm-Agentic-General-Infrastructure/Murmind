"""Interactive replay in the Rerun desktop viewer (rerun-sdk): a timeline to scrub, zoom and pan,
and per-agent selection that shows the agent's recorded values.

    python -m murmind.viz replay run.mrec [--color cluster] [--every 2] [--captions decisions.jsonl]
    replay("run.mrec")                       # opens the native viewer and streams the recording to it
    replay("run.mrec", save="run.rrd")       # or writes a .rrd file to open later with `rerun run.rrd`

The viewer shows world coordinates in meters with y up (logged as (x, -y), since Rerun's 2D
views point y down). Entities: `arena` (floor), `obstacles`, `field/<name>` (heat map),
`swarm/agents` (one point per alive agent; its instance id is the agent id, and every recorded
per-agent value is attached, so selecting a point shows them), `swarm/heading`, and
`swarm/captions` (latest skill call or message of model agents, from a DecisionLog).

LiveViewer streams a running World the same way, as an observer with an integer `every`, so the
steps in between still run as CUDA graphs:

    viewer = LiveViewer(world, fps=10)       # opens the viewer
    world.step(...)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from murmind.recording import Recording
from murmind.viz.color import ColorRule, colormap


def _rr():
    try:
        import rerun as rr
    except ImportError as e:  # pragma: no cover
        raise ImportError("murmind.viz replay needs rerun-sdk: pip install 'murmind[viz]' or pip install rerun-sdk") from e
    return rr


def _blueprint(half: float):
    """One 2D view of the arena on a dark background, with the time panel open."""
    import rerun.blueprint as rrb

    return rrb.Blueprint(rrb.Spatial2DView(origin="/", name="swarm", background=[25, 26, 28],
                                           visual_bounds=rrb.VisualBounds2D(x_range=[-half, half], y_range=[-half, half])),
                         rrb.TimePanel(timeline="sim_time"), collapse_panels=False)


def _flip(xy: np.ndarray) -> np.ndarray:
    out = np.asarray(xy, np.float32).copy()
    out[:, 1] *= -1
    return out


class _Logger:
    """Logs frames (dicts of per-agent arrays) of one swarm to a Rerun stream."""

    def __init__(self, rr, half_size: float, radius: np.ndarray, color: ColorRule, heading: bool = True,
                 boxes: np.ndarray | None = None, captions: dict | None = None):
        self.rr, self.half, self.radius, self.color, self.heading = rr, half_size, radius.astype(np.float32), color, heading
        self.boxes = boxes if boxes is not None else np.zeros((0, 4), np.float32)
        self.captions = captions or {}
        self._cap_t = {a: np.array([x[0] for x in v]) for a, v in self.captions.items()}
        self._active = None
        self._field_lut = colormap("food")
        self._field_range: dict = {}
        h = half_size
        rr.log("arena", rr.Boxes2D(mins=[-h, -h], sizes=[2 * h, 2 * h], colors=[[70, 72, 78]], draw_order=-10), static=True)

    def obstacles(self, active: np.ndarray) -> None:
        rr = self.rr
        if self._active is not None and np.array_equal(active, self._active):
            return
        self._active = active.copy()
        b = self.boxes[active]
        mins = np.c_[b[:, 0], -b[:, 3]]
        rr.log("obstacles", rr.Boxes2D(mins=mins, sizes=b[:, 2:] - b[:, :2], colors=[[96, 99, 106]], draw_order=-5))

    def field(self, name: str, v: np.ndarray, origin, cell: float) -> None:
        rr = self.rr
        v = np.asarray(v, np.float32)
        if v.ndim == 4 or (v.ndim == 3 and v.shape[-1] == 2):
            v = np.hypot(v[..., 0], v[..., 1])
        if v.ndim == 3:
            v = v[0]
        lo, hi = self._field_range.setdefault(name, (float(v.min()), float(max(v.max(), v.min() + 1e-6))))
        t = np.clip((v - lo) / (hi - lo), 0, 1)
        img = self._field_lut[(t * 255).astype(np.int64)][::-1]  # row 0 at the top (highest y)
        top = origin[1] + v.shape[0] * cell
        rr.log(f"field/{name}", rr.Transform3D(translation=[origin[0], -top, 0], scale=[cell, cell, 1]))
        rr.log(f"field/{name}", rr.Image(img, draw_order=-8))

    def frame(self, rec, fr: dict, t: float, extra_values: bool = True) -> None:
        rr = self.rr
        rr.set_time("sim_time", duration=float(t))
        n = len(fr["pos"])
        alive = fr["alive"].astype(bool) if "alive" in fr else np.ones(n, bool)
        idx = np.flatnonzero(alive)
        xy = _flip(fr["pos"][idx])
        col = np.asarray(self.color(rec, fr, idx), np.uint8)
        values = {}
        if extra_values:
            for k, v in fr.items():
                if k in ("pos", "time") or np.ndim(v) == 0:
                    continue
                v = np.asarray(v)[idx]
                if v.ndim == 1:
                    values[k] = v.astype(np.float32 if v.dtype.kind == "f" else np.int64)
                elif v.ndim == 2 and v.shape[1] <= 8:
                    for j in range(v.shape[1]):
                        values[f"{k}[{j}]"] = v[:, j].astype(np.float32)
        values["agent"] = idx.astype(np.int64)
        rr.log("swarm/agents", rr.Points2D(xy, radii=self.radius[idx], colors=col), rr.AnyValues(**values))
        if self.heading and "yaw" in fr:
            yaw = fr["yaw"][idx].astype(np.float32)
            r = self.radius[idx]
            rr.log("swarm/heading", rr.Arrows2D(origins=xy, vectors=np.c_[np.cos(yaw), -np.sin(yaw)] * (2 * r[:, None]),
                                                colors=col))
        if self.captions:
            pts, labels = [], []
            for a, ts in self._cap_t.items():
                k = np.searchsorted(ts, t, "right") - 1
                if k >= 0 and alive[a]:
                    pts.append(fr["pos"][a])
                    labels.append(self.captions[a][k][1])
            if pts:
                rr.log("swarm/captions", rr.Points2D(_flip(np.array(pts)), radii=0.3, colors=[[245, 245, 245]], labels=labels,
                                                     show_labels=True))


def replay(recording: str | Path | Recording, color: str = "cluster", every: int = 1, start: float | None = None,
           end: float | None = None, field: str | None = None, captions: str | Path | None = None, save: str | Path | None = None,
           heading: bool = True, spawn: bool = True, values: bool = True) -> None:
    """Send a recording to the Rerun viewer (spawned as a desktop app), or to a .rrd file with `save`.

    color: as ColorRule. field: name of a field snapshot in the recording. captions: a DecisionLog file.
    values: attach every recorded per-agent value to the points (shown when an agent is selected).
    """
    rr = _rr()
    rec = recording if isinstance(recording, Recording) else Recording(recording)
    rr.init("murmind", spawn=False)
    bp = _blueprint(rec.half_size * 1.02)
    if save:
        rr.save(str(save), default_blueprint=bp)
    elif spawn:
        rr.spawn(default_blueprint=bp)
    from murmind.viz.render import read_decisions
    log = _Logger(rr, rec.half_size, rec.static["radius"], ColorRule(color), heading, rec.boxes,
                  read_decisions(captions) if captions else None)
    times = rec.times()
    for i, fr in enumerate(rec):
        t = float(times[i])
        if i % every or (start is not None and t < start) or (end is not None and t > end):
            continue
        log.frame(rec, fr, t, values)
        if len(rec.boxes):
            log.obstacles(rec.box_active_at(t))
        if field:
            v, g = rec.map_at(field, t)
            log.field(field, v, g["origin"], g["cell"])
    rr.disconnect()


class LiveViewer:
    """Observer that streams a running World to the Rerun viewer `fps` times per simulated second.

    `every` is an integer number of physics ticks, so the steps in between run as CUDA graphs.
    fields: names of world fields to show as heat maps (sent every `field_every`-th frame).
    """

    def __init__(self, world, fps: float = 10.0, color: str = "cluster", fields=(), field_every: int = 10,
                 save: str | Path | None = None, attrs: bool = True, heading: bool = True):
        rr = _rr()
        self.rr, self.world = rr, world
        self.every = max(1, round(world.cfg.physics_hz / fps))
        self.fields, self.field_every, self.attrs = tuple(fields), field_every, attrs
        rr.init("murmind-live", spawn=False)
        bp = _blueprint(world.cfg.half_size * 1.02)
        rr.save(str(save), default_blueprint=bp) if save else rr.spawn(default_blueprint=bp)
        self.log = _Logger(rr, world.cfg.half_size, world.radius.numpy(), ColorRule(color), heading, world.env.boxes)
        self._rec = _LiveRec(world)
        self.n = 0
        world.attach(self)

    def on_tick(self, world) -> None:
        if world.tick % self.every:
            return
        w = world
        fr = {"pos": w.pos.numpy()[:, :2], "yaw": np.arctan2(*w.heading.numpy()[:, 1::-1].T), "alive": w.alive.numpy(),
              "skill": w.skill.numpy()}
        if self.attrs:
            for k in getattr(w, "attr", {}):
                fr[k] = w.attr[k].numpy()
        self.log.frame(self._rec, fr, w.time)
        if len(w.env.boxes):
            self.log.obstacles(np.asarray(w.env.active, bool))
        if self.n % self.field_every == 0:
            for name in self.fields:
                f = w.fields[name]
                self.log.field(name, f.numpy(), f.grid.origin, f.grid.cell)
        self.n += 1

    def close(self) -> None:
        self.world.detach(self)
        self.rr.disconnect()


class _LiveRec:
    """The bits of a Recording that ColorRule reads, for a live World."""

    def __init__(self, world):
        self.static = {"type_id": world.type_id.numpy() if hasattr(world.type_id, "numpy") else np.asarray(world.type_id)}
        self.meta = {"info": {}}
        self.fields = ()
