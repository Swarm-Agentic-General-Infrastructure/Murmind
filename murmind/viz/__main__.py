"""Command line for murmind.viz.

    python -m murmind.viz render run.mrec --out run.mp4 [--color cluster] [--trails 10] [--every 10]
    python -m murmind.viz render a.mrec --compare b.mrec --titles uniform patches --out cmp.gif
    python -m murmind.viz render run.mrec --out t30.png --at 30          # one frame
    python -m murmind.viz render forage.mrec --out f.gif --every 25 --trail-seconds 5 --pulses sent_at
    python -m murmind.viz replay run.mrec [--save run.rrd]               # Rerun desktop viewer
    python -m murmind.viz info run.mrec                                  # what a recording holds
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def _field(arg: str | None):
    if arg is None:
        return None
    return np.load(arg) if arg.endswith(".npy") else arg


def cmd_render(a) -> None:
    from murmind.viz.color import ColorRule
    from murmind.viz.render import (Camera, Captions, FieldLayer, Follow, FovWedge, Keyframes, Objects, Panel, Pulses, Rays,
                                    Regions, Renderer, Rings, Trails)

    recs = [a.recording, *(a.compare or [])]
    titles = a.titles or ([Path(r).stem for r in recs] if len(recs) > 1 else [None])
    panels = []
    for r, title in zip(recs, titles):
        extra = []
        if a.rays:
            extra.append(Rays(a.rays, agents=a.agents, fov=np.radians(a.fov)))
        if a.wedge:
            extra.append(FovWedge(a.agents, np.radians(a.wedge[0]), a.wedge[1]))
        if a.follow is not None:
            extra.append(Rings([a.follow]))
        elif a.agents and not a.rays and not a.wedge:
            extra.append(Rings(a.agents))
        if a.pulses:
            extra.append(Pulses(a.pulses, hold=a.pulse_hold, radius=a.pulse_radius))
        if a.captions:
            extra.append(Captions(a.captions, max_items=a.max_captions))
        cam = Camera()
        if a.follow is not None:
            cam = Follow(a.follow, half_width=a.zoom, smooth=0.6)
        elif a.keys:
            cam = Keyframes(np.asarray(a.keys, float).reshape(-1, 4))
        field = FieldLayer(_field(a.field), cmap=a.field_cmap) if a.field else None
        color = ColorRule(a.color, vmin=a.vmin, vmax=a.vmax, cmap=a.cmap, range_from=panels[0].color if panels else None)
        trails = Trails(seconds=a.trail_seconds) if a.trail_seconds else a.trails
        objects = not a.no_objects and Objects(a.object_color, carried=None if a.carried_color == "none" else a.carried_color)
        regions = not a.no_regions and Regions()
        panels.append(Panel(r, color=color, trails=trails, field=field, heading=a.heading, camera=cam, title=title,
                            extra=extra, objects=objects, regions=regions))
    size = (a.size, a.height or a.size)
    rd = Renderer(panels, size=size, title=a.title, hud=not a.no_hud)
    out = Path(a.out)
    if out.suffix.lower() in (".png", ".jpg"):
        ts = rd.times(1, a.start, a.at)
        for p in panels:  # warm up trails and cluster colors on the frames before
            p.reset()
        warm = ts[-max(1, a.trails + 1):] if a.trails else ts[-1:]
        for t in warm:
            img = rd.frame(float(t))
        out.parent.mkdir(parents=True, exist_ok=True)
        img.save(out)
        print("wrote", out)
        return
    path = rd.render(out, every=a.every, start=a.start, end=a.end, fps=a.fps, gif_width=a.gif_width, frames_dir=a.frames)
    print("wrote", path)


def cmd_replay(a) -> None:
    from murmind.viz.replay import replay

    replay(a.recording, color=a.color, every=a.every, start=a.start, end=a.end, field=a.field, captions=a.captions,
           save=a.save, heading=not a.no_heading, objects=not a.no_objects, regions=not a.no_regions)
    print("wrote" if a.save else "sent to the viewer", a.save or "")


def cmd_info(a) -> None:
    from murmind.recording import Recording

    rec = Recording(a.recording)
    t = rec.times()
    print(f"{a.recording}: {rec.n_agents} agents, {rec.n_frames} frames at {rec.fps:g} fps, t = {t[0]:.1f} .. {t[-1]:.1f} s")
    print("arena half size", rec.half_size, "m;", len(rec.boxes), "obstacles;", len(rec.events), "events")
    fr = rec.frame(0)
    for k in rec.fields:
        print(f"  {k:24s} {fr[k].dtype}  {fr[k].shape[1:]}")
    for k, m in rec.maps.items():
        print(f"  map {k:20s} grid {m['shape']} cell {m['cell']}")
    if rec.n_objects:
        print(f"  {rec.n_objects} object slots (obj_* fields)")
    for r in rec.regions:
        geom = f"box {r['box']}" if r["shape"] == "box" else f"disc at {r['center']} radius {r['radius']:g}" \
            if r["shape"] == "disc" else f"polygon, {len(r['rings'])} ring(s), bounds {r['box']}"
        print(f"  region {r['name']}: {geom}" + (f", delivers ({r['deliver']})" if r.get("deliver") else ""))
    traits = rec.meta.get("info", {}).get("traits")
    if traits:
        print("  traits (params columns):", ", ".join(traits))


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m murmind.viz")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("render", help="top-down video, GIF, PNG frames or one image")
    r.add_argument("recording")
    r.add_argument("--out", required=True, help=".mp4, .gif, .png (one frame) or a directory for PNG frames")
    r.add_argument("--compare", nargs="+", help="more recordings side by side, at the same simulated time")
    r.add_argument("--titles", nargs="+")
    r.add_argument("--title", help="one line over the whole frame")
    r.add_argument("--color", default="cluster",
                   help="cluster, type, heading, speed, #rrggbb, a recorded field (skill, energy, ...), field:k or a trait")
    r.add_argument("--vmin", type=float)
    r.add_argument("--vmax", type=float)
    r.add_argument("--cmap", default="viridis", help="viridis, magma, cool, diverging")
    r.add_argument("--trails", type=int, default=0, help="trail length in drawn frames")
    r.add_argument("--heading", action="store_true", help="heading ticks")
    r.add_argument("--field", help="heat map: a field snapshot in the recording, or an (h, w) .npy over the arena")
    r.add_argument("--field-cmap", default="food")
    r.add_argument("--every", type=int, default=1, help="draw every k-th recorded frame (time-lapse)")
    r.add_argument("--start", type=float)
    r.add_argument("--end", type=float)
    r.add_argument("--at", type=float, help="time of the single frame when --out is an image (default: the end)")
    r.add_argument("--fps", type=float, default=10.0, help="frames per second of the video")
    r.add_argument("--size", type=int, default=720, help="panel width in pixels")
    r.add_argument("--height", type=int, help="panel height (default: square)")
    r.add_argument("--gif-width", type=int, help="scale the GIF to this width")
    r.add_argument("--frames", help="also keep the PNG frames in this directory")
    r.add_argument("--no-hud", action="store_true", help="no titles, time or legend")
    r.add_argument("--follow", type=int, help="camera follows this agent")
    r.add_argument("--zoom", type=float, default=10.0, help="half width of the window [m] when following")
    r.add_argument("--keys", type=float, nargs="+", help="camera keyframes: t cx cy half_width ...")
    r.add_argument("--agents", type=int, nargs="+", help="agents for --rays, --wedge, or to ring")
    r.add_argument("--rays", help="recorded range sensor output to draw, e.g. lidar.ranges")
    r.add_argument("--fov", type=float, default=360.0, help="field of view of --rays [deg]")
    r.add_argument("--wedge", type=float, nargs=2, metavar=("FOV_DEG", "RANGE"), help="camera field of view of --agents")
    r.add_argument("--captions", help="DecisionLog file: show the latest skill call or message of model agents")
    r.add_argument("--max-captions", type=int, default=6)
    r.add_argument("--trail-seconds", type=float, help="trails over this much simulated time, whatever --every")
    r.add_argument("--no-objects", action="store_true", help="do not draw recorded objects")
    r.add_argument("--object-color", default="type", help="type or #rrggbb")
    r.add_argument("--carried-color", default="#ff6056", help="objects held by agents (none: as the others)")
    r.add_argument("--no-regions", action="store_true", help="do not draw recorded regions")
    r.add_argument("--pulses", help="recorded per-agent time of an event (e.g. a message sent): a ring after it")
    r.add_argument("--pulse-hold", type=float, default=2.0, help="seconds a pulse ring shows")
    r.add_argument("--pulse-radius", type=float, default=3.0, help="radius the ring grows to [m]")
    r.set_defaults(fn=cmd_render)

    p = sub.add_parser("replay", help="open the recording in the Rerun desktop viewer")
    p.add_argument("recording")
    p.add_argument("--color", default="cluster")
    p.add_argument("--every", type=int, default=1)
    p.add_argument("--start", type=float)
    p.add_argument("--end", type=float)
    p.add_argument("--field", help="field snapshot in the recording to show as a heat map")
    p.add_argument("--captions", help="DecisionLog file")
    p.add_argument("--save", help="write a .rrd file instead of opening the viewer")
    p.add_argument("--no-heading", action="store_true")
    p.add_argument("--no-objects", action="store_true")
    p.add_argument("--no-regions", action="store_true")
    p.set_defaults(fn=cmd_replay)

    i = sub.add_parser("info", help="what a recording holds")
    i.add_argument("recording")
    i.set_defaults(fn=cmd_info)

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
