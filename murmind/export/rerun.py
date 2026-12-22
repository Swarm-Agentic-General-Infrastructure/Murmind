"""Export a recording to a Rerun .rrd file (top-down 2D view) for development.

The same stream as `python -m murmind.viz replay --save` (murmind.viz.replay): agents (dead ones
hidden), headings, obstacles, objects, regions and delivery counts.
"""

from __future__ import annotations

from pathlib import Path

from murmind.recording import Recording


def to_rerun(recording: str | Path | Recording, out: str | Path, stride: int = 1, color_by: str | None = None,
             **kw) -> Path:
    """color_by: a murmind.viz.ColorRule spec, e.g. a per-agent field name (default: "type", the type_id).
    Other keyword arguments go to murmind.viz.replay.replay (start, end, field, captions, objects, regions, ...)."""
    from murmind.viz.replay import replay

    out = Path(out)
    replay(recording, color=color_by or "type", every=stride, save=out, **kw)
    return out
