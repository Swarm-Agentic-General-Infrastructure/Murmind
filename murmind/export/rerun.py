"""Export a recording to a Rerun .rrd file (top-down 2D view) for development."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from murmind.recording import Recording

PALETTE = np.array([[42, 120, 181], [227, 120, 33], [77, 158, 82], [140, 140, 140]], np.uint8)


def to_rerun(recording: str | Path | Recording, out: str | Path, stride: int = 1) -> Path:
    import rerun as rr

    rec = recording if isinstance(recording, Recording) else Recording(recording)
    out = Path(out)
    rr.init("murmind", spawn=False)
    rr.save(str(out))
    h = rec.half_size
    rr.log("arena", rr.Boxes2D(mins=[-h, -h], sizes=[2 * h, 2 * h]), static=True)
    type_id = rec.static["type_id"].astype(np.int64)
    colors = PALETTE[np.minimum(type_id, len(PALETTE) - 1)]
    radii = rec.static["radius"].astype(np.float32)
    for i, f in enumerate(rec):
        if i % stride:
            continue
        rr.set_time("sim_time", duration=float(f["time"]))
        rr.log("swarm/agents", rr.Points2D(f["pos"], radii=radii, colors=colors))
        if "yaw" in f:
            yaw = f["yaw"].astype(np.float32)
            vec = np.stack([np.cos(yaw), np.sin(yaw)], 1) * (2 * radii[:, None])
            rr.log("swarm/heading", rr.Arrows2D(origins=f["pos"], vectors=vec, colors=colors))
    rr.disconnect()
    return out
