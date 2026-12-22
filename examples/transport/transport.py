"""Collective transport: robots carry heavy discs to a goal together.

Every disc is so heavy that fewer than `carriers` robots cannot move it. Robots run the local
rule-based controller of the `transport` benchmark (murmind.bench.transport) on top of the
manipulation skills: grasp the nearest object the object sensor sees (preferring objects others
already hold), carry_to the goal, let go when stuck. A delivered disc is removed and a new one
appears elsewhere. The script runs the same swarm for several values of `carriers` and prints
the deliveries; `--out` writes the time series, `--snapshot` the final state for plotting.

    python examples/transport/transport.py --n 400 --objects 40 --carriers 1 2 3 4 --seconds 300
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from murmind.bench.transport import Transport


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--objects", type=int, default=40)
    ap.add_argument("--carriers", type=int, nargs="+", default=[1, 2, 3, 4], help="robots needed to move one disc")
    ap.add_argument("--density", type=float, default=0.1, help="robots per m^2")
    ap.add_argument("--seconds", type=float, default=300.0)
    ap.add_argument("--sample-every", type=float, default=5.0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="time series as JSON lines")
    ap.add_argument("--snapshot", default=None, help="final state of the last run (.npz)")
    ap.add_argument("--record", default=None, help="record the last run to this .mrec file")
    args = ap.parse_args()

    task = Transport()
    out = open(args.out, "w") if args.out else None
    for k in args.carriers:
        p = {**task.defaults, "n": args.n, "objects": args.objects, "density": args.density, "carriers": k,
             "seconds": args.seconds}
        ep = task.build(p, args.seed, args.device)
        w = ep.world
        rec = None
        if args.record and k == args.carriers[-1]:
            from murmind.recording import Recorder

            rec = Recorder(w, args.record, fps=10, info={"example": "transport", **p})
        t0 = time.perf_counter()
        series = [{"t": 0.0, **ep.sample()}]
        while w.time < args.seconds - 1e-9:
            ep.step(min(args.sample_every, args.seconds - w.time))
            series.append({"t": round(w.time, 3), **ep.sample()})
        wall = time.perf_counter() - t0
        res = ep.summarize(series)
        print(json.dumps({"carriers": k, **{a: round(b, 3) if isinstance(b, float) else b for a, b in res.items()},
                          "friction": round(ep.info["scene"]["friction"], 3), "realtime_factor": round(args.seconds / wall, 1)}))
        if out:
            for row in series:
                out.write(json.dumps({"carriers": k, **row}) + "\n")
        if rec:
            rec.close()
        if args.snapshot and k == args.carriers[-1]:
            s = w.objects.state()
            np.savez_compressed(args.snapshot, pos=w.pos.numpy()[:, :2], held=w.objects.held.numpy(),
                                obj_pos=s["pos"][s["alive"]], obj_radius=s["size"][s["alive"], 0],
                                obj_holders=s["held_count"][s["alive"]], goal=np.asarray(ep.info["scene"]["goal"]),
                                goal_radius=ep.info["scene"]["goal_radius"], half=ep.info["scene"]["half_size"],
                                carriers=k, time=w.time)
    if out:
        out.close()


if __name__ == "__main__":
    main()
