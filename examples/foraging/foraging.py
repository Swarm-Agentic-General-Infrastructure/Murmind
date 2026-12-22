"""Central-place collective foraging: robots leave a central nest, find seeds and carry them home.

Runs the `foraging` benchmark (murmind.bench.foraging) with the controllers of rules.py over a
grid of environments and seeds, prints one line per run and a table of means per grid point.

    python examples/foraging/foraging.py --controllers random fidelity --clustering 0 1 --seeds 3
    python examples/foraging/foraging.py --distribution random power_law clustered
    python examples/foraging/foraging.py --controllers model --n 200 --seconds 300
    python examples/foraging/foraging.py --set comm_range=10 heavy_fraction=0.2 --record foraging.mrec
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rules  # noqa: E402,F401  (registers the controllers)

from murmind import bench  # noqa: E402
from murmind.bench.__main__ import _value  # noqa: E402

METRICS = ("delivered", "delivered_per_min", "per_robot_per_min", "time_to_50", "carrying", "messages")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--controllers", nargs="+", default=["random", "fidelity"], help="random, fidelity, model")
    ap.add_argument("--clustering", type=float, nargs="+", default=[0.0, 1.0], help="0 uniform .. 1 all seeds in piles")
    ap.add_argument("--distribution", nargs="*", default=None,
                    help="instead of --clustering: random, clustered, power_law (Hecker and Moses 2015)")
    ap.add_argument("--n", type=int, nargs="+", default=[100], help="robots")
    ap.add_argument("--seeds", type=int, default=3, help="random seeds 0..S-1")
    ap.add_argument("--seconds", type=float, default=600.0)
    ap.add_argument("--set", nargs="*", default=[], metavar="K=V", help="other task parameters (see murmind.bench.foraging)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=None, help="every run with its time series, as JSON lines")
    ap.add_argument("--record", default=None, help="record the first run to this .mrec file")
    args = ap.parse_args()

    base = {k: _value(v) for k, v in (s.split("=", 1) for s in args.set)}
    out = open(args.out, "w") if args.out else None
    table: dict[tuple, list] = {}
    first = True
    envs = [{"distribution": d} for d in args.distribution] if args.distribution else [{"clustering": c} for c in args.clustering]
    for ctrl, env, n in itertools.product(args.controllers, envs, args.n):
        c = next(iter(env.values()))
        for seed in range(args.seeds):
            p = {**base, "controller": ctrl, **env, "n": n, "seconds": args.seconds}
            r = bench.run("foraging", p, seed=seed, device=args.device, sample_every=5.0,
                          record=args.record if first else None)
            first = False
            res = r["result"]
            print(json.dumps({"controller": ctrl, **env, "n": n, "seed": seed, **res,
                              "realtime_factor": r["realtime_factor"]}), flush=True)
            table.setdefault((ctrl, c, n), []).append(res)
            if out:
                out.write(json.dumps(r) + "\n")
    if out:
        out.close()
    print(f"\n{'controller':>10} {'seeds':>10} {'n':>6} " + " ".join(f"{m:>18}" for m in METRICS))
    for (ctrl, c, n), rs in table.items():
        cells = []
        for m in METRICS:
            v = np.array([x[m] for x in rs if x.get(m) is not None], float)
            cells.append(f"{v.mean():9.2f} +- {v.std():5.2f}" if len(v) else f"{'-':>18}")
        print(f"{ctrl:>10} {c:>10} {n:>6} " + " ".join(f"{x:>18}" for x in cells))


if __name__ == "__main__":
    main()
