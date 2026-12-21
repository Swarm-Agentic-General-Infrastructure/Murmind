"""Command line for the benchmarks.

    python -m murmind.bench list
    python -m murmind.bench run flocking --grid coverage=0,0.1,0.2 --seeds 5 --out flocking.jsonl
    python -m murmind.bench run informed --set models=200 --seeds 3 --out informed.jsonl
    python -m murmind.bench summary flocking.jsonl
"""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path


def _value(s: str):
    for f in (int, float):
        try:
            return f(s)
        except ValueError:
            pass
    return {"true": True, "false": False}.get(s.lower(), s)


def _pairs(items: list[str], many: bool) -> dict:
    out = {}
    for it in items or []:
        k, _, v = it.partition("=")
        out[k] = [_value(x) for x in v.split(",")] if many else _value(v)
    return out


def main() -> None:
    from murmind import bench

    ap = argparse.ArgumentParser(prog="python -m murmind.bench", description="Collective-behavior benchmarks")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="tasks and their parameters")
    r = sub.add_parser("run", help="run a task over a grid of parameters and seeds")
    r.add_argument("task")
    r.add_argument("--set", nargs="*", default=[], metavar="K=V", help="fixed parameters")
    r.add_argument("--grid", nargs="*", default=[], metavar="K=V1,V2", help="parameters to sweep")
    r.add_argument("--seeds", type=int, default=3, help="seeds 0..S-1")
    r.add_argument("--out", default=None, help="results as JSON lines; finished runs are skipped on restart")
    r.add_argument("--device", default="cuda:0")
    r.add_argument("--sample-every", type=float, default=1.0, help="simulated seconds between measurements")
    r.add_argument("--record-dir", default=None, help="also record every run (.mrec)")
    r.add_argument("--plugin", nargs="*", default=[], help="modules to import first, e.g. ones that register tasks")
    s = sub.add_parser("summary", help="mean and 95%% interval per grid point")
    s.add_argument("results")
    s.add_argument("--by", default=None, help="parameters to group by, comma-separated (default: the grid)")
    s.add_argument("--metrics", default=None, help="comma-separated (default: all)")
    a = ap.parse_args()

    if a.cmd == "list":
        for t in bench.TASKS.values():
            print(f"{t.name}: {t.description}")
            print("  " + ", ".join(f"{k}={v}" for k, v in t.defaults.items()))
    elif a.cmd == "run":
        for m in a.plugin:
            importlib.import_module(m)
        rows = bench.sweep(a.task, _pairs(a.grid, True), list(range(a.seeds)), base=_pairs(a.set, False), out=a.out,
                           device=a.device, sample_every=a.sample_every, record_dir=a.record_dir)
        for row in bench.summarize(rows):
            print(json.dumps(row))
    else:
        rows = [json.loads(x) for x in Path(a.results).read_text().splitlines() if x.strip()]
        by = a.by.split(",") if a.by else None
        ms = a.metrics.split(",") if a.metrics else None
        for task in sorted({r["task"] for r in rows}):
            for row in bench.summarize([r for r in rows if r["task"] == task], by, ms):
                print(json.dumps({"task": task, **row}))


if __name__ == "__main__":
    main()
