"""Command line: run, sweep, validate and summarize scenario files; list the registered plugins.

    murmind run scenario.yaml [--set k=v ...] [--out dir] [--resume checkpoint.mckpt]
    murmind run flocking ...          (a scenario that ships with Murmind; murmind scenarios lists them)
    murmind sweep scenario.yaml --grid k=v1,v2 ... [--set k=v ...] --seeds 3 --out runs.jsonl
    murmind summary runs.jsonl
    murmind validate scenario.yaml [--set k=v ...]
    murmind list [kind]
    murmind schema
    murmind scenarios
    murmind viz | export | bench | dataset | serve | loadtest ...   (python -m murmind.<module> ...)

Keys are dotted paths into the scenario file (vars.n, environment.resources.length, agents.flock.count).
Values are read as JSON when they parse (3, 0.5, true, [1, 2]) and as text otherwise.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from murmind import __version__


def _pairs(items: list[str], many: bool) -> dict:
    from murmind.scenario import ScenarioError, parse_value

    out = {}
    for it in items or []:
        k, eq, v = it.partition("=")
        if not eq:
            raise ScenarioError(f"expected key=value, got {it!r}")
        out[k] = [parse_value(x) for x in v.split(",")] if many else parse_value(v)
    return out


def grid_file(path: str | None) -> tuple[dict, dict, int | None]:
    """A sweep file: {grid: {key: [values]}, set: {key: value}, seeds: S} -> (grid, set, seeds)."""
    if not path:
        return {}, {}, None
    from murmind.scenario import ScenarioError, read

    d = read(path)
    grid = d.get("grid") or {}
    if not isinstance(grid, dict) or not all(isinstance(v, list) for v in grid.values()):
        raise ScenarioError(f"{path}: grid is key -> [values]")
    return grid, dict(d.get("set") or {}), d.get("seeds")


def _list(kind: str | None) -> None:
    from importlib.metadata import entry_points

    from murmind import bench, registry, scenario

    scenario._builtins()
    import murmind.skilllearn  # noqa: F401  (operators and selection rules of skill libraries)

    for k in registry.KINDS if kind is None else [kind]:
        print(f"{k}:")
        for e in registry.registry.entries(k):
            desc = e.meta.get("description") or (getattr(e.obj, "__doc__", None) or "").strip().split("\n")[0]
            print(f"  {e.name:22s} {desc[:90] if isinstance(desc, str) else ''}")
    if kind is None:
        print("task (murmind.bench):")
        for t in bench.TASKS.values():
            print(f"  {t.name:22s} {t.description[:90]}")
        print(f"plugins (entry points {registry.GROUP!r}):")
        for ep in entry_points(group=registry.GROUP):
            print(f"  {ep.name:22s} {ep.value}")


FORWARD = {"viz": ("murmind.viz", "render or replay recordings"), "export": ("murmind.export", "export recordings (USD, Rerun)"),
           "bench": ("murmind.bench", "built-in benchmark tasks"), "dataset": ("murmind.dataset", "decision logs to datasets"),
           "serve": ("murmind.serve", "start model servers (vLLM)"), "loadtest": ("murmind.loadtest", "load test model servers"),
           "stages": ("murmind.stages", "staged training: an individual pool, then groups growing by newcomers")}


def _forward(cmd: str, rest: list[str]) -> int:
    import runpy

    mod = FORWARD[cmd][0]
    old = sys.argv
    sys.argv = [f"murmind {cmd}", *rest]
    try:
        runpy.run_module(mod, run_name="__main__", alter_sys=True)
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    finally:
        sys.argv = old
    return 0


def _sweep_generations(sc, base: dict, grid: dict, seeds: int, out: str | None, device: str | None) -> list[dict]:
    """A sweep of a scenario with generations or populations: one row per grid point and seed (the last generation's
    numbers; with populations, <population>/<metric>), resumable like murmind.bench.sweep."""
    from murmind import bench

    rows, done = [], set()
    if out and Path(out).exists():
        for line in Path(out).read_text().splitlines():
            r = json.loads(line)
            if r.get("task") == sc.name:
                rows.append(r)
                done.add(bench.core._key({k: r["params"][k] for k in r.get("grid", {})} | {"_base": r.get("base", {})},
                                         r["seed"]))
    for gp in bench.grid_points(grid):
        for seed in range(seeds):
            if bench.core._key(gp | {"_base": base}, seed) in done:
                continue
            r = sc.with_overrides({**gp, "seed": seed}).run(device=device)
            row = {"task": sc.name, "params": {**base, **gp}, "seed": seed, "result": r["result"], "series": r["series"],
                   "grid": gp, "base": base, "wall_s": r["wall_s"]}
            rows.append(row)
            print(json.dumps({"grid": gp, "seed": seed, **r["result"]}), flush=True)
            if out:
                Path(out).parent.mkdir(parents=True, exist_ok=True)
                with open(out, "a") as f:
                    f.write(json.dumps(row) + "\n")
    return rows


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] in FORWARD:
        return _forward(argv[0], argv[1:])
    ap = argparse.ArgumentParser(prog="murmind", description="Murmind scenarios: run, sweep, validate, summarize")
    ap.add_argument("--version", action="version", version=f"murmind {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run a scenario once")
    r.add_argument("scenario")
    r.add_argument("--set", nargs="*", default=[], metavar="K=V", help="overrides (dotted keys)")
    r.add_argument("--out", default=None, help="output directory (metrics, result, recording, logs)")
    r.add_argument("--device", default=None)
    r.add_argument("--quiet", action="store_true")
    r.add_argument("--resume", default=None, metavar="CKPT", help="continue from a checkpoint of this scenario")
    s = sub.add_parser("sweep", help="run a grid of overrides with several seeds (resumable)")
    s.add_argument("scenario")
    s.add_argument("--grid", nargs="*", default=[], metavar="K=V1,V2", help="keys to vary")
    s.add_argument("--set", nargs="*", default=[], metavar="K=V", help="fixed overrides")
    s.add_argument("--seeds", type=int, default=None, help="seeds 0..S-1 (default 3, or the grid file's)")
    s.add_argument("--grid-file", default=None, help="a sweep file: {grid: {key: [values]}, set: {...}, seeds: S}; "
                                                      "--grid and --set add to it")
    s.add_argument("--out", default=None, help="results as JSON lines; finished runs are skipped on restart")
    s.add_argument("--device", default=None)
    s.add_argument("--record-dir", default=None, help="also record every run (.mrec)")
    m = sub.add_parser("summary", help="mean and 95%% interval per grid point")
    m.add_argument("results")
    m.add_argument("--by", default=None, help="keys to group by, comma-separated (default: the grid)")
    m.add_argument("--metrics", default=None, help="comma-separated (default: all)")
    v = sub.add_parser("validate", help="check a scenario without running it")
    v.add_argument("scenario")
    v.add_argument("--set", nargs="*", default=[], metavar="K=V")
    li = sub.add_parser("list", help="registered skills, sensors, fields, backends, scenes, metrics, ... and plugins")
    li.add_argument("kind", nargs="?", default=None)
    sub.add_parser("schema", help="print the scenario schema reference (Markdown)")
    sub.add_parser("scenarios", help="scenarios that ship with Murmind (murmind run <name>)")
    for name, (mod, desc) in FORWARD.items():
        sub.add_parser(name, help=f"{desc} (python -m {mod}; arguments are passed on)", add_help=False)
    a = ap.parse_args(argv)
    if a.cmd == "scenarios":
        from murmind import scenarios

        for name in scenarios.names():
            print(f"{name:18s} {scenarios.describe(name)}")
        return 0

    from murmind import scenario
    from murmind.scenario import ScenarioError

    try:
        if a.cmd == "run":
            sc = scenario.load(a.scenario, _pairs(a.set, False))
            r = sc.run(out=a.out, device=a.device, verbose=not a.quiet, resume=a.resume)
            print(json.dumps({"scenario": sc.name, "seed": sc.spec.seed, **r["result"], "wall_s": r["wall_s"],
                              "realtime_factor": r["realtime_factor"]}))
        elif a.cmd == "sweep":
            from murmind import bench

            fgrid, fset, fseeds = grid_file(a.grid_file)
            base, grid = {**fset, **_pairs(a.set, False)}, {**fgrid, **_pairs(a.grid, True)}
            a.seeds = a.seeds if a.seeds is not None else (fseeds or 3)
            sc = scenario.load(a.scenario, base)
            for point in bench.grid_points(grid):  # every grid point must be a valid scenario before anything runs
                sc.with_overrides(point)
            device = a.device or sc.spec.world.get("device", "cuda:0")
            if sc.spec.generations is not None or sc.populations:
                rows = _sweep_generations(sc, base, grid, a.seeds, a.out, device)
                for row in bench.summarize(rows):
                    print(json.dumps(row))
                return 0
            rows = bench.sweep(sc.task([*base, *grid]), grid, list(range(a.seeds)), base=base, out=a.out, device=device,
                               sample_every=sc.spec.metrics.every, record_dir=a.record_dir)
            for row in bench.summarize(rows):
                print(json.dumps(row))
        elif a.cmd == "summary":
            from murmind import bench

            rows = [json.loads(x) for x in Path(a.results).read_text().splitlines() if x.strip()]
            by = a.by.split(",") if a.by else None
            ms = a.metrics.split(",") if a.metrics else None
            for task in sorted({r["task"] for r in rows}):
                for row in bench.summarize([r for r in rows if r["task"] == task], by, ms):
                    print(json.dumps({"task": task, **row}))
        elif a.cmd == "validate":
            sc = scenario.load(a.scenario, _pairs(a.set, False))
            s = sc.spec
            n = sum(g.count for g in s.agents)
            print(f"ok: {sc.name}: {n} agents in {len(s.agents)} group(s), {s.duration} s, "
                  f"world half_size {s.world['half_size']}")
            for name, p in sc.populations:
                print(f"  population {name}: {sum(g.count for g in p.spec.agents)} agents, seed {p.spec.seed}")
        elif a.cmd == "list":
            _list(a.kind)
        else:
            print(scenario.reference())
    except (ScenarioError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
