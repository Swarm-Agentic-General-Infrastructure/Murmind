"""Benchmark runner: tasks, runs over parameter grids and seeds, and summaries.

A task builds an episode from parameters and a seed: the world (scene, agents, controllers),
how to measure it while it runs, and how to reduce the measurements to a few numbers. The
runner steps the episode, can switch off a share of the agents mid-run (robustness), saves the
parameters, scene and seed with every result, and runs grids of parameters with several seeds.
"""

from __future__ import annotations

import itertools
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from murmind import registry


@dataclass
class Episode:
    world: object
    seconds: float
    sample: Callable[[], dict]  # measurements at the current time (observer side)
    summarize: Callable[[list], dict]  # the time series reduced to final numbers
    step: Callable[[float], None] | None = None  # advance by dt simulated seconds; default world.step
    failable: np.ndarray | None = None  # agents that may be switched off; default all
    info: dict = field(default_factory=dict)  # e.g. the scene parameters
    close: Callable[[], None] | None = None


class Task:
    name = ""
    description = ""
    defaults: dict = {}

    def build(self, p: dict, seed: int, device: str) -> Episode:
        raise NotImplementedError


TASKS = registry.view("task")  # name -> Task: the plugin registry's kind "task" (built-in and third-party tasks)


def register(task: Task) -> Task:
    """Register a task under its name (kind "task" of murmind.registry; a task of the same name is replaced)."""
    registry.register("task", task.name, task, replace=True, description=task.description)
    return task


def get_task(name: str) -> Task:
    if not registry.has("task", name):
        raise KeyError(f"unknown task {name!r}; available: {', '.join(TASKS)}")
    return registry.get("task", name)


def _round(d: dict) -> dict:
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}


def run(task: Task | str, params: dict | None = None, seed: int = 0, device: str = "cuda:0", sample_every: float = 1.0,
        record: str | None = None, record_fps: float = 10.0, verbose: bool = False) -> dict:
    """Run one episode and return its parameters, time series and final numbers.

    Generic parameters, for every task: fail_fraction and fail_at switch that share of the
    (failable) agents to STOP at that time, to measure robustness.
    """
    from murmind.recording import Recorder
    from murmind.skills import Skill

    task = get_task(task) if isinstance(task, str) else task
    unknown = set(params or {}) - set(task.defaults) - {"fail_fraction", "fail_at"}
    if unknown:
        raise KeyError(f"task {task.name} has no parameters {sorted(unknown)}; it has {sorted(task.defaults)}")
    p = {"fail_fraction": 0.0, "fail_at": 0.0, **task.defaults, **(params or {})}
    ep = task.build(p, seed, device)
    world = ep.world
    step = ep.step or (lambda dt: world.step(int(round(dt * world.cfg.physics_hz))))
    rec = None
    if record:
        rec = Recorder(world, record, fps=record_fps,
                       info={"task": task.name, "params": p, "seed": seed, **ep.info})
    world.step(1)
    world.sync()
    series = [{"t": 0.0, **_round(ep.sample())}]
    failed = None
    t0 = time.perf_counter()
    while world.time < ep.seconds - 1e-9:
        dt = min(sample_every, ep.seconds - world.time)
        if failed is None and p["fail_fraction"] > 0 and world.time + dt >= p["fail_at"]:
            if p["fail_at"] > world.time:
                step(p["fail_at"] - world.time)
                world.sync()
                series.append({"t": round(world.time, 3), **_round(ep.sample())})
            pool = np.arange(world.n) if ep.failable is None else np.asarray(ep.failable)
            k = int(round(p["fail_fraction"] * len(pool)))
            failed = np.random.default_rng(seed + 7919).choice(pool, k, replace=False)
            world.set_skill(failed, Skill.STOP, [])
            dt = min(sample_every, ep.seconds - world.time)
        step(dt)
        world.sync()
        row = {"t": round(world.time, 3), **_round(ep.sample())}
        series.append(row)
        if verbose:
            print(json.dumps(row), flush=True)
    wall = time.perf_counter() - t0
    result = _round(ep.summarize(series))
    if rec:
        rec.close()
    if ep.close:
        ep.close()
    return {"task": task.name, "params": p, "seed": seed, "result": result, "series": series,
            "wall_s": round(wall, 2), "realtime_factor": round(ep.seconds / max(wall, 1e-9), 2), **ep.info}


def grid_points(grid: dict[str, list]) -> list[dict]:
    keys = list(grid)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(grid[k] for k in keys))]


def _key(p: dict, seed: int) -> str:
    return json.dumps({"p": p, "seed": seed}, sort_keys=True)


def sweep(task: Task | str, grid: dict[str, list], seeds: list[int], base: dict | None = None, out: str | None = None,
          device: str = "cuda:0", sample_every: float = 1.0, record_dir: str | None = None, verbose: bool = True) -> list[dict]:
    """Run every grid point with every seed. With `out` (JSON lines) finished runs are kept and
    skipped when the sweep is started again, so a long sweep can be resumed."""
    task = get_task(task) if isinstance(task, str) else task
    rows, done = [], set()
    if out and Path(out).exists():
        for line in Path(out).read_text().splitlines():
            r = json.loads(line)
            if r.get("task") == task.name:
                rows.append(r)
                done.add(_key({k: r["params"][k] for k in r.get("grid", {})} | {"_base": r.get("base", {})}, r["seed"]))
    points = grid_points(grid)
    for gp in points:
        for s in seeds:
            k = _key(gp | {"_base": base or {}}, s)
            if k in done:
                continue
            rec = None
            if record_dir:
                tag = "_".join(f"{a}{b}" for a, b in gp.items()) or "base"
                rec = str(Path(record_dir) / f"{task.name}_{tag}_s{s}.mrec")
            r = run(task, {**(base or {}), **gp}, seed=s, device=device, sample_every=sample_every, record=rec)
            r["grid"], r["base"] = gp, base or {}
            rows.append(r)
            if verbose:
                print(json.dumps({"grid": gp, "seed": s, **r["result"], "realtime_factor": r["realtime_factor"]}), flush=True)
            if out:
                Path(out).parent.mkdir(parents=True, exist_ok=True)
                with open(out, "a") as f:
                    f.write(json.dumps(r) + "\n")
    return rows


_T95 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26, 10: 2.23,
        12: 2.18, 15: 2.13, 20: 2.09, 30: 2.04}


def _t95(df: int) -> float:
    if df <= 0:
        return float("nan")
    for k in sorted(_T95):
        if df <= k:
            return _T95[k]
    return 1.96


def summarize(rows: list[dict], by: list[str] | None = None, metrics: list[str] | None = None) -> list[dict]:
    """Mean and 95% confidence half-width of each final number, per combination of `by` parameters
    (default: the grid parameters of the runs)."""
    if not rows:
        return []
    by = by or sorted({k for r in rows for k in r.get("grid", {})})
    groups: dict[tuple, list] = {}
    for r in rows:
        groups.setdefault(tuple(r["params"].get(k) for k in by), []).append(r)
    out = []
    for key, rs in sorted(groups.items(), key=lambda kv: [(v is None, v) for v in kv[0]]):
        names = metrics or sorted({m for r in rs for m, v in r["result"].items() if isinstance(v, (int, float)) and v is not None})
        row = {**dict(zip(by, key)), "runs": len(rs)}
        for m in names:
            v = np.array([r["result"][m] for r in rs if isinstance(r["result"].get(m), (int, float))], float)
            if len(v) == 0:
                continue
            row[m] = round(float(v.mean()), 4)
            if len(v) > 1:
                row[m + "_ci95"] = round(float(_t95(len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))), 4)
        out.append(row)
    return out
