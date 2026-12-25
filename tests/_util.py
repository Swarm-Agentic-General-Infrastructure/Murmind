"""Helpers for the tests: paths, subprocess runs, comparison of outputs without wall-clock values."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
DATA = Path(__file__).resolve().parent / "data"


def subprocess_env() -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    env.setdefault("PYTHONHASHSEED", "0")
    return env


def run_python(args: list, cwd, timeout: float = 600.0) -> str:
    """Run `python <args>` in a fresh process; return stdout, fail the test with the output on a non-zero exit."""
    out = subprocess.run([sys.executable, *map(str, args)], cwd=str(cwd), env=subprocess_env(), capture_output=True,
                         text=True, timeout=timeout)
    if out.returncode:
        pytest.fail(f"python {' '.join(map(str, args))} exited with {out.returncode}\n"
                    f"--- stdout\n{out.stdout[-4000:]}\n--- stderr\n{out.stderr[-4000:]}")
    return out.stdout


# Keys that hold wall-clock values: left out when two runs are compared.
WALL_KEYS = {"wall_s", "wall", "realtime_factor", "latency_p50", "latency_p95", "latency_max", "stall_s", "stall",
             "latencies", "wall_latency", "max_queue", "resumed_from", "time_s", "elapsed",
             "speed", "rps", "wall_t0", "wall_t1", "world_speed", "robot_speed"}  # speed: murmind.speed's numbers


def strip_wall(x, extra=()):
    keys = WALL_KEYS | set(extra)
    if isinstance(x, dict):
        return {k: strip_wall(v, extra) for k, v in x.items() if k not in keys}
    if isinstance(x, list):
        return [strip_wall(v, extra) for v in x]
    return x


def json_lines(text: str, extra=()) -> list:
    """The JSON lines of a text (stdout or a .jsonl file), without wall-clock values; other lines are dropped."""
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("{") or line.startswith("["):
            try:
                rows.append(strip_wall(json.loads(line), extra))
            except json.JSONDecodeError:
                pass
    return rows
