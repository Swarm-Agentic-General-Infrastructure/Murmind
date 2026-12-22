"""Benchmarks: standard collective-behavior tasks, parameter sweeps with seeds, and summaries.

    from murmind import bench
    rows = bench.sweep("flocking", {"coverage": [0.0, 0.1, 0.2]}, seeds=range(5), out="results.jsonl")
    for row in bench.summarize(rows):
        print(row)

or from the command line: python -m murmind.bench --help
"""

from murmind.bench.core import TASKS, Episode, Task, get_task, grid_points, register, run, summarize, sweep
from murmind.bench import tasks as _tasks  # noqa: F401  (registers the built-in tasks)
from murmind.bench import transport as _transport  # noqa: F401
from murmind.bench import foraging as _foraging  # noqa: F401

__all__ = ["TASKS", "Episode", "Task", "get_task", "grid_points", "register", "run", "summarize", "sweep"]
