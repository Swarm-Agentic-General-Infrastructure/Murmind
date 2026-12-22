"""Hook for examples/scenarios/foraging.yaml: seeds, the nest, sensors and a controller from rules.py.

The scenario file gives the world and the robots (in a disc at the center); this hook adds what
a scenario file cannot declare yet (objects and regions) through murmind.bench.foraging.furnish,
and runs the named controller every `decide_every` seconds.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rules  # noqa: E402,F401  (registers the controllers)

from murmind.bench.foraging import CONTROLLERS, Foraging, furnish  # noqa: E402


class ForagingHook:
    def __init__(self, run, nest_radius: float, **params):
        p = {**Foraging.defaults, **params, "n": run.world.n, "half_size": run.world.cfg.half_size}
        self.scene = furnish(run.world, p, run.seed, float(nest_radius))
        self.decide = CONTROLLERS[p["controller"]](self.scene, p, run.seed)
        self.every = float(p["decide_every"])
        self.n_seeds = len(self.scene.seed_ids)

    def on_step(self, run) -> None:
        self.decide()

    def sample(self, run) -> dict:
        return {"delivered": self.scene.regions.delivered("nest"),
                "carrying": float(np.mean(run.world.objects.held.numpy() >= 0)), "messages": self.scene.messages}

    def result(self, run) -> dict:
        t = max(run.world.time, 1e-9)
        got = self.scene.regions.delivered("nest")
        log = self.scene.regions.log()
        half_n = int(np.ceil(0.5 * self.n_seeds))
        return {"delivered": got, "delivered_per_min": 60.0 * got / t, "per_robot_per_min": 60.0 * got / t / run.world.n,
                "time_to_50": log[half_n - 1]["time"] if len(log) >= half_n > 0 else None, "messages": self.scene.messages}
