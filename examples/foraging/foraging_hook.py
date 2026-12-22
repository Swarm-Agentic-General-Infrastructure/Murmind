"""Hook for examples/scenarios/foraging.yaml: the rule controllers of rules.py on the declared seeds, nest and sensors.

The scenario file declares the world, the robots, the seeds (objects), the nest (a region) and the sensors
(home vector, object sensor, radio); this hook gives them to a controller of rules.py, by name, and runs it
every `decide_every` seconds (not at the end of the run, when nothing follows), and reports the
messages it sent.
"""

from __future__ import annotations

import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent))
import rules  # noqa: E402,F401  (registers the controllers)

from murmind.bench.foraging import CONTROLLERS, Foraging, ForagingScene  # noqa: E402


class ForagingRules:
    def __init__(self, run, controller: str = "random", seeds_set: str = "seeds", **params):
        w = run.world
        p = {**Foraging.defaults, **params, "controller": controller, "n": w.n, "half_size": w.cfg.half_size}
        nest = run.regions.regions[run.regions.index("nest")].radius
        ids = run.objects[seeds_set]
        heavy = ids[w.objects.type_id.numpy()[ids] == 1]
        self.scene = ForagingScene(w, run.regions, run.sensors["home"], run.sensors["objects"], run.sensors["rab"],
                                   nest, p, ids, heavy)
        self.decide = CONTROLLERS[controller](self.scene, p, run.seed)
        self.every = float(p["decide_every"])
        self.end = int(round(run.spec.duration * run.world.cfg.physics_hz))

    def on_step(self, run) -> None:
        if run.world.tick < self.end:
            self.decide()

    def sample(self, run) -> dict:
        return {"messages": self.scene.messages}

    def result(self, run) -> dict:
        return {"messages": self.scene.messages}
