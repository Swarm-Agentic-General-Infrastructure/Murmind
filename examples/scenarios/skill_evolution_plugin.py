"""Plugin for skill_evolution.yaml: the prompt of examples/skill_evolution/foragers.py as a formatter, and its pick-up notes.

Registers the formatter "forager": the system message (task, answer format, base skills) and the user message
(the robot's own learned skills, then its observation) of foragers.Formatter, built from the declared world,
nest region and sensors. The hook PickupNotes writes, at each of the robot's pick-ups, where it was in its home
frame and how many other free seeds it saw there (read by the formatter), and reports the messages sent.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skill_evolution"))
import foragers  # noqa: E402

from murmind import registry  # noqa: E402

mock_model = foragers.mock_model


def forager_formatter(run, base: list, sense_range: float = 1.0, comm_range: float = 3.0, region: str = "nest",
                      share: bool = False):
    """share: the system message tells the model how to send skills (libraries.transfer with the model trigger)."""
    w = run.world
    nest = run.regions.regions[run.regions.index(region)].radius
    tol = max(nest - 1.0, 0.5 * nest)
    system = foragers.SYSTEM.format(n=w.n, nest=nest, half=w.cfg.half_size, sense=sense_range, comm=comm_range, tol=tol,
                                    tools="\n".join(foragers.tool_lines(base)))
    if share:
        system += foragers.SHARE_SYSTEM.format(comm=comm_range)
    holding = lambda a: bool(w.objects.held.numpy()[a] >= 0)  # noqa: E731
    return foragers.Formatter(system, list(base), {"site": {}}, nest, holding)


registry.register("formatter", "forager", forager_formatter, description="foraging prompt of examples/skill_evolution")


class PickupNotes:
    """Every `every` seconds: the odometry note of each new pick-up, for the formatter."""

    def __init__(self, run, every: float = 0.24):
        self.every = every
        self.end = int(round(run.spec.duration * run.world.cfg.physics_hz))
        self.memory = next(c.render.memory for c in run.cognition.controllers if isinstance(c.render, foragers.Formatter))
        self.home, self.objects = run.sensors["home"], run.sensors["objects"]
        self.held_before = np.zeros(run.world.n, bool)
        self.messages = 0

    def on_step(self, run) -> None:
        w = run.world
        if w.tick >= self.end:
            return
        self.messages = run.cognition.channel.stats["messages"]
        held = w.objects.held.numpy() >= 0
        got = np.flatnonzero(held & ~self.held_before)
        if len(got):
            home = self.home.read("pos")
            free = ((self.objects.read("id") >= 0) & (self.objects.read("holders") == 0)).sum(1)
            for a in got.tolist():
                self.memory["site"][a] = (float(home[a, 0]), float(home[a, 1]), int(free[a]), float(w.time))
        self.held_before = held

    def sample(self, run) -> dict:
        return {"messages": self.messages}

    def result(self, run) -> dict:
        return {"messages": self.messages}
