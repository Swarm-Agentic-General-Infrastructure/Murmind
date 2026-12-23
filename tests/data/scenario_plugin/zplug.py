"""Test plugin: a registered controller, an extension, a placement, an event source and a latency, by name."""
import numpy as np

from murmind import registry
from murmind.agents import Decision, RuleController, SkillCall


@registry.register("controller", "goto")
def goto(run, x: float = 0.0, y: float = 0.0):
    return RuleController(lambda i, e, o: Decision([SkillCall("navigate_to", {"x": x, "y": y})]))


@registry.register("extension", "counter")
class Counter:
    def __init__(self, run, start: int = 0):
        self.n, self.run = start, run

    def install(self, world):
        self.installed = True


@registry.register("placement", "line")
def line(n, half_size, gap: float = 0.5):
    return np.c_[np.arange(n) * gap - n * gap / 2, np.zeros(n)]


@registry.register("event", "every_agent_once")
class Once:
    def __init__(self, run, at: float = 1.0):
        self.at, self.done = at, False

    def __call__(self, now):
        if now >= self.at and not self.done:
            self.done = True
            return [(np.arange(4), {"event": "once"})]
        return []


@registry.register("latency", "half")
class Half:
    def __init__(self, seconds: float = 0.5):
        self.s = seconds

    def bound(self, r):
        return self.s

    def __call__(self, r, k, b):
        return self.s

    def describe(self):
        return {"kind": "half", "seconds": self.s}
