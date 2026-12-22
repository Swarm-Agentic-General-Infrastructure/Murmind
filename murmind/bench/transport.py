"""Collective transport: agents carry heavy objects to a goal area, which needs several carriers per object.

Objects are discs so heavy (ground friction) that `carriers - 0.5` agents pulling at full speed
just hold them in place, so at least `carriers` agents must hold one together to move it. An
object whose center reaches the goal disc is delivered: it is removed and a new one appears at
a random place, so there are always `objects` to carry. Measured: deliveries over time, the
delivery rate and the mean time from an object's appearance to its delivery.

The baseline controller (`TransportRules`) uses only local information and the manipulation
skills: an agent that holds nothing grasps the nearest object its object sensor sees,
preferring objects that others already hold (and that are not crowded); otherwise it wanders.
A holder carries toward the goal (every agent knows where the goal is, like a nest beacon),
and lets go if it has not come closer to the goal for `patience` seconds (stagnation
recovery), after which it ignores objects for a while. It decides every `decide_every` seconds,
vectorized over the swarm, outside the GPU step.
"""

from __future__ import annotations

import numpy as np

from murmind.bench.core import Episode, Task, register


class TransportRules:
    """Rule-based transport controller over all agents (local information only, see the module docstring)."""

    def __init__(self, world, goal, sensor, speed: float = 0.5, patience: float = 8.0, cooldown: float = 4.0,
                 max_holders: int = 8, seed: int = 0, agents=None):
        self.world, self.goal, self.sensor = world, np.asarray(goal, np.float32), sensor
        self.speed, self.patience, self.cooldown, self.max_holders = speed, patience, cooldown, max_holders
        self.agents = np.arange(world.n) if agents is None else np.asarray(agents)
        n = world.n
        self.rng = np.random.default_rng(seed)
        self.best = np.full(n, np.inf)  # closest the agent got to the goal while holding its object
        self.since = np.zeros(n)  # time of that
        self.rest_until = np.zeros(n)  # ignores objects until then
        self.holding = np.full(n, -1)
        from murmind import skillkit

        self.ids = {k: skillkit.get(k).id for k in ("grasp", "carry_to", "flock")}
        self.wander = skillkit.get("flock").row({"align": 0.0, "cohere": 0.0, "separate": 1.0, "speed": speed,
                                                   "noise": 0.25})

    def __call__(self) -> None:
        w, a = self.world, self.agents
        now = w.time
        held = w.objects.held.numpy()[a]
        xy = w.pos.numpy()[a, :2]
        dist = np.linalg.norm(xy - self.goal, axis=1)
        # progress of holders toward the goal; let go when stuck
        new = held != self.holding[a]
        self.best[a[new]] = dist[new]
        self.since[a[new]] = now
        better = (held >= 0) & (dist < self.best[a] - 0.05)
        self.best[a[better]] = dist[better]
        self.since[a[better]] = now
        stuck = (held >= 0) & (now - self.since[a] > self.patience)
        if stuck.any():
            w.objects.release(a[stuck])
            held[stuck] = -1
            self.rest_until[a[stuck]] = now + self.cooldown * self.rng.uniform(0.5, 1.5, stuck.sum())
        self.holding[a] = held
        # targets for those who hold nothing: nearest seen object, objects already held count as nearer
        ids = self.sensor.read("id")[a]
        rng_ = self.sensor.read("range")[a]
        hold = self.sensor.read("holders")[a]
        ok = (ids >= 0) & (hold < self.max_holders)
        score = np.where(ok, rng_ - 2.0 * (hold > 0), np.inf)
        k = np.argmin(score, axis=1)
        target = np.where(np.isfinite(score[np.arange(len(a)), k]), ids[np.arange(len(a)), k], -1)
        free = (held < 0) & (now >= self.rest_until[a])
        skill = np.full(len(a), self.ids["flock"])
        params = np.tile(np.asarray(self.wander, np.float32), (len(a), 1))
        g = free & (target >= 0)
        skill[g] = self.ids["grasp"]
        params[g, :3] = np.c_[target[g], np.full(g.sum(), self.speed), np.full(g.sum(), 3.0)]
        params[g, 3:] = 0.0
        c = held >= 0
        skill[c] = self.ids["carry_to"]
        params[c, :4] = [self.goal[0], self.goal[1], self.speed, 0.1]
        params[c, 4:] = 0.0
        w.set_skills(a, skill, params)


class Transport(Task):
    name = "transport"
    description = ("Collective transport: heavy discs need at least `carriers` agents to move; agents carry them to a "
                   "goal disc in the center (rule-based baseline with grasp and carry_to). Measures deliveries over time "
                   "and the mean delivery time.")
    defaults = dict(n=400, objects=40, density=0.1, carriers=3, object_radius=0.4, object_mass=4.0, goal_radius=0.0,
                    speed=0.5, sense_range=4.0, patience=8.0, cooldown=4.0, max_holders=8, decide_every=0.2,
                    seconds=300.0)

    def build(self, p, seed, device):
        from murmind import AgentSpec, World, WorldConfig
        from murmind.sensors.objects import ObjectSensor

        rng = np.random.default_rng(seed)
        half = 0.5 * np.sqrt(p["n"] / p["density"])
        goal = np.zeros(2)
        goal_r = p["goal_radius"] or 0.15 * half
        cfg = WorldConfig(half_size=half, seed=seed, device=device)
        pos = rng.uniform(-half + 0.5, half - 0.5, (p["n"], 2))
        world = World(cfg, AgentSpec(pos=pos, radius=0.15, mass=1.0, k_nearest=7, sense_radius=3.0))
        # the stall force of one agent at `speed`; friction so that carriers - 0.5 agents just hold the object
        f_agent = 1.0 * cfg.k_drive * p["speed"]
        mu = (p["carriers"] - 0.5) * f_agent / (p["object_mass"] * 9.81)
        r_obj = p["object_radius"]

        def place(k):
            out = np.zeros((0, 2))
            while len(out) < k:
                c = rng.uniform(-half + 1.0, half - 1.0, (4 * k, 2))
                out = np.r_[out, c[np.linalg.norm(c - goal, axis=1) > goal_r + 2.0 * r_obj]]
            return out[:k]

        def spawn(k):
            return world.add_objects(place(k), radius=r_obj, mass=p["object_mass"], friction=mu, damping=1.0)

        spawn(p["objects"])
        sensor = world.add_sensor(ObjectSensor(k=4, max_range=p["sense_range"]))
        rules = TransportRules(world, goal, sensor, p["speed"], p["patience"], p["cooldown"], p["max_holders"], seed)
        delivered: list[float] = []  # delivery times (s from appearance)
        tps = world.ticks_per_skill
        every = max(1, int(round(p["decide_every"] * cfg.physics_hz / tps))) * tps  # whole skill periods

        def deliver():
            done = world.objects.inside(goal, goal_r)
            if len(done):
                delivered.extend((world.time - world.objects.born.numpy()[done]).tolist())
                world.remove_objects(done)
                spawn(len(done))

        def step(dt):
            end = world.tick + int(round(dt * cfg.physics_hz))
            while world.tick < end:
                if world.tick % every == 0:
                    deliver()
                    rules()
                world.step(min(every - world.tick % every, end - world.tick))

        def sample():
            s = world.objects.state()
            h = s["held_count"][s["alive"]]
            return {"delivered": len(delivered), "holding": float(np.mean(world.objects.held.numpy() >= 0)),
                    "objects_moving": float(np.mean(np.linalg.norm(s["vel"][s["alive"]], axis=1) > 0.02)),
                    "mean_holders": float(h[h > 0].mean()) if (h > 0).any() else 0.0}

        def summarize(series):
            last = series[-1]
            t = max(last["t"], 1e-9)
            half_t = [r for r in series if r["t"] >= t / 2]
            rate2 = (last["delivered"] - half_t[0]["delivered"]) / max(t - half_t[0]["t"], 1e-9) if half_t else None
            return {"delivered": last["delivered"], "delivery_rate_per_min": 60.0 * last["delivered"] / t,
                    "late_rate_per_min": 60.0 * rate2 if rate2 is not None else None,
                    "mean_delivery_time": float(np.mean(delivered)) if delivered else None,
                    "first_delivery": series[next((k for k, r in enumerate(series) if r["delivered"] > 0), -1)]["t"]
                    if delivered else None,
                    "holding": float(np.mean([r["holding"] for r in series])),
                    "mean_holders": float(np.mean([r["mean_holders"] for r in series]))}

        return Episode(world, p["seconds"], sample, summarize, step=step,
                       info={"scene": {"generator": "transport", "half_size": half, "goal": goal.tolist(),
                                       "goal_radius": goal_r, "friction": mu, "agent_force": f_agent},
                             "delivery_times": delivered})


register(Transport())
