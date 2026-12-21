"""Standard collective-behavior tasks.

Each task fixes a scene family, the initial conditions and what is measured; the scene
parameters (for example obstacle coverage) are task parameters, so the environment can be
swept like any other variable. Measurements use the global state and are never shown to agents.
"""

from __future__ import annotations

import json
import time

import numpy as np

from murmind.bench.core import Episode, Task, register
from murmind.groups import group_labels, group_stats


def _tail_mean(series: list[dict], key: str, frac: float = 0.25) -> float | None:
    v = [r[key] for r in series[int(len(series) * (1 - frac)):] if r.get(key) is not None]
    return float(np.mean(v)) if v else None


def _first_time(series: list[dict], key: str, at_least: float) -> float | None:
    for r in series:
        if r.get(key) is not None and r[key] >= at_least:
            return r["t"]
    return None


def _scene(p: dict, half: float, seed: int, keep_clear=None):
    from murmind import scenes

    if p.get("coverage", 0) > 0:
        return scenes.pillars(half, p["coverage"], size=p["obstacle_size"], seed=seed, keep_clear=keep_clear)
    return scenes.open_arena(half)


def _groups(world, link: float, angle_deg: float, min_size: int) -> dict:
    cap = world.cfg.neighbor_capacity
    pos = world.pos.numpy()[:, :2]
    head = world.heading.numpy()[:, :2]
    lab = group_labels(pos, head, world.nbr.numpy().reshape(-1, cap), world.nbr_count.numpy(), link, np.deg2rad(angle_deg))
    return group_stats(lab, min_size, world.alive.numpy())


class Flocking(Task):
    name = "flocking"
    description = ("Agents start at random positions and headings and run FLOCK with k nearest neighbors. "
                   "Measures order (polarization, local order) and groups. Scene: square pillars covering `coverage`.")
    defaults = dict(n=2000, density=0.25, coverage=0.0, obstacle_size=3.0, k_nearest=7, sense_radius=3.0, speed=0.5,
                    noise=0.05, align=1.0, cohere=0.05, separate=0.05, w_obstacle=3.0, seconds=120.0,
                    group_link=1.6, group_angle=45.0, group_min=5)

    def build(self, p, seed, device):
        from murmind import AgentSpec, Skill, World, WorldConfig

        rng = np.random.default_rng(seed)
        half = 0.5 * np.sqrt(p["n"] / (p["density"] * (1 - p["coverage"])))  # density over free space
        scene = _scene(p, half, seed)
        pos = scene.sample_free(p["n"], rng, clearance=0.4)
        world = World(WorldConfig(half_size=half, seed=seed, device=device),
                      AgentSpec(pos=pos, radius=0.15, k_nearest=p["k_nearest"], sense_radius=p["sense_radius"]), scene.env)
        world.set_skill(slice(None), Skill.FLOCK, [p["align"], p["cohere"], p["separate"], 0.4, p["speed"], p["noise"], 2.0,
                                                  p["w_obstacle"]])

        def sample():
            return {**world.observe(), **_groups(world, p["group_link"], p["group_angle"], p["group_min"])}

        def summarize(s):
            keys = ["polarization", "local_order", "groups", "largest_group", "in_groups", "mean_speed"]
            return {**{k: _tail_mean(s, k) for k in keys}, "time_to_order": _first_time(s, "local_order", 0.9)}

        return Episode(world, p["seconds"], sample, summarize, info={"scene": scene.params})


class Aggregation(Task):
    name = "aggregation"
    description = ("Agents start spread out and move toward the center of their k nearest neighbors, without alignment. "
                   "Measures how they cluster (spatial groups, largest cluster). Scene: square pillars covering `coverage`.")
    defaults = dict(n=2000, density=0.05, coverage=0.0, obstacle_size=3.0, k_nearest=7, sense_radius=6.0, speed=0.3,
                    noise=0.1, cohere=1.0, separate=0.3, w_obstacle=3.0, seconds=300.0, group_link=1.0, group_min=5)

    def build(self, p, seed, device):
        from murmind import AgentSpec, Skill, World, WorldConfig

        rng = np.random.default_rng(seed)
        half = 0.5 * np.sqrt(p["n"] / (p["density"] * (1 - p["coverage"])))
        scene = _scene(p, half, seed)
        pos = scene.sample_free(p["n"], rng, clearance=0.4)
        world = World(WorldConfig(half_size=half, seed=seed, device=device),
                      AgentSpec(pos=pos, radius=0.15, k_nearest=p["k_nearest"], sense_radius=p["sense_radius"]), scene.env)
        world.set_skill(slice(None), Skill.FLOCK, [0.0, p["cohere"], p["separate"], 0.4, p["speed"], p["noise"], 2.0,
                                                  p["w_obstacle"]])

        def sample():
            cap = world.cfg.neighbor_capacity
            cnt = world.nbr_count.numpy()
            d = world.nbr_dist.numpy().reshape(-1, cap)
            nn = np.where(cnt > 0, d[:, 0], np.nan)  # neighbors are sorted by distance
            g = _groups(world, p["group_link"], 180.0, p["group_min"])
            return {**g, "isolated": float(np.mean(cnt == 0)), "nn_dist": float(np.nanmedian(nn)) if np.isfinite(nn).any() else None}

        def summarize(s):
            keys = ["groups", "largest_group", "in_groups", "mean_group_size", "nn_dist", "isolated"]
            return {**{k: _tail_mean(s, k) for k in keys}, "time_to_half_grouped": _first_time(s, "in_groups", 0.5)}

        return Episode(world, p["seconds"], sample, summarize, info={"scene": scene.params})


class Informed(Task):
    name = "informed"
    description = ("A mixed swarm: most agents flock by rule, a few are model-controlled and some of those know a goal. "
                   "Measures how fast the swarm reaches the goal and how the goal spreads by local messages. "
                   "Controller: `backend` mock (built-in baseline) or remote (an OpenAI-compatible server at `url`).")
    defaults = dict(n=2000, models=200, informed=0.3, density=1.0, seconds=300.0, heartbeat=10.0, channel_range=3.0,
                    channel_drop=0.1, backend="mock", url="http://127.0.0.1:8000/v1", model_name="Qwen/Qwen3-8B",
                    p_invalid=0.02, replicas=1)

    def build(self, p, seed, device):
        from murmind import AgentSpec, Skill, World, WorldConfig
        from murmind.bench.informed import FLOCK, SYSTEM, mock_model, real_system, render_with_goal
        from murmind.cognition import Cognition, CognitionConfig
        from murmind.comm import ChannelConfig, LocalChannel
        from murmind.inference import (DECISION_SCHEMA, Gateway, MockBackend, ModelController, RemoteGateway,
                                        ServerModel, default_prompt)

        rng = np.random.default_rng(seed)
        n = p["n"]
        r0 = np.sqrt(n / (np.pi * p["density"]))
        half = max(4.0 * r0, 40.0)
        start, goal = np.array([-0.55, -0.55]) * half, np.array([0.55, 0.55]) * half
        goal_r = 0.15 * half
        a = rng.uniform(0, 2 * np.pi, n)
        rad = r0 * np.sqrt(rng.uniform(0, 1, n))
        pos = start + np.c_[rad * np.cos(a), rad * np.sin(a)]
        model_ids = rng.choice(n, p["models"], replace=False)
        type_id = np.zeros(n, int)
        type_id[model_ids] = 1
        world = World(WorldConfig(half_size=half, seed=seed, device=device),
                      AgentSpec(pos=pos, radius=0.15, k_nearest=7, sense_radius=3.0, turn_rate=3.0, type_id=type_id))
        world.set_skill(slice(None), Skill.FLOCK, FLOCK)
        if p["backend"] == "mock":
            gateway = Gateway(MockBackend(mock_model(goal_r, rng, p["p_invalid"]), ServerModel(replicas=p["replicas"])))
            ctrl = ModelController(gateway, lambda i, e, o: default_prompt(i, e, o, SYSTEM), max_tokens=96)
        else:
            gateway = RemoteGateway(p["url"].split(","), p["model_name"], system=real_system(goal_r),
                                    json_schema=DECISION_SCHEMA,
                                    extra_body={"chat_template_kwargs": {"enable_thinking": False}})
            ctrl = ModelController(gateway, render_with_goal, max_tokens=320)
        channel = LocalChannel(n, ChannelConfig(range=p["channel_range"], delay=0.2, drop=p["channel_drop"]), seed=seed)
        cog = Cognition(world, [(model_ids, ctrl)], CognitionConfig(mode="async", heartbeat=p["heartbeat"]),
                        gateway=gateway, channel=channel, max_speed=0.6, skill_defaults={"flock": FLOCK})
        for i in model_ids[: int(round(p["informed"] * p["models"]))]:
            cog.memory[i]["goal"] = [float(goal[0]), float(goal[1])]
        rule_ids = np.setdiff1d(np.arange(n), model_ids)

        pace = p["backend"] != "mock"
        wall0 = [None]

        def step(dt):
            ticks = int(round(dt * world.cfg.physics_hz))
            if not pace:
                world.step(ticks)
                return
            if wall0[0] is None:  # simulated time follows wall time, so server latency maps onto it
                wall0[0] = time.perf_counter() - world.time
            chunk = max(1, int(0.05 * world.cfg.physics_hz))
            for k in range(0, ticks, chunk):
                world.step(min(chunk, ticks - k))
                world.sync()
                ahead = world.time - (time.perf_counter() - wall0[0])
                if ahead > 0:
                    time.sleep(ahead)

        def sample():
            xy = world.pos.numpy()[:, :2]
            d = np.linalg.norm(xy - goal, axis=1)
            know = sum(1 for i in model_ids if "goal" in cog.memory[i])
            return {"at_goal": float(np.mean(d < goal_r)), "median_dist": float(np.median(d)),
                    "local_order": world.observe().get("local_order"), "know_goal": know / max(1, p["models"]),
                    "decisions": cog.stats["decisions"], "invalid": cog.stats["invalid"],
                    "messages": cog.channel.stats["messages"]}

        def summarize(s):
            last = s[-1]
            return {"at_goal": last["at_goal"], "median_dist_start": s[0]["median_dist"], "median_dist": last["median_dist"],
                    "progress_m_per_s": (s[0]["median_dist"] - last["median_dist"]) / max(last["t"], 1e-9),
                    "time_to_half_at_goal": _first_time(s, "at_goal", 0.5), "know_goal": last["know_goal"],
                    "time_to_most_know": _first_time(s, "know_goal", 0.9),
                    "decisions_per_s": last["decisions"] / max(last["t"], 1e-9),
                    "invalid_rate": last["invalid"] / max(1, last["decisions"]),
                    "tokens": gateway.stats.prompt_tokens + gateway.stats.output_tokens}

        def close():
            cog.close()
            if hasattr(gateway, "close"):
                gateway.close()

        return Episode(world, p["seconds"], sample, summarize, step=step, failable=rule_ids, close=close,
                       info={"scene": {"generator": "open_arena", "half_size": half, "goal": goal.tolist(),
                                       "goal_radius": goal_r}})


for _t in (Flocking(), Aggregation(), Informed()):
    register(_t)
