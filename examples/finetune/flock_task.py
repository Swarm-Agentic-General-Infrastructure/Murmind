"""The informed-flock task for fine-tuning: the model input, metrics, an SFT filter and a reward.

Loaded as a scenario plugin (flock.yaml) and imported by the example scripts. The filter and the
reward use the true goal; they only select and score examples and never enter a model input.
"""

from __future__ import annotations

import numpy as np

from murmind import dataset, registry
from murmind.bench.informed import render_with_goal

registry.register("formatter", "goal_info", lambda: render_with_goal, replace=True,  # imported as plugin and module
                  description="informed flock: local observation plus distance to the remembered goal")


def goal_of(run) -> tuple[np.ndarray, float]:
    return np.array([run.vars["goal"], run.vars["goal"]], float), float(run.vars["goal_r"])


def _far(xy, goal, tol=1.0) -> bool:
    try:
        return float(np.linalg.norm(np.asarray(xy, float)[:2] - goal)) > tol
    except (TypeError, ValueError):
        return True


def fabricated(r: dict, goal: np.ndarray) -> bool:
    """The answer stores or sends a goal that is not the true one (a made-up goal)."""
    d = r.get("decision") or {}
    mem = d.get("memory") or {}
    if "goal" in mem and _far(mem["goal"], goal):
        return True
    for m in d.get("messages") or []:
        w = str(m.get("text", "")).split()
        if len(w) >= 3 and w[0] == "goal":
            try:
                if _far([float(w[1]), float(w[2])], goal):
                    return True
            except ValueError:
                return True
    return False


def keep(r: dict, goal: np.ndarray, goal_r: float) -> bool:
    """SFT filter: a valid answer, no failed skill call, no made-up goal, and an agent that knew a far goal moved toward it."""
    if not dataset.valid(r) or fabricated(r, goal) or any(o["status"] == "failed" for o in r["outcomes"]):
        return False
    obs = r.get("obs") or {}
    if "goal" in obs.get("memory", {}):
        to = goal - np.asarray(obs["self"]["position"], float)
        if np.linalg.norm(to) > goal_r:
            moved = np.array([sum(o["delta"].get("x", 0.0) for o in r["outcomes"]),
                              sum(o["delta"].get("y", 0.0) for o in r["outcomes"])])
            return float(moved @ to) > 0.0
    return True


def metrics(run) -> dict:
    """Swarm progress and what the model agents believe."""
    goal, goal_r = goal_of(run)
    p = run.world.pos.numpy()[:, :2]
    d = np.linalg.norm(p - goal, axis=1)
    cog = run.cognition
    mem = [cog.memory[i].get("goal") for i in cog.ids]
    return {"at_goal": round(float(np.mean(d < goal_r)), 4), "median_dist": round(float(np.median(d)), 2),
            "know_goal": sum(1 for g in mem if g is not None and not _far(g, goal)),
            "wrong_goal": sum(1 for g in mem if g is not None and _far(g, goal))}


def reward(res) -> float:
    """GRPO reward for one completion: -1 if invalid or a made-up goal, else the agent's progress toward the goal
    over the horizon (in units of the distance it could cover at full speed)."""
    r = res.record
    goal, _ = goal_of(res.run)
    if r is None or r.get("error") is not None or fabricated(r, goal):
        return -1.0
    a = res.situation.agent
    p1 = res.run.world.pos.numpy()[a, :2]
    progress = np.linalg.norm(goal - res.start[a]) - np.linalg.norm(goal - p1)
    span = max(1e-6, res.run.world.time - res.situation.time) * 0.6
    return float(np.clip(progress / span, -1.0, 1.0))
