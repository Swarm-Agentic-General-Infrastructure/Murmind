"""Baseline controllers for the informed-minority task: a mock model and the prompt for a real one.

These are examples of controllers, not part of the task: a user plugs in their own prompt,
model or controller. The mock model is a rule-based stand-in for an LLM that reads the same
JSON prompt and writes the same JSON answer, so the whole pipeline runs without a GPU server.
"""

from __future__ import annotations

import json

import numpy as np

FLOCK = [1.0, 0.05, 0.05, 0.4, 0.5, 0.05, 2.0]  # align, cohere, separate, sep_dist, speed, noise, w_wall
SYSTEM = ("You control one robot in a swarm. You see only your neighbors. Answer with JSON: "
          '{"skill_calls": [{"skill": ..., "args": {...}, "timeout": s}], "messages": [{"text": ...}], "memory": {...}}. '
          "Skills: stop, navigate_to(x, y, speed, tolerance), follow(target, distance, speed), flock(align, cohere, separate, speed).")


def real_system(goal_r: float) -> str:
    return f"""You control one ground robot in a swarm of thousands. You know only what is in your observation: your own state, up to 8 nearest neighbors (positions relative to you in meters), messages from nearby robots, and your memory. You are woken when something happens ("event"). Decide what your robot does next. Answer with one JSON object and nothing else.

Skills (put them in "skill_calls"; each may have "timeout" in seconds):
- flock: move together with your neighbors. Use {{"skill": "flock"}} with no args.
- navigate_to: drive to absolute coordinates. args: x, y, speed (max 0.6 m/s), tolerance (m).
- follow: follow a visible neighbor. args: target (e.g. "neighbor:0"), distance, speed.
- stop: stand still.
"messages": short texts sent to robots within 3 m, e.g. {{"text": "goal 12.5 -3.0"}}.
"memory": facts to keep; they come back in your observation next time.

Task: the swarm must reach a goal area. Nobody sees the whole swarm, and nobody is in charge. Follow exactly one case:
Case A, your memory has "goal" [X, Y]: you know the goal, and "goal_info" tells you its distance and how many neighbors are behind you. If goal_info.distance_m is more than {goal_r:.0f}, you must lead: navigate_to X, Y (tolerance {goal_r:.0f}, timeout 10) with speed 0.6 if goal_info.neighbors_behind is at least 1, else 0.45. Only if distance_m is {goal_r:.0f} or less, flock. If memory "told" is not true, or the event is "heartbeat", send the message "goal X Y" with X and Y copied exactly from your memory, and set memory "told" to true.
Case B, no "goal" in memory but an inbox message says "goal X Y": save memory {{"goal": [X, Y], "told": false}} with X and Y copied exactly from the message, then act as in case A.
Case C, no "goal" in memory and no goal message: flock. Send no messages and write no goal. Never make up a goal or use your own position as one.
If the observation has an "error", your last answer was rejected: fix it.
Write the JSON on one line, without spaces or line breaks between items.

Example: {{"skill_calls": [{{"skill": "navigate_to", "args": {{"x": 40.0, "y": 40.0, "speed": 0.6, "tolerance": {goal_r:.0f}}}, "timeout": 10}}], "messages": [{{"text": "goal 40.0 40.0"}}], "memory": {{"goal": [40.0, 40.0], "told": true}}}}"""


def render_with_goal(agent_id, event, obs) -> str:
    """Prompt for a real model. The robot works out, from its own position and memory, how far
    the remembered goal is and how many neighbors are behind it, so the model need not do arithmetic."""
    o = obs.to_dict()
    g = obs.memory.get("goal")
    if isinstance(g, (list, tuple)) and len(g) == 2:
        to = np.array(g, float) - np.array(obs.position)
        d = float(np.linalg.norm(to))
        behind = sum(1 for n in obs.neighbors if float(np.dot(n.rel, to)) < 0)
        o["goal_info"] = {"distance_m": round(d, 1), "neighbors_behind": behind}
    return json.dumps({"event": event.to_dict(), "observation": o}, separators=(",", ":"))


def mock_model(goal_radius: float, rng: np.random.Generator, p_invalid: float):
    """A stand-in for an LLM: reads the prompt JSON, writes the answer JSON."""

    def respond(prompt: str) -> str:
        if rng.random() < p_invalid:  # exercise validation and retry
            return rng.choice(['{"skill_calls": [{"skill": "teleport"}]}', "I would go north.",
                               '{"skill_calls": [{"skill": "follow", "args": {"target": "neighbor:99"}}]}'])
        q = json.loads(prompt)
        o = q["observation"]
        mem = o["memory"]
        goal = mem.get("goal")
        if goal is None:  # did a neighbor tell us?
            for m in o["inbox"]:
                if m["text"].startswith("goal "):
                    x, y = map(float, m["text"].split()[1:3])
                    goal = [x, y]
        if goal is None:
            return json.dumps({"skill_calls": [{"skill": "flock"}]})
        p = np.array(o["self"]["position"])
        to = np.array(goal) - p
        d = float(np.linalg.norm(to))
        msg = [{"text": f"goal {goal[0]:.1f} {goal[1]:.1f}"}] if not mem.get("told") or q["event"]["kind"] == "heartbeat" else []
        if d < goal_radius:
            return json.dumps({"skill_calls": [{"skill": "flock"}], "messages": msg, "memory": {"goal": goal, "told": True}})
        # lead well ahead at full speed; ease off only when nobody is following
        behind = sum(1 for n in o["neighbors"] if np.dot(n["rel"], to) < 0)
        speed = 0.6 if behind >= 1 else 0.45
        wp = p + to / d * min(d, 8.0)
        return json.dumps({"skill_calls": [{"skill": "navigate_to", "args": {"x": round(wp[0], 2), "y": round(wp[1], 2), "speed": speed,
                                                                              "tolerance": 0.8}, "timeout": 12}],
                           "messages": msg, "memory": {"goal": goal, "told": True}})

    return respond
