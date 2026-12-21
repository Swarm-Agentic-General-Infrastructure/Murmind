"""Informed minority leads a flock, with model controllers behind a mock inference gateway.

Most agents run the FLOCK skill on rules. A minority is controlled by a "model": woken by
events, it reads its local observation and answers with a JSON skill call, through a batching
gateway whose latency follows a GPU server cost model. Some of the model agents know where the
goal is; they lead toward it and tell their neighbors, who then lead too. Nobody sees the
whole swarm, and no one assigns roles.

The model here is a mock (a few lines of Python write the JSON answer), so the run tests the
loop and the scheduler at scale: events, batching, latency, validation, messages, and whether
physics keeps its speed while hundreds of agents wait for answers.

    python examples/informed_flock.py --n 2000 --models 200 --informed 0.3 --seconds 300
    python examples/informed_flock.py --n 2000 --models 0            # rules only, for speed
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from murmind import AgentSpec, Skill, World, WorldConfig
from murmind.cognition import Cognition, CognitionConfig
from murmind.comm import ChannelConfig, LocalChannel
from murmind.inference import Gateway, MockBackend, ModelController, ServerModel, default_prompt

FLOCK = [1.0, 0.05, 0.05, 0.4, 0.5, 0.05, 2.0]  # align, cohere, separate, sep_dist, speed, noise, w_wall
SYSTEM = ("You control one robot in a swarm. You see only your neighbors. Answer with JSON: "
          '{"skill_calls": [{"skill": ..., "args": {...}, "timeout": s}], "messages": [{"text": ...}], "memory": {...}}. '
          "Skills: stop, navigate_to(x, y, speed, tolerance), follow(target, distance, speed), flock(align, cohere, separate, speed).")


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
        # lead a few meters ahead; slow down when the group thins out behind
        behind = sum(1 for n in o["neighbors"] if np.dot(n["rel"], to) < 0)
        speed = 0.5 if behind >= 2 else 0.3
        wp = p + to / d * min(d, 4.0)
        return json.dumps({"skill_calls": [{"skill": "navigate_to", "args": {"x": round(wp[0], 2), "y": round(wp[1], 2), "speed": speed,
                                                                              "tolerance": 0.8}, "timeout": 12}],
                           "messages": msg, "memory": {"goal": goal, "told": True}})

    return respond


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--models", type=int, default=200, help="agents controlled by the (mock) model")
    ap.add_argument("--informed", type=float, default=0.3, help="fraction of model agents that know the goal")
    ap.add_argument("--seconds", type=float, default=300.0)
    ap.add_argument("--density", type=float, default=1.0, help="agents per m^2 in the starting group")
    ap.add_argument("--mode", choices=["async", "sync"], default="async")
    ap.add_argument("--replicas", type=int, default=1, help="model server replicas")
    ap.add_argument("--time-scale", type=float, default=1.0, help="simulated seconds per server second")
    ap.add_argument("--heartbeat", type=float, default=10.0)
    ap.add_argument("--heartbeat-max", type=float, default=None, help="enable the adaptive heartbeat up to this gap [s]")
    ap.add_argument("--p-invalid", type=float, default=0.02)
    ap.add_argument("--channel-drop", type=float, default=0.1)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--report-every", type=float, default=10.0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--log", default=None, help="decision log (JSON lines)")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    r0 = np.sqrt(args.n / (np.pi * args.density))
    half = max(4.0 * r0, 40.0)
    start, goal = np.array([-0.55, -0.55]) * half, np.array([0.55, 0.55]) * half
    goal_r = 0.15 * half
    a = rng.uniform(0, 2 * np.pi, args.n)
    rad = r0 * np.sqrt(rng.uniform(0, 1, args.n))
    pos = start + np.c_[rad * np.cos(a), rad * np.sin(a)]
    agents = AgentSpec(pos=pos, radius=0.15, mass=1.0, k_nearest=7, sense_radius=3.0, turn_rate=3.0,
                       type_id=np.zeros(args.n, int))
    model_ids = rng.choice(args.n, args.models, replace=False)
    agents.type_id[model_ids] = 1
    world = World(WorldConfig(half_size=half, seed=args.seed, device=args.device), agents)
    world.set_skill(slice(None), Skill.FLOCK, FLOCK)

    cog = None
    if args.models:
        gateway = Gateway(MockBackend(mock_model(goal_r, rng, args.p_invalid), ServerModel(replicas=args.replicas)),
                          time_scale=args.time_scale)
        ctrl = ModelController(gateway, lambda i, e, o: default_prompt(i, e, o, SYSTEM), max_tokens=96)
        channel = LocalChannel(args.n, ChannelConfig(range=3.0, delay=0.2, drop=args.channel_drop), seed=args.seed)
        cog = Cognition(world, [(model_ids, ctrl)], CognitionConfig(mode=args.mode, log_path=args.log, heartbeat=args.heartbeat,
                                                                     heartbeat_max=args.heartbeat_max),
                        gateway=gateway, channel=channel, max_speed=0.6, skill_defaults={"flock": FLOCK})
        informed = model_ids[: int(round(args.informed * args.models))]
        for i in informed:
            cog.memory[i]["goal"] = [float(goal[0]), float(goal[1])]

    ticks = int(args.report_every * world.cfg.physics_hz)
    world.step(1)
    world.sync()
    t0 = time.perf_counter()
    rows = []
    while world.time < args.seconds:
        world.step(ticks)
        world.sync()
        wall = time.perf_counter() - t0
        p = world.pos.numpy()[:, :2]
        at_goal = float(np.mean(np.linalg.norm(p - goal, axis=1) < goal_r))
        dist = float(np.linalg.norm(np.median(p, 0) - goal))
        m = world.observe()
        row = {"sim_time": round(world.time, 1), "realtime_factor": round(world.time / wall, 2), "at_goal": round(at_goal, 3),
               "median_dist_to_goal": round(dist, 1), "local_order": round(m.get("local_order", 0.0), 3)}
        if cog:
            know = sum(1 for i in model_ids if "goal" in cog.memory[i])
            row.update({"models_know_goal": know, "pending": len(cog.pending), **{k: v for k, v in cog.stats.items() if k != "by_event"},
                        "messages": cog.channel.stats["messages"]})
        rows.append(row)
        print(json.dumps(row), flush=True)
    summary = {"n": args.n, "models": args.models, "mode": args.mode, "replicas": args.replicas, "seconds": args.seconds,
               "wall_s": round(time.perf_counter() - t0, 1)}
    if cog:
        summary.update({"gateway": cog.gateway.stats.summary(), "cognition": cog.stats, "channel": cog.channel.stats})
        cog.close()
    print(json.dumps(summary), flush=True)
    if args.out:
        with open(args.out, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
            f.write(json.dumps({"summary": summary}) + "\n")


if __name__ == "__main__":
    main()
