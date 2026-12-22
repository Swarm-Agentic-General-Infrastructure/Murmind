"""Train a small policy, register it as a learned skill, and let model agents call it.

1. Training. A small multilayer perceptron maps the agent's local observation (its 3 nearest
   neighbors in its body frame, how many neighbors it sees) to a velocity in its body frame.
   Evolution strategies (antithetic Gaussian perturbations, rank-normalized fitness) tune the
   weights in a SwarmEnv whose observation is the policy's own features (the Warp code the skill's
   kernel runs); the reward of an agent is the number of neighbors it sees. All agents share the
   weights, and each agent runs the policy on its own observation.
2. Use. The trained policy is registered as the learned skill "gather", saved as a policy file and
   in a skill library. Agents with mock model controllers call `gather` like any skill, with the
   declared parameters speed and count; the skill reports DONE once the agent sees `count`
   neighbors, which wakes its controller.

    python examples/rl/learned_skill.py --device cpu
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from murmind import AgentSpec, Skill, World, WorldConfig, skillkit
from murmind.cognition import CALLS, Cognition, CognitionConfig
from murmind.inference import Gateway, MockBackend, ModelController, ServerModel, default_prompt
from murmind.learned import Policy, learned_skill
from murmind.rl import SwarmEnv
from murmind.sensors import Neighbors
from murmind.skillkit import Param

OBS = ["neighbors:3", "self:nbr_count"]
PARAMS = {"speed": Param(0.1, "max_speed", 0.6, "speed", doc="m/s"),
          "count": Param(1, 7, 4, "int", doc="neighbors to see before the skill is done")}
SPEED = 0.6


def make_world(n: int, half: float, device: str, seed: int) -> World:
    rng = np.random.default_rng(seed)
    w = World(WorldConfig(half_size=half, seed=seed, device=device),
              AgentSpec(pos=rng.uniform(-0.9 * half, 0.9 * half, (n, 2)), k_nearest=7, sense_radius=3.0))
    w.set_skill(slice(None), Skill.STOP)
    w.add_sensor(Neighbors())
    return w


def make_env(args, features) -> SwarmEnv:
    half = args.half

    def scatter(world: World, rng: np.random.Generator) -> None:
        p = world.pos.numpy()
        p[:, :2] = rng.uniform(-0.9 * half, 0.9 * half, (world.n, 2))
        world.pos.assign(p)

    def reward(world: World, ids: np.ndarray) -> np.ndarray:
        return world.nbr_count.numpy()[ids] / 7.0

    return SwarmEnv(lambda: make_world(args.n, half, args.device, args.seed), obs=[features], action="velocity",
                    reward=reward, horizon=args.horizon, decision_hz=5.0, max_speed=SPEED, reset_fn=scatter,
                    backend="numpy")


def episode(env: SwarmEnv, policy: Policy, seed: int) -> float:
    obs, total = env.reset(seed), 0.0
    while True:
        obs, r, done, info = env.step(policy.forward(obs) * SPEED)
        total += float(r.mean())
        if info["truncated"]:
            return total / env.horizon


def train(args) -> Policy:
    world = make_world(args.n, args.half, args.device, args.seed)
    policy = Policy.init(OBS, world, hidden=(16,), seed=args.seed)
    env = make_env(args, policy.features(PARAMS))
    rng = np.random.default_rng(args.seed)
    theta = policy.weights()
    theta0 = theta.copy()
    t0 = time.perf_counter()
    for it in range(args.iterations):
        eps = rng.standard_normal((args.pairs, theta.size)).astype(np.float32)
        seed = 1000 + it  # one start per iteration, shared by all candidates
        fit = np.array([[episode(env, policy.with_weights(theta + s * args.sigma * e), seed) for s in (1, -1)] for e in eps])
        ranks = np.argsort(np.argsort(fit.ravel())).reshape(fit.shape) / (fit.size - 1) - 0.5
        theta = theta + args.lr / (args.pairs * args.sigma) * ((ranks[:, 0] - ranks[:, 1]) @ eps)
        print(json.dumps({"iteration": it, "reward_mean": round(float(fit.mean()), 4),
                          "reward_best": round(float(fit.max()), 4), "wall_s": round(time.perf_counter() - t0, 1)}), flush=True)
    test = range(5000, 5003)  # starts not seen in training
    before = float(np.mean([episode(env, policy.with_weights(theta0), s) for s in test]))
    policy.set_weights(theta)
    after = float(np.mean([episode(env, policy, s) for s in test]))
    print(json.dumps({"reward_initial_policy": round(before, 4), "reward_trained_policy": round(after, 4)}), flush=True)
    return policy


def mock_model(prompt: str) -> str:
    """A stand-in for a foundation model: gather when few robots are around, then stop and wait."""
    q = json.loads(prompt)
    seen = len(q["observation"]["neighbors"])
    if seen < 4:
        return json.dumps({"skill_calls": [{"skill": "gather", "args": {"speed": 0.6, "count": 4}, "timeout": 20}]})
    return json.dumps({"skill_calls": [{"skill": "stop"}]})


def use(args) -> dict:
    world = make_world(args.n, args.half, args.device, args.seed + 1)
    gateway = Gateway(MockBackend(mock_model, ServerModel()))
    ctrl = ModelController(gateway, lambda i, e, o: default_prompt(i, e, o, "Gather in groups of at least four."))
    cog = Cognition(world, [(np.arange(world.n), ctrl)], CognitionConfig(heartbeat=10.0), gateway=gateway, max_speed=SPEED)
    calls0 = CALLS["gather"]
    world.step(1)
    rows = []
    while world.time < args.seconds:
        world.step(int(5 * world.cfg.physics_hz))
        world.sync()
        c = world.nbr_count.numpy()
        sk = world.skill.numpy()
        rows.append({"t": round(world.time, 1), "share_with_4_neighbors": round(float(np.mean(c >= 4)), 3),
                     "running_gather": int(np.sum(sk == skillkit.get("gather").id)),
                     "gather_calls": CALLS["gather"] - calls0, "decisions": cog.stats.get("decisions")})
        print(json.dumps(rows[-1]), flush=True)
    return rows[-1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--half", type=float, default=20.0)
    ap.add_argument("--horizon", type=int, default=40, help="decisions per training episode (5 per second)")
    ap.add_argument("--iterations", type=int, default=15)
    ap.add_argument("--pairs", type=int, default=6, help="antithetic pairs per iteration")
    ap.add_argument("--sigma", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=0.2)
    ap.add_argument("--seconds", type=float, default=40.0, help="simulated time of the model-controlled run")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="learned_skill_out", help="folder for the policy file and the skill library")
    args = ap.parse_args()

    policy = train(args)
    learned_skill("gather", policy, PARAMS, "Move toward the robots you see until you see at least `count` of them.",
                  scale="$speed", termination=[{"when": "self:nbr_count", "op": ">=", "value": "$count"}])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    policy.save(out / "gather.policy.json")
    skillkit.save_library(str(out / "skills.jsonl"), ["gather"])
    print(json.dumps({"policy": str(out / "gather.policy.json"), "library": str(out / "skills.jsonl")}), flush=True)
    print(json.dumps({"model_run": use(args)}), flush=True)


if __name__ == "__main__":
    main()
