"""Learn to aggregate: evolution strategies tune how each agent sets its FLOCK parameters.

Agents start scattered over a large arena and run FLOCK. Every agent uses the same small policy
(parameter sharing): from what it senses locally (how many neighbors it sees, its own speed) it
sets its own align, cohere, separate and speed every half second. The reward of an agent is the
number of neighbors it has, so the swarm is rewarded for coming together. The policy is trained
with evolution strategies (antithetic Gaussian perturbations, rank-normalized fitness); every
candidate is evaluated from the same random start (common random numbers), which the environment
restores from a checkpoint instead of building the world again.

    python examples/rl/aggregate.py --iterations 30
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from murmind import AgentSpec, Skill, World, WorldConfig
from murmind.rl import SwarmEnv
from murmind.sensors import Neighbors

LOW = np.array([0.0, 0.0, 0.0, 0.1], np.float32)  # align, cohere, separate, speed
HIGH = np.array([3.0, 2.0, 2.0, 1.0], np.float32)
DEFAULT = np.array([1.0, 0.05, 0.05, 0.5], np.float32)  # the FLOCK defaults


def make_env(n: int, half: float, horizon: int, device: str, seed: int) -> SwarmEnv:
    def build() -> World:
        rng = np.random.default_rng(seed)
        world = World(WorldConfig(half_size=half, seed=seed, device=device),
                      AgentSpec(pos=rng.uniform(-0.9 * half, 0.9 * half, (n, 2)), k_nearest=7, sense_radius=3.0))
        world.set_skill(slice(None), Skill.FLOCK)
        world.add_sensor(Neighbors())
        return world

    def scatter(world: World, rng: np.random.Generator) -> None:  # a new random start for every episode seed
        p = world.pos.numpy()
        p[:, :2] = rng.uniform(-0.9 * half, 0.9 * half, (n, 2))
        world.pos.assign(p)
        a = rng.uniform(0, 2 * np.pi, n)
        h = np.zeros((n, 3), np.float32)
        h[:, 0], h[:, 1] = np.cos(a), np.sin(a)
        world.heading.assign(h)

    def reward(world: World, ids: np.ndarray) -> np.ndarray:
        return world.sensors["neighbors"].read("count")[ids] / 7.0

    return SwarmEnv(build, obs=["sensor:neighbors.count", "self:speed"], action="skill_params:flock:align,cohere,separate,speed",
                    reward=reward, horizon=horizon, decision_hz=2.0, reset_fn=scatter, backend="numpy")


def act(theta: np.ndarray, obs: np.ndarray) -> np.ndarray:
    """Shared linear policy: features (1, neighbors / 7, speed) -> parameters within their bounds."""
    f = np.c_[np.ones(len(obs)), obs[:, 0] / 7.0, obs[:, 1]]
    return LOW + (HIGH - LOW) / (1.0 + np.exp(-(f @ theta.reshape(3, 4))))


def episode(env: SwarmEnv, theta: np.ndarray, seed: int) -> float:
    obs, total = env.reset(seed), 0.0
    while True:
        obs, r, done, info = env.step(act(theta, obs))
        total += float(r.mean())
        if info["truncated"]:
            return total / env.horizon


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--half", type=float, default=40.0)
    ap.add_argument("--horizon", type=int, default=60, help="decisions per episode (2 per second)")
    ap.add_argument("--iterations", type=int, default=30)
    ap.add_argument("--pairs", type=int, default=8, help="antithetic pairs per iteration")
    ap.add_argument("--sigma", type=float, default=0.3)
    ap.add_argument("--lr", type=float, default=0.3)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="learning curve as JSON lines")
    args = ap.parse_args()

    env = make_env(args.n, args.half, args.horizon, args.device, args.seed)
    rng = np.random.default_rng(args.seed)
    b = np.log((DEFAULT - LOW) / (HIGH - DEFAULT))  # start at the FLOCK defaults
    theta = np.zeros(12)
    theta[:4] = b
    theta0 = theta.copy()
    rows = []
    t0 = time.perf_counter()
    for it in range(args.iterations):
        eps = rng.standard_normal((args.pairs, theta.size))
        seed = 1000 + it  # one start per iteration, shared by all candidates
        fit = np.array([[episode(env, theta + s * args.sigma * e, seed) for s in (1, -1)] for e in eps])
        ranks = np.argsort(np.argsort(fit.ravel())).reshape(fit.shape) / (fit.size - 1) - 0.5
        theta = theta + args.lr / (args.pairs * args.sigma) * ((ranks[:, 0] - ranks[:, 1]) @ eps)
        row = {"iteration": it, "reward_mean": round(float(fit.mean()), 4), "reward_best": round(float(fit.max()), 4),
               "wall_s": round(time.perf_counter() - t0, 1)}
        rows.append(row)
        print(json.dumps(row), flush=True)
    test = range(5000, 5005)  # starts not seen in training
    before = [episode(env, theta0, s) for s in test]
    after = [episode(env, theta, s) for s in test]
    summary = {"reward_default_flock": round(float(np.mean(before)), 4), "reward_learned": round(float(np.mean(after)), 4),
               "params_alone": dict(zip(["align", "cohere", "separate", "speed"], np.round(act(theta, np.array([[0.0, 0.5]]))[0], 3).tolist())),
               "params_in_group": dict(zip(["align", "cohere", "separate", "speed"], np.round(act(theta, np.array([[7.0, 0.5]]))[0], 3).tolist())),
               "episodes": len(rows) * 2 * args.pairs + 10, "wall_s": round(time.perf_counter() - t0, 1)}
    print(json.dumps(summary), flush=True)
    if args.out:
        with open(args.out, "w") as f:
            for r in rows + [{"summary": summary}]:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
