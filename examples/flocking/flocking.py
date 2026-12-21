"""Flocking from local rules only.

N agents, each sees only its k nearest neighbors within its sensing radius, and runs the FLOCK
skill (align, cohere, separate). Collective order (polarization) emerges without any global
coordinator. With --hetero the swarm mixes three agent types with different sizes, speeds and
neighbor counts.

    python examples/flocking/flocking.py --n 10000 --seconds 120
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from murmind import AgentSpec, Recorder, Skill, World, WorldConfig


def make_agents(n: int, half: float, hetero: bool, rng) -> tuple[AgentSpec, np.ndarray]:
    pos = rng.uniform(-0.9 * half, 0.9 * half, (n, 2))
    # FLOCK params: w_align, w_cohere, w_separate, sep_dist, speed, noise, w_wall
    base = np.array([1.0, 0.05, 0.05, 0.4, 0.5, 0.05, 2.0], np.float32)
    if not hetero:
        return AgentSpec(pos=pos, radius=0.15, mass=1.0, k_nearest=7, sense_radius=3.0), np.tile(base, (n, 1))
    t = rng.integers(0, 3, n)  # three types: small/fast, medium, large/slow
    radius = np.array([0.10, 0.15, 0.22])[t] * rng.uniform(0.95, 1.05, n)
    mass = np.array([0.5, 1.0, 3.0])[t] * rng.uniform(0.8, 1.2, n)
    k = np.array([5, 7, 10])[t]
    sense = np.array([2.0, 3.0, 4.0])[t]
    params = np.tile(base, (n, 1))
    params[:, 4] = np.array([0.7, 0.5, 0.3])[t] * rng.uniform(0.9, 1.1, n)  # speed
    params[:, 3] = 2.5 * radius  # separation distance scales with body size
    return AgentSpec(pos=pos, radius=radius, mass=mass, k_nearest=k, sense_radius=sense, type_id=t), params


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--seconds", type=float, default=120.0, help="simulated time")
    ap.add_argument("--density", type=float, default=0.25, help="agents per m^2")
    ap.add_argument("--hetero", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--report-every", type=float, default=5.0)
    ap.add_argument("--out", default=None, help="write the time series as JSON lines")
    ap.add_argument("--record", default=None, help="record the run to this .mrec file")
    ap.add_argument("--record-fps", type=float, default=25.0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    half = 0.5 * np.sqrt(args.n / args.density)
    agents, params = make_agents(args.n, half, args.hetero, rng)
    world = World(WorldConfig(half_size=half, seed=args.seed, device=args.device), agents)
    world.set_skill(slice(None), Skill.FLOCK, params)
    rec = Recorder(world, args.record, fps=args.record_fps, info={"example": "flocking", **vars(args)}) if args.record else None

    ticks = int(args.report_every * world.cfg.physics_hz)
    world.step(1)  # first sensing pass, so the initial (random) state can be measured
    rows = [{"n": args.n, "hetero": args.hetero, "sim_time": 0.0, **{k: round(v, 4) for k, v in world.observe().items()}}]
    print(json.dumps(rows[0]), flush=True)
    world.step(ticks - 1)  # also compiles kernels before timing
    world.sync()
    rows.append({"n": args.n, "hetero": args.hetero, "sim_time": round(world.time, 2), **{k: round(v, 4) for k, v in world.observe().items()}})
    t0 = time.perf_counter()
    while world.time < args.seconds:
        world.step(ticks)
        m = world.observe()
        wall = time.perf_counter() - t0
        row = {"n": args.n, "hetero": args.hetero, "sim_time": round(world.time, 2), **{k: round(v, 4) for k, v in m.items()},
               "realtime_factor": round((world.time - args.report_every) / wall, 3)}
        rows.append(row)
        print(json.dumps(row), flush=True)
    if rec:
        rec.close()
    if args.out:
        with open(args.out, "a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
