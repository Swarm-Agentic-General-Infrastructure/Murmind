"""Evolution in different environments: the same starting swarm evolves different behaviors.

Agents forage: they flock, follow the local resource gradient and slow down on food, with
eight traits of their own (alignment, cohesion, separation, speed, noise, ... see
murmind.evolution.forage_genome). Eating gives energy, living and moving cost it, agents
with no energy die, and agents with enough energy have an offspring beside them that inherits
their traits with small mutations. The resource is either spread evenly or concentrated in a
few patches, or follows a continuous random field that changes in space and time (--env field,
with --length for the size of rich areas and --period for how fast they change), always with
the same total amount. Nothing else differs.

    python examples/evolution/evolution.py --env field --length 10 --period 0 --total 8000 --minutes 360 --genomes-out fixed.npz
    python examples/evolution/evolution.py --env field --length 10 --period 60 --total 8000 --minutes 360 --genomes-out moving.npz

Cross test: start from the traits evolved in the other environment, with mutation off:

    python examples/evolution/evolution.py --env field --length 10 --period 60 --total 8000 --genomes-in fixed.npz --mutation 0 --minutes 20
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from murmind import AgentSpec, Recorder, Skill, World, WorldConfig
from murmind.ecology import EcologyConfig, patchy_resources, random_resources, uniform_resources
from murmind.environment import Environment
from murmind.evolution import Lifecycle, forage_genome
from murmind.groups import group_labels, group_stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", choices=["uniform", "patches", "field"], default="patches")
    ap.add_argument("--n-max", type=int, default=6000, help="room for agents; the population lives below it")
    ap.add_argument("--n0", type=int, default=2000, help="agents at the start")
    ap.add_argument("--half", type=float, default=50.0, help="half the arena side [m]")
    ap.add_argument("--total", type=float, default=15000.0, help="total resource capacity (the same in every environment)")
    ap.add_argument("--patches", type=int, default=8)
    ap.add_argument("--radius", type=float, default=8.0, help="patch radius [m]")
    ap.add_argument("--length", type=float, default=10.0, help="field: size of rich and poor areas [m]")
    ap.add_argument("--period", type=float, default=0.0, help="field: time scale of change [s]; 0 keeps it fixed")
    ap.add_argument("--cover", type=float, default=0.25, help="field: share of the area that is rich")
    ap.add_argument("--contrast", type=float, default=4.0, help="field: sharpness of rich areas (0 is uniform)")
    ap.add_argument("--regrow", type=float, default=0.02, help="per second, fraction of what is missing")
    ap.add_argument("--minutes", type=float, default=60.0, help="simulated time")
    ap.add_argument("--mutation", type=float, default=0.05, help="mutation size as a fraction of each trait's range")
    ap.add_argument("--genomes-in", default=None, help="start from these traits (.npz from --genomes-out)")
    ap.add_argument("--genomes-out", default=None, help="save the traits of the living at the end")
    ap.add_argument("--genomes-every", type=float, default=0.0,
                    help="also save them every this many minutes, as <genomes-out stem>_t<minutes>.npz")
    ap.add_argument("--report-every", type=float, default=30.0)
    ap.add_argument("--out", default=None, help="time series as JSON lines")
    ap.add_argument("--births", default=None, help="birth log as JSON lines (lineages)")
    ap.add_argument("--record", default=None)
    ap.add_argument("--record-fps", type=float, default=2.0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)  # the same starting swarm in every environment
    genome = forage_genome(args.mutation)
    if args.genomes_in:
        pool = np.load(args.genomes_in)["params"]
        traits = pool[rng.integers(0, len(pool), args.n0)]
    else:
        traits = genome.random(args.n0, rng)
    pos0 = rng.uniform(-0.95 * args.half, 0.95 * args.half, (args.n_max, 2))

    if args.env == "uniform":
        res = uniform_resources(args.half, args.total, regrow=args.regrow)
    elif args.env == "field":
        res = random_resources(args.half, args.total, args.length, args.period or None, args.cover, args.contrast, regrow=args.regrow,
                               seed=args.seed)
    else:
        res = patchy_resources(args.half, args.total, args.patches, args.radius, regrow=args.regrow, seed=args.seed)
    eco = EcologyConfig()
    world = World(WorldConfig(half_size=args.half, seed=args.seed, device=args.device, ecology=eco),
                  AgentSpec(pos=pos0, radius=0.15, k_nearest=7, sense_radius=3.0), Environment(resources=res))
    params = np.zeros((args.n_max, 8), np.float32)
    params[: args.n0, : traits.shape[1]] = traits
    world.assign_skills(np.full(args.n_max, int(Skill.FORAGE)), params)
    world.kill(np.arange(args.n0, args.n_max))  # free slots for offspring
    life = Lifecycle(world, genome, log_path=args.births, seed=args.seed)
    rec = None
    if args.record:
        rec = Recorder(world, args.record, fps=args.record_fps, fields=("pos", "vel", "yaw", "alive", "energy", "params"),
                       info={"example": "evolution", **vars(args), "traits": genome.names})

    def save_genomes(path: str) -> None:
        alive = world.alive.numpy().astype(bool)
        np.savez(path, params=world.params.numpy().reshape(world.n, -1)[alive, : len(genome.names)],
                 names=np.array(genome.names), generation=life.generation[alive], time=world.time)

    cap = world.cfg.neighbor_capacity
    ticks = int(args.report_every * world.cfg.physics_hz)
    rows = []
    world.step(1)
    t0 = time.perf_counter()
    while world.time < args.minutes * 60:
        world.step(ticks)
        world.sync()
        st = life.stats()
        m = world.observe()
        alive = world.alive.numpy().astype(bool)
        lab = group_labels(world.pos.numpy()[:, :2], world.heading.numpy()[:, :2], world.nbr.numpy().reshape(-1, cap),
                           world.nbr_count.numpy())
        on_food = food_index = 0.0
        if alive.any():  # share of the living on a cell with food; capacity where they stand vs on average
            xy = world.pos.numpy()[alive, :2]
            c = np.clip(((xy - np.array(res.origin)) / res.cell).astype(int), 0, res.capacity.shape[0] - 1)
            here = res.capacity[c[:, 1], c[:, 0]]
            on_food = float((here > 0).mean())
            food_index = float(here.mean() / res.capacity.mean())
        row = {"env": args.env, "t": round(world.time, 1), **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in st.items()},
               "local_order": round(m.get("local_order", 0.0), 4), "polarization": round(m["polarization"], 4),
               "mean_speed": round(m["mean_speed"], 4), "on_food": round(on_food, 4), "food_index": round(food_index, 3),
               "resource_left": round(float(world.res.numpy().sum() / res.total), 4),
               **{k: round(v, 4) for k, v in group_stats(lab, 5, alive).items()},
               "realtime_factor": round(world.time / (time.perf_counter() - t0), 2)}
        rows.append(row)
        print(json.dumps(row), flush=True)
        every = args.genomes_every * 60
        if args.genomes_out and every and int(world.time // every) > int((world.time - args.report_every) // every):
            save_genomes(f"{args.genomes_out.removesuffix('.npz')}_t{round(world.time / 60)}.npz")
        if st["alive"] == 0:
            print(json.dumps({"extinct_at": world.time}), flush=True)
            break
    if args.genomes_out:
        save_genomes(args.genomes_out)
    life.close()
    if rec:
        rec.close()
    if args.out:
        with open(args.out, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
