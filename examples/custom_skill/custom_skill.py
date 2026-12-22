"""A skill of your own: agents circle a point and keep clear of their neighbors.

The skill is a Warp function with declared parameters and inputs. Registering it gives it an id,
a GPU kernel, a validator and a tool description for models; the simulator core is not touched.
Half of the swarm runs the new skill, the other half the built-in flock.

    python examples/custom_skill/custom_skill.py --n 2000 --seconds 60
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import warp as wp

import murmind
from murmind import AgentSpec, Skill, World, WorldConfig, skillkit
from murmind.skillkit import RUNNING, Param, Params, SkillContext, safe_normalize


@murmind.skill(
    name="orbit",
    params={"x": (-100.0, 100.0, 0.0), "y": (-100.0, 100.0, 0.0), "radius": (0.5, 50.0, 5.0),
            "speed": Param(0.0, "max_speed", 0.5, kind="speed"), "separate": (0.0, 5.0, 0.3)},
    inputs=["neighbors"],
    description="Circle counterclockwise around (x, y) at the given radius, keeping clear of neighbors.",
)
def orbit(i: int, ctx: SkillContext, p: Params):
    pos = ctx.pos[i]
    rel = wp.vec3(pos[0] - p.x, pos[1] - p.y, 0.0)
    r = wp.max(wp.length(rel), 1.0e-3)
    out = rel / r  # unit vector away from the center
    v = wp.vec3(-out[1], out[0], 0.0) + (p.radius - r) * out  # along the circle, and back onto it
    base = i * ctx.capacity
    for m in range(ctx.nbr_count[i]):  # local neighbors only
        d = ctx.nbr_dist[base + m]
        if d < 0.5 and d > 1.0e-6:
            v = v + p.separate * (pos - ctx.pos[ctx.nbr[base + m]]) / (d * d)
    return p.speed * safe_normalize(v, ctx.heading[i]), RUNNING


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    half = float(np.sqrt(args.n / 0.25) / 2)
    world = World(WorldConfig(half_size=half, seed=args.seed, device=args.device),
                  AgentSpec(pos=rng.uniform(-0.9 * half, 0.9 * half, (args.n, 2)), k_nearest=7, sense_radius=3.0))
    orbiters = np.arange(args.n // 2)
    world.set_skill(slice(None), Skill.FLOCK, [1.0, 0.05, 0.05, 0.4, 0.5, 0.05, 2.0])
    world.set_skill(orbiters, orbit, {"radius": 0.3 * half})  # by name; the others take their defaults

    # What a model sees: the tool description, and the validator that checks its calls.
    print(json.dumps(skillkit.skill_schemas(["orbit"], half_size=half, max_speed=0.6)[0]))

    for t in range(int(args.seconds / 10)):
        world.step(10 * world.cfg.physics_hz)
        p = world.pos.numpy()[orbiters, :2]
        err = np.abs(np.hypot(*p.T) - 0.3 * half)
        print(json.dumps({"sim_time": round(world.time, 1), "orbit_error_m": round(float(np.median(err)), 2),
                          **{k: round(v, 3) for k, v in world.observe().items()}}))


if __name__ == "__main__":
    main()
