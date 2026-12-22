"""Pluggable sensors on a mixed swarm.

Legged robots (type 0) carry touch, odometry and a realistic neighbor sensor (limited field of
view, occlusion, noise). Wheeled robots (type 1) carry a 2D lidar and a semantic camera. All
carry a range-and-bearing radio: every skill period a small Warp kernel, written like a skill,
reads the lidar and touch outputs and broadcasts them to the neighbors. Everyone runs FLOCK
among pillars. At the end the script prints what one robot of each kind senses.

    python examples/sensors/sensors.py --n 400 --seconds 30
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import warp as wp

from murmind import AgentSpec, Skill, World, WorldConfig
from murmind.scenes import pillars
from murmind.sensors import Contact, GaussianNoise, Lidar, Neighbors, Proprioception, RangeBearing, SemanticCamera

TYPES = {0: "legged", 1: "wheeled"}


@wp.kernel
def broadcast(ranges: wp.array2d(dtype=float), lidar_ok: wp.array(dtype=int), bumped: wp.array(dtype=int),
              type_id: wp.array(dtype=int), vel: wp.array(dtype=wp.vec3), tx: wp.array2d(dtype=float),
              tx_on: wp.array(dtype=int)):
    """Each agent tells its neighbors: its type, the free distance ahead (lidar, -1 if none), its speed, a bump."""
    i = wp.tid()
    front = float(-1.0)
    if lidar_ok[i] != 0:
        front = wp.min(wp.min(ranges[i, 0], ranges[i, 1]), ranges[i, ranges.shape[1] - 1])
    tx[i, 0] = float(type_id[i])
    tx[i, 1] = front
    tx[i, 2] = wp.length(vel[i])
    tx[i, 3] = float(bumped[i])
    tx_on[i] = 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--half", type=float, default=15.0, help="half the arena side [m]")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="save a snapshot of positions and sensor outputs (.npz)")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    scene = pillars(args.half, 0.08, size=2.0, seed=args.seed)
    type_id = (rng.random(args.n) < 0.25).astype(int)
    agents = AgentSpec(pos=scene.sample_free(args.n, rng), radius=np.where(type_id == 1, 0.25, 0.15),
                       mass=np.where(type_id == 1, 3.0, 1.0), sense_radius=3.0, k_nearest=7, type_id=type_id)
    world = World(WorldConfig(half_size=args.half, device=args.device, seed=args.seed), agents, scene.env)
    # FLOCK: w_align, w_cohere, w_separate, sep_dist, speed, noise, w_wall, w_obstacle
    world.set_skill(slice(None), Skill.FLOCK, [1.0, 0.05, 0.3, 0.7, 0.5, 0.1, 2.0, 3.0])

    contact = world.add_sensor(Contact(n_sectors=8))
    odo = world.add_sensor(Proprioception(vel_noise=0.03, gyro_noise=0.02, gyro_drift=0.005), types=[0])
    nbrs = world.add_sensor(Neighbors(fov=np.radians(240), occlude_boxes=True, occlude_agents=True,
                                      range_noise=0.05, bearing_noise=0.03), types=[0])
    lidar = world.add_sensor(Lidar(n_beams=32, max_range=6.0, noise=GaussianNoise(0.01, 0.01), beam_dropout=0.02,
                                   rate_hz=10), types=[1])
    camera = world.add_sensor(SemanticCamera(k=6, fov=np.radians(120), max_range=8.0, rate_hz=2), types=[1])
    radio = world.add_sensor(RangeBearing(dim=4, k=4, max_range=3.0, loss=0.1))
    tid = wp.array(type_id.astype(np.int32), dtype=int, device=args.device)

    pos0 = world.pos.numpy()[:, :2].copy()
    h0 = world.heading.numpy()[:, :2].copy()
    legged = type_id == 0
    i = int(np.flatnonzero(type_id == 1)[0])
    j = int(np.flatnonzero(legged)[0])
    errors, snap = [], {}
    t0 = time.time()
    for period in range(int(args.seconds * world.cfg.skill_hz)):
        seen = (world.pos.numpy()[:, :2], world.heading.numpy()[:, :2]) if args.out and period % camera.every == 0 else None
        world.step(world.ticks_per_skill)  # the sensors run inside step(), in the CUDA graph
        if seen:  # every sensor updated at the start of this period: keep what they saw, and from where
            snap = {"pos": seen[0], "heading": seen[1], "time": world.time - world.ticks_per_skill * world.dt,
                    **{f"{s.name}.{k}": s.read(k).copy() for s in (lidar, camera, radio, nbrs) for k in s.outputs}}
        wp.launch(broadcast, dim=world.n, inputs=[lidar.outputs["ranges"], lidar.valid, contact.outputs["bumped"], tid,
                                                  world.vel, radio.inputs["tx"], radio.inputs["tx_on"]],
                  device=args.device)
        if (period + 1) % world.cfg.skill_hz == 0:  # odometry error of the legged robots, once a second
            d = world.pos.numpy()[:, :2] - pos0
            true = np.c_[h0[:, 0] * d[:, 0] + h0[:, 1] * d[:, 1], -h0[:, 1] * d[:, 0] + h0[:, 0] * d[:, 1]]
            err = np.hypot(*(odo.read("odom")[legged, :2] - true[legged]).T)
            errors.append((world.time, float(err.mean()), float(np.hypot(*d[legged].T).mean())))
    world.sync()
    wall = time.time() - t0

    print(f"{args.n} agents, {args.seconds:.0f} s simulated in {wall:.1f} s")
    print(f"\nwheeled robot {i}")
    print("  lidar ranges [m]:", np.round(lidar.read("ranges")[i].astype(float), 1).tolist())
    print("  camera:", json.dumps(camera.describe(i, TYPES)))
    print("  radio:", json.dumps([{**m, "range": round(m["range"], 2), "bearing": round(m["bearing"], 2),
                                   "msg": [round(x, 2) for x in m["msg"]]} for m in radio.received(i)]))
    print("  touch [N]:", np.round(contact.read("sector_force")[i].astype(float), 1).tolist(), "bumped", int(contact.read("bumped")[i]))
    c = int(nbrs.read("count")[j])
    print(f"\nlegged robot {j}")
    print("  neighbors (id, range m, bearing deg):",
          [(int(a), round(float(r), 2), round(float(np.degrees(b)))) for a, r, b in
           zip(nbrs.read("ids")[j, :c], nbrs.read("range")[j, :c], nbrs.read("bearing")[j, :c])])
    print("  odometry (x, y, yaw):", np.round(odo.read("odom")[j].astype(float), 2).tolist())
    print(f"\nlegged robots see {nbrs.read('count')[legged].mean():.2f} neighbors on average "
          f"(the world's list without fov and occlusion: {world.nbr_count.numpy()[legged].mean():.2f})")
    print(f"odometry error after {errors[-1][0]:.0f} s: {errors[-1][1]:.2f} m over {errors[-1][2]:.1f} m traveled")
    print(f"agents touching something now: {int(contact.read('bumped').sum())}")

    if args.out:
        np.savez_compressed(args.out, **snap, radius=world.radius.numpy(), type_id=type_id, boxes=scene.env.boxes,
                            agent=i, beams=lidar.angles(), odom_error=np.array(errors))


if __name__ == "__main__":
    main()
