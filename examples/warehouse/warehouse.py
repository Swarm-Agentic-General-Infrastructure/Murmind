"""Warehouse traffic: lanes from local rules, rerouting after the environment changes.

AMRs shuttle goods between pick points inside the rack aisles and docks on the left and right
walls. Each robot follows its own map (a navigation field) and avoids the robots around it,
keeping to the right when someone comes toward it. Nobody plans the traffic.

At --block-at seconds the main cross aisle is blocked. Robots do not get told: a robot learns
about the blockage only by seeing it, or from a neighbor that already knows, and only then
switches to its updated map. The news spreads through the swarm hop by hop.

    python examples/warehouse/warehouse.py --n 1500 --seconds 120 --record warehouse.mrec
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from murmind import AgentSpec, Recorder, Skill, World, WorldConfig
from murmind.environment import Environment, nav_fields, occupancy

HALF = 40.0
RACK_W, PITCH = 1.2, 4.0
RACK_X = -30.0 + PITCH * np.arange(16)  # rack centers
BANKS = [(5.0, 30.0), (-30.0, -5.0)]  # y extent of the upper and lower rack banks
BLOCK = (1.4, -5.0, 2.6, 5.0)  # fallen rack across the main cross aisle, in line with rack column 8

TO_PICK, TO_DOCK, DWELL = 0, 1, 2


def layout():
    racks = [(x - RACK_W / 2, y0, x + RACK_W / 2, y1) for x in RACK_X for (y0, y1) in BANKS]
    aisles = RACK_X[:-1] + PITCH / 2
    # Pick faces at three depths in every aisle, kept to one side so others can pass.
    picks = [(x + (0.7 if j % 2 else -0.7), sy * y) for x in aisles for j, y in enumerate((10.0, 17.5, 25.0)) for sy in (1, -1)]
    docks = [[(sx * 36.0, y + dy) for dy in np.arange(-3.0, 3.01, 0.5)] for sx in (-1, 1) for y in (-20.0, 0.0, 20.0)]
    return np.array(racks, np.float32), picks, docks


def spawn(n: int, boxes: np.ndarray, rng) -> np.ndarray:
    occ, origin = occupancy(HALF, boxes, 1.0, 0.6)
    i, j = np.nonzero(~occ)
    assert len(i) >= n, f"only {len(i)} free spawn cells"
    pick = rng.choice(len(i), n, replace=False)
    return np.stack([origin[0] + j[pick] + 0.5, origin[1] + i[pick] + 0.5], 1) + rng.uniform(-0.2, 0.2, (n, 2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--seconds", type=float, default=120.0)
    ap.add_argument("--block-at", type=float, default=40.0, help="simulated time the cross aisle is blocked (<0: never)")
    ap.add_argument("--lane-bias", type=float, default=0.6)
    ap.add_argument("--jam-noise", type=float, default=0.25)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--report-every", type=float, default=5.0)
    ap.add_argument("--record", default=None)
    ap.add_argument("--record-fps", type=float, default=25.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    racks, picks, docks = layout()
    goals = picks + docks
    n_goals = len(goals)
    t0 = time.perf_counter()
    open_map = nav_fields(HALF, racks, goals)
    blocked_map = nav_fields(HALF, np.vstack([racks, BLOCK]), goals)
    fields = open_map
    fields.direction = np.concatenate([open_map.direction, blocked_map.direction])
    fields.distance = np.concatenate([open_map.distance, blocked_map.distance])
    print(f"navigation fields: {fields.n_fields} x {fields.direction.shape[1:3]} in {time.perf_counter() - t0:.1f}s", flush=True)
    boxes = np.vstack([racks, BLOCK])
    env = Environment(boxes=boxes, active=np.r_[np.ones(len(racks), bool), False], fields=fields)
    block_index = len(racks)

    n = args.n
    agents = AgentSpec(pos=spawn(n, boxes, rng), radius=0.3, mass=20.0, sense_radius=3.0, k_nearest=8)
    world = World(WorldConfig(half_size=HALF, seed=args.seed, device=args.device), agents, env)

    speed = rng.uniform(0.9, 1.1, n).astype(np.float32)
    task = np.full(n, TO_PICK, np.int8)
    goal = rng.integers(0, len(picks), n)
    knows = np.zeros(n, np.int8)
    dwell_until = np.zeros(n)
    deliveries = 0

    def push_params():
        # FIELD params: field id, speed, w_separate, sep_dist, lane_bias, tolerance, noise, jam_noise
        p = np.zeros((n, 8), np.float32)
        p[:, 0] = goal + n_goals * knows
        p[:, 1] = np.where(task == DWELL, 0.0, speed)
        p[:, 2] = 0.3
        p[:, 3] = 1.4
        p[:, 4] = args.lane_bias
        p[:, 5] = np.where(goal < len(picks), 0.8, 1.5)  # stop precisely at a pick face, anywhere along a dock
        p[:, 6] = 0.02
        p[:, 7] = args.jam_noise
        world.set_skill(slice(None), Skill.FIELD, p)

    push_params()
    rec = None
    if args.record:
        rec = Recorder(world, args.record, fps=args.record_fps, info={"example": "warehouse", **vars(args)},
                       extra={"task": (lambda: task, np.int8), "knows": (lambda: knows, np.int8)})

    control_dt = 0.2
    ticks = int(control_dt * world.cfg.physics_hz)
    cap = world.cfg.neighbor_capacity
    rows, last_report, wall0 = [], 0.0, time.perf_counter()
    window_deliveries = 0
    while world.time < args.seconds - 1e-9:
        world.step(ticks)
        now = world.time

        # Environment change.
        if 0 <= args.block_at <= now and not world.env.active[block_index]:
            world.set_box_active(block_index, True)

        # Local knowledge: see the blockage yourself, or hear it from a neighbor.
        pos = world.pos.numpy()[:, :2]
        if world.env.active[block_index]:
            x0, y0, x1, y1 = BLOCK
            dx = np.maximum(np.maximum(x0 - pos[:, 0], pos[:, 0] - x1), 0)
            dy = np.maximum(np.maximum(y0 - pos[:, 1], pos[:, 1] - y1), 0)
            sees = np.hypot(dx, dy) < world.sense_radius.numpy()
            nbr = world.nbr.numpy().reshape(n, cap)
            cnt = world.nbr_count.numpy()
            valid = np.arange(cap)[None, :] < cnt[:, None]
            heard = (knows[np.maximum(nbr, 0)] * valid).any(1)
            knows = (knows.astype(bool) | sees | heard).astype(np.int8)

        # Task logic (stands in for the robot's decision layer).
        status = world.status.numpy()
        arrived = (status == 1) & (task != DWELL)
        prev = task.copy()
        task[arrived] = DWELL
        dwell_until[arrived] = now + np.where(prev[arrived] == TO_PICK, 3.0, 2.0)
        done = (task == DWELL) & (now >= dwell_until)
        was_pick = done & (goal < len(picks))
        was_dock = done & (goal >= len(picks))
        goal[was_pick] = len(picks) + rng.integers(0, len(docks), was_pick.sum())
        task[was_pick] = TO_DOCK
        goal[was_dock] = rng.integers(0, len(picks), was_dock.sum())
        task[was_dock] = TO_PICK
        window_deliveries += int(was_dock.sum())
        deliveries += int(was_dock.sum())
        push_params()

        if now - last_report >= args.report_every - 1e-9:
            vel = world.vel.numpy()[:, :2]
            moving = task != DWELL
            near_block = (np.abs(pos[:, 0] - 2.0) < 6) & (np.abs(pos[:, 1]) < 5)
            corridor = np.where(np.abs(pos[:, 1]) < 5, "mid", np.where(pos[:, 1] > 30, "top", np.where(pos[:, 1] < -30, "bottom", "racks")))
            row = {
                "sim_time": round(now, 2), "blocked": bool(world.env.active[block_index]),
                "deliveries_per_min": round(window_deliveries * 60.0 / (now - last_report), 1),
                "knows": round(float(knows.mean()), 3),
                "mean_speed_moving": round(float(np.linalg.norm(vel[moving], axis=1).mean()), 3) if moving.any() else 0.0,
                "near_block": int(near_block.sum()),
                **{f"in_{c}": int((corridor == c).sum()) for c in ("top", "mid", "bottom")},
                "realtime_factor": round(now / (time.perf_counter() - wall0), 2),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
            last_report, window_deliveries = now, 0

    if rec:
        rec.close()
    print(f"total deliveries: {deliveries}")
    if args.out:
        with open(args.out, "a") as f:
            for r in rows:
                f.write(json.dumps({"n": n, **r}) + "\n")


if __name__ == "__main__":
    main()
