"""A mixed fleet in the warehouse: AMRs, arm-AMRs, robot dogs and humanoids.

    AMR        carries goods from a pick face to a dock
    arm-AMR    stationed at a pick face; picks items off the rack and hands them to an AMR
    robot dog  patrols the corridors; its sensors spot hazards from a distance
    humanoid   stands at a dock; takes goods from an AMR and stacks them by the wall

Every interaction is local: a handoff happens only between two robots that are next to each
other, and news of a blocked aisle spreads only from a robot that has seen it to its neighbors.
Only the dogs' inspection sensors recognize the blockage (from 6 m); every other robot learns
about it from a neighbor.

    python examples/warehouse_fleet.py --seconds 300 --record fleet.mrec
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from murmind import AgentSpec, Recorder, Skill, World, WorldConfig
from murmind.environment import Environment, nav_fields

from warehouse import BLOCK, HALF, layout, spawn

AMR, ARM, DOG, HUMANOID = 0, 1, 2, 3
TYPE_NAMES = ["amr", "arm_amr", "dog", "humanoid"]
# radius, mass, speed, sense radius, neighbors
BODY = {AMR: (0.30, 20.0, 1.0, 3.0, 8), ARM: (0.35, 40.0, 0.5, 3.0, 8), DOG: (0.30, 15.0, 1.4, 6.0, 8),
        HUMANOID: (0.28, 60.0, 0.8, 3.0, 8)}

# Per-agent state codes, recorded for rendering.
# AMR: 0 to pick, 1 to dock, 2 waiting for a handoff, 3 in a handoff
# arm-AMR: 0 ready (holding an item), 1 picking from the rack, 2 handing over
# dog: 0 patrolling
# humanoid: 0 free, 1 receiving, 2 walking to the stack, 3 walking back, 4 walking to an AMR
TO_PICK, TO_DOCK, WAITING, HANDOFF = 0, 1, 2, 3
READY, PICKING, GIVING = 0, 1, 2
FREE, RECEIVING, TO_STACK, BACK, FETCH = 0, 1, 2, 3, 4


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--amr", type=int, default=500)
    ap.add_argument("--dogs", type=int, default=16)
    ap.add_argument("--humanoids-per-dock", type=int, default=5)
    ap.add_argument("--seconds", type=float, default=300.0)
    ap.add_argument("--block-at", type=float, default=60.0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--report-every", type=float, default=5.0)
    ap.add_argument("--record", default=None)
    ap.add_argument("--record-fps", type=float, default=25.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    racks, picks, docks = layout()
    # Half of the pick faces have an arm-AMR, alternating between the upper and lower bank.
    stations = [i for i in range(len(picks)) if (i // 2) % 2 == i % 2]
    patrol = [(x, y) for y in (35.0, -35.0) for x in (-30.0, -10.0, 10.0, 30.0)] + \
             [(x, 0.0) for x in (-24.0, -8.0, 12.0, 26.0)] + [(sx * 34.0, y) for sx in (-1, 1) for y in (-10.0, 10.0)]
    goals = picks + docks + patrol
    G = len(goals)
    dock0, patrol0 = len(picks), len(picks) + len(docks)
    t0 = time.perf_counter()
    open_map = nav_fields(HALF, racks, goals)
    blocked_map = nav_fields(HALF, np.vstack([racks, BLOCK]), goals)
    open_map.direction = np.concatenate([open_map.direction, blocked_map.direction])
    open_map.distance = np.concatenate([open_map.distance, blocked_map.distance])
    print(f"navigation fields: {open_map.n_fields} in {time.perf_counter() - t0:.1f}s", flush=True)
    boxes = np.vstack([racks, BLOCK])
    env = Environment(boxes=boxes, active=np.r_[np.ones(len(racks), bool), False], fields=open_map)
    block_index = len(racks)

    # ---- the fleet -----------------------------------------------------------------------
    n_arm, n_hum = len(stations), len(docks) * args.humanoids_per_dock
    kind = np.r_[np.full(args.amr, AMR), np.full(n_arm, ARM), np.full(args.dogs, DOG), np.full(n_hum, HUMANOID)]
    n = len(kind)
    ia, ir, id_, ih = (np.nonzero(kind == k)[0] for k in (AMR, ARM, DOG, HUMANOID))
    pos = np.zeros((n, 2))
    arm_station = np.array(stations)
    pos[ir] = np.array(picks)[arm_station]
    hum_dock = np.repeat(np.arange(len(docks)), args.humanoids_per_dock)
    offs = (np.arange(args.humanoids_per_dock) - (args.humanoids_per_dock - 1) / 2) * 1.4
    hum_home = np.array([(np.sign(docks[d][0][0]) * 37.6, docks[d][6][1] + offs[k % args.humanoids_per_dock])
                         for k, d in enumerate(hum_dock)])
    hum_stack = hum_home * np.array([39.2 / 37.6, 1.0])
    pos[ih] = hum_home
    # Mobile robots spawn in free space away from the stationed ones.
    free = spawn(len(ia) + len(id_) + 200, boxes, rng)
    taken = np.r_[pos[ir], pos[ih]]
    ok = np.min(np.linalg.norm(free[:, None] - taken[None], axis=2), axis=1) > 1.5
    free = free[ok]
    pos[ia] = free[: len(ia)]
    pos[id_] = free[len(ia): len(ia) + len(id_)]
    col = lambda j: np.array([BODY[k][j] for k in kind])
    agents = AgentSpec(pos=pos, radius=col(0), mass=col(1), sense_radius=col(3), k_nearest=col(4).astype(int), type_id=kind)
    world = World(WorldConfig(half_size=HALF, seed=args.seed, device=args.device), agents, env)
    speed = col(2).astype(np.float32) * rng.uniform(0.9, 1.1, n).astype(np.float32)

    # ---- per-agent state (each robot's own memory) ---------------------------------------
    state = np.zeros(n, np.int8)
    goal = np.zeros(n, np.int64)
    goal[ia] = rng.choice(arm_station, len(ia))
    goal[ir] = arm_station
    goal[id_] = patrol0 + rng.integers(0, len(patrol), len(id_))
    timer = np.zeros(n)
    partner = np.full(n, -1)
    fetch_pt = np.zeros((n, 2))
    carry = np.zeros(n, np.int8)
    carry[ir] = 1
    knows = np.zeros(n, np.int8)
    station_arm = {s: a for s, a in zip(arm_station, ir)}
    stats = {"handoffs_pick": 0, "handoffs_dock": 0}

    def push():
        skill = np.full(n, int(Skill.FIELD), np.int32)
        p = np.zeros((n, 8), np.float32)
        p[:, 0] = goal + G * knows
        p[:, 1] = speed
        p[:, 2], p[:, 3], p[:, 4], p[:, 6], p[:, 7] = 0.3, 1.4, 0.6, 0.02, 0.25
        p[:, 5] = 1.5
        p[id_, 5] = 2.0
        # Robots that are working in place hold still.
        hold = ((kind == AMR) & (state >= WAITING)) | ((kind == ARM)) | ((kind == HUMANOID) & (state <= RECEIVING))
        skill[hold] = int(Skill.STOP)
        # Arm-AMRs return to their face if pushed away; humanoids walk to the stack and back.
        arm_off = ir[np.linalg.norm(cur_pos[ir] - np.array(picks)[goal[ir]], axis=1) > 0.6]
        skill[arm_off] = int(Skill.FIELD)
        p[arm_off, 1], p[arm_off, 5] = 0.3, 0.3
        walk = ih[state[ih] >= TO_STACK]
        tgt = np.where((state[walk] == TO_STACK)[:, None], hum_stack[walk - ih[0]], hum_home[walk - ih[0]])
        tgt = np.where((state[walk] == FETCH)[:, None], fetch_pt[walk], tgt)
        skill[walk] = int(Skill.NAVIGATE)
        p[walk, 0], p[walk, 1], p[walk, 2], p[walk, 3] = tgt[:, 0], tgt[:, 1], speed[walk], 0.3
        world.assign_skills(skill, p)

    cur_pos = world.pos.numpy()[:, :2]
    push()
    rec = None
    if args.record:
        rec = Recorder(world, args.record, fps=args.record_fps,
                       info={"example": "warehouse_fleet", "types": TYPE_NAMES, **vars(args)},
                       extra={"state": (lambda: state, np.int8), "knows": (lambda: knows, np.int8),
                              "carry": (lambda: carry, np.int8)})

    control_dt = 0.2
    ticks = int(control_dt * world.cfg.physics_hz)
    cap = world.cfg.neighbor_capacity
    rows, last, wall0, first_knower = [], 0.0, time.perf_counter(), None
    window = {"handoffs_pick": 0, "handoffs_dock": 0}
    while world.time < args.seconds - 1e-9:
        world.step(ticks)
        now = world.time
        cur_pos = world.pos.numpy()[:, :2]
        status = world.status.numpy()

        # Environment change and local knowledge.
        if 0 <= args.block_at <= now and not world.env.active[block_index]:
            world.set_box_active(block_index, True)
        if world.env.active[block_index]:
            x0, y0, x1, y1 = BLOCK
            dx = np.maximum(np.maximum(x0 - cur_pos[:, 0], cur_pos[:, 0] - x1), 0)
            dy = np.maximum(np.maximum(y0 - cur_pos[:, 1], cur_pos[:, 1] - y1), 0)
            sight = np.where(kind == DOG, 6.0, 0.0)  # only dogs carry inspection sensors
            sees = np.hypot(dx, dy) < sight
            nbr = world.nbr.numpy().reshape(n, cap)
            valid = np.arange(cap)[None, :] < world.nbr_count.numpy()[:, None]
            heard = (knows[np.maximum(nbr, 0)] * valid).any(1)
            if first_knower is None and sees.any():
                first_knower = TYPE_NAMES[kind[np.nonzero(sees)[0][0]]]
            knows = (knows.astype(bool) | sees | heard).astype(np.int8)

        # Dogs: next patrol point on arrival.
        arrived = id_[status[id_] == 1]
        goal[arrived] = patrol0 + rng.integers(0, len(patrol), len(arrived))

        # Arm-AMRs: finish picking or giving.
        for a in ir[(state[ir] != READY) & (timer[ir] <= now)]:
            if state[a] == GIVING:
                state[a], timer[a] = PICKING, now + 6.0  # reach into the rack for the next item
            else:
                state[a], carry[a] = READY, 1

        # AMRs: arrive, wait, hand off.
        # At a pick face the arm-AMR stands on the goal itself, so being right next to it counts.
        to_pick = ia[state[ia] == TO_PICK]
        beside = np.zeros(n, bool)
        if len(to_pick):
            arm_of = np.array([station_arm[g] for g in goal[to_pick]])
            beside[to_pick] = np.linalg.norm(cur_pos[arm_of] - cur_pos[to_pick], axis=1) < 1.5
        amr_arrived = ia[((status[ia] == 1) | beside[ia]) & (state[ia] <= TO_DOCK)]
        state[amr_arrived] = WAITING
        for i in ia[state[ia] == WAITING]:
            if goal[i] < dock0:  # at a pick face: need the arm-AMR there, holding an item
                a = station_arm[goal[i]]
                if state[a] == READY and np.linalg.norm(cur_pos[a] - cur_pos[i]) < 2.2:
                    state[i], state[a], partner[i] = HANDOFF, GIVING, a
                    timer[i] = timer[a] = now + 3.0
                    carry[a] = 0
            else:  # at a dock: a free humanoid nearby walks over to take the goods
                cand = ih[(state[ih] == FREE)]
                if len(cand):
                    d = np.linalg.norm(cur_pos[cand] - cur_pos[i], axis=1)
                    j = int(np.argmin(d))
                    if d[j] < 6.0:
                        h = cand[j]
                        side = cur_pos[h] - cur_pos[i]
                        fetch_pt[h] = cur_pos[i] + 0.7 * side / max(np.linalg.norm(side), 1e-6)
                        state[i], state[h], partner[i], partner[h] = HANDOFF, FETCH, h, i
                        timer[i] = np.inf  # released when the humanoid has taken the goods
        # Humanoids: walk over, receive, carry to the stack, walk back.
        reached = ih[(state[ih] == FETCH) & (status[ih] == 1)]
        state[reached], timer[reached] = RECEIVING, now + 2.0
        for h in ih[(state[ih] == RECEIVING) & (timer[ih] <= now)]:
            state[h], carry[h] = TO_STACK, 1
            timer[partner[h]] = now  # the AMR is free to go
            partner[h] = -1
        for i in ia[(state[ia] == HANDOFF) & (timer[ia] <= now)]:
            if goal[i] < dock0:
                carry[i], goal[i], state[i] = 1, dock0 + rng.integers(0, len(docks)), TO_DOCK
                stats["handoffs_pick"] += 1
                window["handoffs_pick"] += 1
            else:
                carry[i], goal[i], state[i] = 0, rng.choice(arm_station), TO_PICK
                stats["handoffs_dock"] += 1
                window["handoffs_dock"] += 1
            partner[i] = -1

        at_stack = ih[(state[ih] == TO_STACK) & (status[ih] == 1)]
        state[at_stack], carry[at_stack] = BACK, 0
        home = ih[(state[ih] == BACK) & (status[ih] == 1)]
        state[home] = FREE

        push()

        if now - last >= args.report_every - 1e-9:
            dt = now - last
            row = {"sim_time": round(now, 2), "blocked": bool(world.env.active[block_index]),
                   "pick_handoffs_per_min": round(window["handoffs_pick"] * 60 / dt, 1),
                   "dock_handoffs_per_min": round(window["handoffs_dock"] * 60 / dt, 1),
                   "knows": round(float(knows.mean()), 3), "first_knower": first_knower,
                   "amr_waiting": int((state[ia] == WAITING).sum()),
                   "arms_ready": int((state[ir] == READY).sum()), "humans_free": int((state[ih] == FREE).sum()),
                   "realtime_factor": round(now / (time.perf_counter() - wall0), 2)}
            rows.append(row)
            print(json.dumps(row), flush=True)
            last, window = now, {k: 0 for k in window}

    if rec:
        rec.close()
    print(json.dumps({"total": stats, "n": n, "types": {t: int((kind == k).sum()) for k, t in enumerate(TYPE_NAMES)}}))
    if args.out:
        with open(args.out, "a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
