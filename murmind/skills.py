"""Batched skill execution.

Every agent has an active skill and its own parameter vector, so one kernel launch runs a
heterogeneous swarm: different agents can run different skills with different parameters.
Skills read only the agent's own state and its local neighbor list, and write a desired
velocity that the physics layer tracks.
"""

from __future__ import annotations

from enum import IntEnum

import warp as wp

N_PARAMS = 8
SkillParams = wp.types.vector(length=N_PARAMS, dtype=float)


class Skill(IntEnum):
    STOP = 0
    FLOCK = 1  # params: w_align, w_cohere, w_separate, sep_dist, speed, noise, w_wall, w_obstacle
    NAVIGATE = 2  # params: x, y, speed, tolerance
    FOLLOW = 3  # params: target agent id, distance, speed (target must be a current neighbor)
    FIELD = 4  # params: field id, speed, w_separate, sep_dist, lane_bias, tolerance, noise, jam_noise
    FORAGE = 5  # params: w_align, w_cohere, w_separate, speed, noise, w_obstacle, w_resource, slow_on_food


class Status(IntEnum):
    RUNNING = 0
    DONE = 1
    FAILED = 2


# kernel-side constants (mirror the enums above)
_FLOCK = wp.constant(int(Skill.FLOCK))
_NAVIGATE = wp.constant(int(Skill.NAVIGATE))
_FOLLOW = wp.constant(int(Skill.FOLLOW))
_FIELD = wp.constant(int(Skill.FIELD))
_FORAGE = wp.constant(int(Skill.FORAGE))
_RUNNING = wp.constant(int(Status.RUNNING))
_DONE = wp.constant(int(Status.DONE))
_FAILED = wp.constant(int(Status.FAILED))


@wp.func
def safe_normalize(v: wp.vec3, fallback: wp.vec3):
    n = wp.length(v)
    if n > 1.0e-6:
        return v / n
    return fallback


@wp.func
def wall_push(p: wp.vec3, half_size: float, margin: float):
    f = wp.vec3(0.0, 0.0, 0.0)
    for a in range(2):
        lo = p[a] + half_size
        hi = half_size - p[a]
        if lo < margin:
            f[a] = f[a] + (margin - lo) / margin
        if hi < margin:
            f[a] = f[a] - (margin - hi) / margin
    return f


@wp.func
def flock_vector(i: int, p: wp.vec3, h: wp.vec3, w_align: float, w_cohere: float, w_sep: float, sep_dist: float,
                 w_wall: float, pos: wp.array(dtype=wp.vec3), vel: wp.array(dtype=wp.vec3),
                 heading: wp.array(dtype=wp.vec3), nbr: wp.array(dtype=int), nbr_dist: wp.array(dtype=float),
                 nbr_count: wp.array(dtype=int), capacity: int, half_size: float):
    base = i * capacity
    c = nbr_count[i]
    align = h  # own heading counts, as in the Vicsek model
    centroid = wp.vec3(0.0, 0.0, 0.0)
    sep = wp.vec3(0.0, 0.0, 0.0)
    for m in range(c):
        j = nbr[base + m]
        d = nbr_dist[base + m]
        align = align + safe_normalize(vel[j], heading[j])
        centroid = centroid + pos[j]
        if d < sep_dist and d > 1.0e-6:
            sep = sep + (p - pos[j]) / (d * d)
    cohere = wp.vec3(0.0, 0.0, 0.0)
    if c > 0:
        cohere = centroid / float(c) - p
    return w_align * safe_normalize(align, h) + w_cohere * cohere + w_sep * sep + w_wall * wall_push(p, half_size, 2.0)


@wp.func
def grid_value(a: wp.array(dtype=float), x: float, y: float, x0: float, y0: float, cell: float, w: int, h: int):
    cx = wp.clamp(int((x - x0) / cell), 0, w - 1)
    cy = wp.clamp(int((y - y0) / cell), 0, h - 1)
    return a[cy * w + cx]


@wp.func
def obstacle_push(p: wp.vec3, rep: wp.array(dtype=wp.vec2), x0: float, y0: float, cell: float, n: int):
    if n <= 1:
        return wp.vec3(0.0, 0.0, 0.0)
    rx = wp.clamp(int((p[0] - x0) / cell), 0, n - 1)
    ry = wp.clamp(int((p[1] - y0) / cell), 0, n - 1)
    r2 = rep[ry * n + rx]
    return wp.vec3(r2[0], r2[1], 0.0)


@wp.kernel
def run_skills(
    pos: wp.array(dtype=wp.vec3),
    vel: wp.array(dtype=wp.vec3),
    heading: wp.array(dtype=wp.vec3),
    skill: wp.array(dtype=int),
    params: wp.array(dtype=SkillParams),
    nbr: wp.array(dtype=int),
    nbr_dist: wp.array(dtype=float),
    nbr_count: wp.array(dtype=int),
    capacity: int,
    half_size: float,
    seed: int,
    tick: wp.array(dtype=int),  # added to seed on the device, so a captured CUDA graph sees the current tick
    field_dir: wp.array(dtype=wp.vec2),
    field_dist: wp.array(dtype=float),
    field_x0: float,
    field_y0: float,
    field_cell: float,
    field_w: int,
    field_h: int,
    rep: wp.array(dtype=wp.vec2),  # push-away vectors near obstacles (see environment.repulsion_field)
    rep_x0: float,
    rep_y0: float,
    rep_cell: float,
    rep_n: int,
    res: wp.array(dtype=float),  # resource per cell (see ecology); a single zero when there are none
    res_x0: float,
    res_y0: float,
    res_cell: float,
    res_w: int,
    res_h: int,
    res_scale: float,  # resource amount counted as "plenty" when slowing down on food
    alive: wp.array(dtype=int),
    v_des: wp.array(dtype=wp.vec3),
    status: wp.array(dtype=int),
    turn_rate: wp.array(dtype=float),
    dt: float,
    heading_out: wp.array(dtype=wp.vec3),  # new headings; neighbors read `heading`, so it must not change here
):
    i = wp.tid()
    p = pos[i]
    h = heading[i]
    s = skill[i]
    q = params[i]
    out = wp.vec3(0.0, 0.0, 0.0)
    st = _RUNNING

    if alive[i] == 0:
        v_des[i] = wp.vec3(0.0, 0.0, 0.0)
        heading_out[i] = h
        return
    seed_t = seed + tick[0]
    if s == _FLOCK:
        dirv = flock_vector(i, p, h, q[0], q[1], q[2], q[3], q[6], pos, vel, heading, nbr, nbr_dist, nbr_count,
                            capacity, half_size)
        if q[7] > 0.0:
            dirv = dirv + q[7] * obstacle_push(p, rep, rep_x0, rep_y0, rep_cell, rep_n)
        dirv = safe_normalize(dirv, h)
        rng = wp.rand_init(seed_t, i)
        ang = wp.atan2(dirv[1], dirv[0]) + q[5] * (wp.randf(rng) - 0.5) * 2.0 * wp.pi
        out = q[4] * wp.vec3(wp.cos(ang), wp.sin(ang), 0.0)
    elif s == _FORAGE:
        # Flocking plus the local resource gradient; slow down where food is plentiful.
        dirv = flock_vector(i, p, h, q[0], q[1], q[2], 0.4, 2.0, pos, vel, heading, nbr, nbr_dist, nbr_count,
                            capacity, half_size)
        dirv = dirv + q[5] * obstacle_push(p, rep, rep_x0, rep_y0, rep_cell, rep_n)
        here = float(0.0)
        if res_w > 1:
            e = res_cell
            gx = grid_value(res, p[0] + e, p[1], res_x0, res_y0, res_cell, res_w, res_h) - grid_value(res, p[0] - e, p[1], res_x0, res_y0, res_cell, res_w, res_h)
            gy = grid_value(res, p[0], p[1] + e, res_x0, res_y0, res_cell, res_w, res_h) - grid_value(res, p[0], p[1] - e, res_x0, res_y0, res_cell, res_w, res_h)
            g = wp.vec3(gx, gy, 0.0)
            if wp.length(g) > 1.0e-6:
                dirv = dirv + q[6] * wp.normalize(g)
            here = grid_value(res, p[0], p[1], res_x0, res_y0, res_cell, res_w, res_h)
        dirv = safe_normalize(dirv, h)
        rng = wp.rand_init(seed_t, i)
        ang = wp.atan2(dirv[1], dirv[0]) + q[4] * (wp.randf(rng) - 0.5) * 2.0 * wp.pi
        slow = 1.0 - wp.clamp(q[7], 0.0, 1.0) * wp.clamp(here / wp.max(res_scale, 1.0e-6), 0.0, 1.0)
        out = q[3] * slow * wp.vec3(wp.cos(ang), wp.sin(ang), 0.0)
    elif s == _NAVIGATE:
        to = wp.vec3(q[0] - p[0], q[1] - p[1], 0.0)
        d = wp.length(to)
        if d < q[3]:
            st = _DONE
        else:
            out = q[2] * wp.min(d, 1.0) * to / d
    elif s == _FOLLOW:
        target = int(q[0])
        base = i * capacity
        found = int(0)
        for m in range(nbr_count[i]):
            if nbr[base + m] == target:
                found = 1
        if found == 0:
            st = _FAILED  # target is no longer locally visible
        else:
            to = pos[target] - p
            to = wp.vec3(to[0], to[1], 0.0)
            d = wp.length(to)
            gap = d - q[1]
            if d > 1.0e-6:
                out = q[2] * wp.clamp(gap, -1.0, 1.0) * to / d
    elif s == _FIELD:
        # Map direction from the agent's own navigation field, plus local avoidance.
        cx = wp.clamp(int((p[0] - field_x0) / field_cell), 0, field_w - 1)
        cy = wp.clamp(int((p[1] - field_y0) / field_cell), 0, field_h - 1)
        k = (int(q[0]) * field_h + cy) * field_w + cx
        g2 = field_dir[k]
        g = wp.vec3(g2[0], g2[1], 0.0)
        if field_dist[k] < q[5]:
            st = _DONE
        else:
            right = wp.vec3(g[1], -g[0], 0.0)
            sep = wp.vec3(0.0, 0.0, 0.0)
            lane = float(0.0)
            slow = float(1.0)
            base = i * capacity
            for m in range(nbr_count[i]):
                j = nbr[base + m]
                d = nbr_dist[base + m]
                rel = pos[j] - p
                ahead = wp.dot(rel, g)
                if d < q[3] and d > 1.0e-6:
                    sep = sep - rel / (d * d)
                    if ahead > 0.0:
                        # Someone close in front: slow down; if they come toward us, keep right.
                        slow = wp.min(slow, wp.max(0.2, (d - 0.5 * q[3]) / (0.5 * q[3])))
                        if wp.dot(vel[j], g) < 0.0:
                            lane = lane + 1.0
            dirv = safe_normalize(g + q[2] * sep + q[4] * lane * right, h)
            rng = wp.rand_init(seed_t, i)
            # Heading noise grows when the agent is stuck, which breaks deadlocks in crowds.
            stuck = wp.clamp(1.0 - wp.length(vel[i]) / wp.max(q[1], 1.0e-3), 0.0, 1.0)
            ang = wp.atan2(dirv[1], dirv[0]) + (q[6] + q[7] * stuck) * (wp.randf(rng) - 0.5) * 2.0 * wp.pi
            out = q[1] * slow * wp.vec3(wp.cos(ang), wp.sin(ang), 0.0)
    # STOP: zero velocity

    # Body dynamics: the heading turns toward the commanded direction at a limited rate, and
    # the robot drives along its heading, slowing down while it is still turning. A robot
    # that is told to stop keeps its heading.
    speed = wp.length(out)
    if speed > 1.0e-3:
        want = out / speed
        err = wp.atan2(h[0] * want[1] - h[1] * want[0], wp.dot(h, want))
        step = wp.clamp(err, -turn_rate[i] * dt, turn_rate[i] * dt)
        cs = wp.cos(step)
        sn = wp.sin(step)
        h = safe_normalize(wp.vec3(cs * h[0] - sn * h[1], sn * h[0] + cs * h[1], 0.0), h)
        out = h * (speed * wp.max(0.0, wp.cos(err)))
    v_des[i] = out
    status[i] = st
    heading_out[i] = h
