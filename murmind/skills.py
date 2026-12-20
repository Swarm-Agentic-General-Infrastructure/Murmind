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
    FLOCK = 1  # params: w_align, w_cohere, w_separate, sep_dist, speed, noise, w_wall, -
    NAVIGATE = 2  # params: x, y, speed, tolerance
    FOLLOW = 3  # params: target agent id, distance, speed (target must be a current neighbor)


class Status(IntEnum):
    RUNNING = 0
    DONE = 1
    FAILED = 2


# kernel-side constants (mirror the enums above)
_FLOCK = wp.constant(int(Skill.FLOCK))
_NAVIGATE = wp.constant(int(Skill.NAVIGATE))
_FOLLOW = wp.constant(int(Skill.FOLLOW))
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
    v_des: wp.array(dtype=wp.vec3),
    status: wp.array(dtype=int),
):
    i = wp.tid()
    p = pos[i]
    h = heading[i]
    s = skill[i]
    q = params[i]
    out = wp.vec3(0.0, 0.0, 0.0)
    st = _RUNNING

    if s == _FLOCK:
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
            if d < q[3] and d > 1.0e-6:
                sep = sep + (p - pos[j]) / (d * d)
        cohere = wp.vec3(0.0, 0.0, 0.0)
        if c > 0:
            cohere = centroid / float(c) - p
        dirv = q[0] * safe_normalize(align, h) + q[1] * cohere + q[2] * sep + q[6] * wall_push(p, half_size, 2.0)
        dirv = safe_normalize(dirv, h)
        rng = wp.rand_init(seed, i)
        ang = wp.atan2(dirv[1], dirv[0]) + q[5] * (wp.randf(rng) - 0.5) * 2.0 * wp.pi
        out = q[4] * wp.vec3(wp.cos(ang), wp.sin(ang), 0.0)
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
    # STOP: zero velocity

    v_des[i] = out
    status[i] = st
    heading[i] = safe_normalize(out, h)
