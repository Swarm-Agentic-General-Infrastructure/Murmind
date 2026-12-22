"""Built-in skills and their inputs, written as plugins (see murmind.skillkit).

Every agent has an active skill and its own parameter vector, so a heterogeneous swarm runs in
one pass: different agents can run different skills with different parameters. Skills read only
the agent's own state, its local neighbor list and the inputs they declare, and give a desired
velocity that the physics layer tracks. The helpers here (flock_vector, wall_push, grid_value,
obstacle_push) are meant to be reused by user skills.
"""

from __future__ import annotations

from enum import IntEnum

import warp as wp

from murmind.fields import FieldView, FieldView2
from murmind.skillkit import DONE, FAILED, RUNNING, Param, Params, SkillContext, Status, register_input, safe_normalize, \
    skill, skill_rng

N_PARAMS = 8  # parameters of the built-in skills (World.params is at least this wide)
SkillParams = wp.types.vector(length=N_PARAMS, dtype=float)


class Skill(IntEnum):
    STOP = 0
    FLOCK = 1  # params: w_align, w_cohere, w_separate, sep_dist, speed, noise, w_wall, w_obstacle
    NAVIGATE = 2  # params: x, y, speed, tolerance
    FOLLOW = 3  # params: target agent id, distance, speed (target must be a current neighbor)
    FIELD = 4  # params: field id, speed, w_separate, sep_dist, lane_bias, tolerance, noise, jam_noise
    FORAGE = 5  # params: w_align, w_cohere, w_separate, speed, noise, w_obstacle, w_resource, slow_on_food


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




# ---- inputs ----------------------------------------------------------------------------------
# Fields by name (murmind.fields): "field:<name>" for scalar fields (a FieldView), "vfield:<name>"
# for vec2 fields (a FieldView2). A field the world does not have is a single zero cell (w = 1),
# which the built-in skills skip.
register_input("field", FieldView, lambda world, name: world._field(name).view, "a scalar field by name")
register_input("vfield", FieldView2, lambda world, name: world._field(name, wp.vec2).view, "a vec2 field by name")
register_input("attr", None, lambda world, name: world.attr[name] if name in world.attr else world.add_attribute(name),
               "a per-agent attribute by name, added from its registered AttributeSpec if missing (annotate its array type)")
register_input("resource_scale", float, lambda world, _arg: world.res_scale,
               "resource amount counted as plenty (set by the ecology)")


# ---- built-in skills (registered in the order models see them; ids from Skill) ---------------
_INF = float("inf")


@skill(name="stop", id=Skill.STOP, description="Stand still.")
def stop(i: int, ctx: SkillContext):
    return wp.vec3(0.0, 0.0, 0.0), RUNNING


@skill(name="navigate", id=Skill.NAVIGATE, tool="navigate_to",
       params={"x": Param("-half_size", "half_size", None), "y": Param("-half_size", "half_size", None),
               "speed": Param(0.0, _INF, "0.8*max_speed", kind="speed"), "tolerance": Param(0.05, _INF, 0.5)},
       description="Drive to absolute coordinates (x, y); done within `tolerance` meters.")
def navigate(i: int, ctx: SkillContext, q: Params):
    p = ctx.pos[i]
    to = wp.vec3(q.x - p[0], q.y - p[1], 0.0)
    d = wp.length(to)
    out = wp.vec3(0.0, 0.0, 0.0)
    st = RUNNING
    if d < q.tolerance:
        st = DONE
    else:
        out = q.speed * wp.min(d, 1.0) * to / d
    return out, st


@skill(name="follow", id=Skill.FOLLOW,
       params={"target": Param(kind="neighbor"), "distance": Param(0.0, 10.0, 1.0),
               "speed": Param(0.0, _INF, "0.8*max_speed", kind="speed")},
       inputs=["neighbors"], description="Follow a visible neighbor at a distance; fails when it is out of sight.")
def follow(i: int, ctx: SkillContext, q: Params):
    p = ctx.pos[i]
    out = wp.vec3(0.0, 0.0, 0.0)
    st = RUNNING
    base = i * ctx.capacity
    found = int(0)
    for m in range(ctx.nbr_count[i]):
        if ctx.nbr[base + m] == q.target:
            found = 1
    if found == 0:
        st = FAILED  # target is no longer locally visible
    else:
        to = ctx.pos[q.target] - p
        to = wp.vec3(to[0], to[1], 0.0)
        d = wp.length(to)
        gap = d - q.distance
        if d > 1.0e-6:
            out = q.speed * wp.clamp(gap, -1.0, 1.0) * to / d
    return out, st


@skill(name="flock", id=Skill.FLOCK,
       params={"align": Param(0.0, 5.0, 1.0), "cohere": Param(0.0, 5.0, 0.05), "separate": Param(0.0, 5.0, 0.05),
               "sep_dist": Param(0.0, _INF, 0.4, model=False), "speed": Param(0.0, _INF, 0.5, kind="speed"),
               "noise": Param(0.0, 1.0, 0.05, model=False), "wall": Param(0.0, _INF, 2.0, model=False),
               "obstacle": Param(0.0, _INF, 0.0, model=False)},
       inputs=["neighbors", "vfield:obstacle_repulsion"], description="Move together with your neighbors (align, cohere, separate).")
def flock(i: int, ctx: SkillContext, q: Params, obstacles: FieldView2):
    p = ctx.pos[i]
    h = ctx.heading[i]
    dirv = flock_vector(i, p, h, q.align, q.cohere, q.separate, q.sep_dist, q.wall, ctx.pos, ctx.vel, ctx.heading,
                        ctx.nbr, ctx.nbr_dist, ctx.nbr_count, ctx.capacity, ctx.half_size)
    if q.obstacle > 0.0:
        dirv = dirv + q.obstacle * obstacle_push(p, obstacles.data, obstacles.x0, obstacles.y0, obstacles.cell, obstacles.w)
    dirv = safe_normalize(dirv, h)
    rng = skill_rng(ctx, i)
    ang = wp.atan2(dirv[1], dirv[0]) + q.noise * (wp.randf(rng) - 0.5) * 2.0 * wp.pi
    return q.speed * wp.vec3(wp.cos(ang), wp.sin(ang), 0.0), RUNNING


@skill(name="field", id=Skill.FIELD, tool=False,
       params={"field": Param(0, _INF, 0, kind="int"), "speed": Param(0.0, _INF, 1.0, kind="speed"),
               "separate": Param(0.0, _INF, 0.5), "sep_dist": Param(0.0, _INF, 1.0), "lane_bias": Param(0.0, _INF, 0.6),
               "tolerance": Param(0.0, _INF, 1.0), "noise": Param(0.0, 1.0, 0.05), "jam_noise": Param(0.0, 1.0, 0.25)},
       inputs=["neighbors", "vfield:nav_direction", "field:nav_distance"], description="Follow a navigation field to its goal, keeping right in crowds.")
def follow_field(i: int, ctx: SkillContext, q: Params, nav: FieldView2, dist: FieldView):
    # Map direction from the agent's own navigation field, plus local avoidance.
    p = ctx.pos[i]
    h = ctx.heading[i]
    out = wp.vec3(0.0, 0.0, 0.0)
    st = RUNNING
    cx = wp.clamp(int((p[0] - nav.x0) / nav.cell), 0, nav.w - 1)
    cy = wp.clamp(int((p[1] - nav.y0) / nav.cell), 0, nav.h - 1)
    k = (q.field * nav.h + cy) * nav.w + cx
    g2 = nav.data[k]
    g = wp.vec3(g2[0], g2[1], 0.0)
    if dist.data[k] < q.tolerance:
        st = DONE
    else:
        right = wp.vec3(g[1], -g[0], 0.0)
        sep = wp.vec3(0.0, 0.0, 0.0)
        lane = float(0.0)
        slow = float(1.0)
        base = i * ctx.capacity
        for m in range(ctx.nbr_count[i]):
            j = ctx.nbr[base + m]
            d = ctx.nbr_dist[base + m]
            rel = ctx.pos[j] - p
            ahead = wp.dot(rel, g)
            if d < q.sep_dist and d > 1.0e-6:
                sep = sep - rel / (d * d)
                if ahead > 0.0:
                    # Someone close in front: slow down; if they come toward us, keep right.
                    slow = wp.min(slow, wp.max(0.2, (d - 0.5 * q.sep_dist) / (0.5 * q.sep_dist)))
                    if wp.dot(ctx.vel[j], g) < 0.0:
                        lane = lane + 1.0
        dirv = safe_normalize(g + q.separate * sep + q.lane_bias * lane * right, h)
        rng = skill_rng(ctx, i)
        # Heading noise grows when the agent is stuck, which breaks deadlocks in crowds.
        stuck = wp.clamp(1.0 - wp.length(ctx.vel[i]) / wp.max(q.speed, 1.0e-3), 0.0, 1.0)
        ang = wp.atan2(dirv[1], dirv[0]) + (q.noise + q.jam_noise * stuck) * (wp.randf(rng) - 0.5) * 2.0 * wp.pi
        out = q.speed * slow * wp.vec3(wp.cos(ang), wp.sin(ang), 0.0)
    return out, st


@skill(name="forage", id=Skill.FORAGE, tool=False,
       params={"align": Param(0.0, 5.0, 1.0), "cohere": Param(0.0, 5.0, 0.05), "separate": Param(0.0, 5.0, 0.05),
               "speed": Param(0.0, _INF, 0.5, kind="speed"), "noise": Param(0.0, 1.0, 0.05),
               "obstacle": Param(0.0, _INF, 0.0), "resource": Param(0.0, _INF, 1.0), "slow_on_food": Param(0.0, 1.0, 0.0)},
       inputs=["neighbors", "vfield:obstacle_repulsion", "field:resource", "resource_scale"],
       description="Flock and move up the local resource gradient; slow down where food is plentiful.")
def forage(i: int, ctx: SkillContext, q: Params, obstacles: FieldView2, res: FieldView, plenty: float):
    p = ctx.pos[i]
    h = ctx.heading[i]
    dirv = flock_vector(i, p, h, q.align, q.cohere, q.separate, 0.4, 2.0, ctx.pos, ctx.vel, ctx.heading, ctx.nbr,
                        ctx.nbr_dist, ctx.nbr_count, ctx.capacity, ctx.half_size)
    dirv = dirv + q.obstacle * obstacle_push(p, obstacles.data, obstacles.x0, obstacles.y0, obstacles.cell, obstacles.w)
    here = float(0.0)
    if res.w > 1:
        e = res.cell
        gx = grid_value(res.data, p[0] + e, p[1], res.x0, res.y0, res.cell, res.w, res.h) - grid_value(res.data, p[0] - e, p[1], res.x0, res.y0, res.cell, res.w, res.h)
        gy = grid_value(res.data, p[0], p[1] + e, res.x0, res.y0, res.cell, res.w, res.h) - grid_value(res.data, p[0], p[1] - e, res.x0, res.y0, res.cell, res.w, res.h)
        g = wp.vec3(gx, gy, 0.0)
        if wp.length(g) > 1.0e-6:
            dirv = dirv + q.resource * wp.normalize(g)
        here = grid_value(res.data, p[0], p[1], res.x0, res.y0, res.cell, res.w, res.h)
    dirv = safe_normalize(dirv, h)
    rng = skill_rng(ctx, i)
    ang = wp.atan2(dirv[1], dirv[0]) + q.noise * (wp.randf(rng) - 0.5) * 2.0 * wp.pi
    slow = 1.0 - wp.clamp(q.slow_on_food, 0.0, 1.0) * wp.clamp(here / wp.max(plenty, 1.0e-6), 0.0, 1.0)
    return q.speed * slow * wp.vec3(wp.cos(ang), wp.sin(ang), 0.0), RUNNING
