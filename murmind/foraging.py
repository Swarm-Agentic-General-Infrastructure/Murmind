"""Foraging skills: search, pick up, carry home and return to a site, with local sensing only.

Central-place foraging: robots leave a home (a nest), look for small objects (seeds), carry them
home and go out again. The skills need no global position and no pheromone field; a robot knows
the way home by path integration (the home vector sensor, murmind.sensors.home, mounted as
"home") and sees objects only within a short range (the input "objects", murmind.objects).

    explore      Levy or correlated random walk (state per agent: the remaining leg and its direction)
    search       explore until a free object is in sight (done) -- the "seed seen" event
    pick_up      go to the best object in sight and grasp it (done when holding, fails if none)
    carry_home   carry the held object toward home (done within `tolerance` of home, fails if holding nothing)
    go_home      drive home by the home vector
    go_to_site   drive to (x, y) in the home frame (a remembered site, or one a neighbor told)
    bring_home   composite: carry_home, then release

Positions in the home frame are the robot's own estimates (sensor "home", output "pos"), so a
remembered site is where the robot believes it was, with its odometry error. Objects that the
robot estimates to lie within `min_home` of home are ignored (e.g. seeds already in the nest).
Importing this module registers the skills; the world needs the home sensor for all but explore.
"""

from __future__ import annotations

import warp as wp

from murmind import manipulation  # noqa: F401  (registers the input "objects")
from murmind import registry
from murmind.attributes import AttributeSpec
from murmind.objects import ObjectsView, closest_on_body, rotate
from murmind.grid import grid_bucket, grid_coord, grid_end
from murmind.skillkit import DONE, FAILED, RUNNING, Param, Params, SkillContext, Step, composite, safe_normalize, skill
from murmind.skills import wall_push

_INF = float("inf")
HOME = "sensor:home.pos"

registry.register("attribute", "walk_leg", AttributeSpec("walk_leg", wp.float32, 0.0, record=False,
                                                         description="explore: meters left on the current leg"))
registry.register("attribute", "walk_dir", AttributeSpec("walk_dir", wp.float32, 0.0, record=False,
                                                         description="explore: heading of the current leg [rad]"))


@wp.func
def levy_walk(i: int, ctx: SkillContext, speed: float, step: float, mu: float, max_leg: float, turn: float,
              leg: wp.array(dtype=float), ang: wp.array(dtype=float)):
    """Straight legs in random directions with lengths from a power law p(l) ~ l^-mu (l >= step, at most max_leg):
    a Levy walk for mu near 2, close to a correlated random walk for mu >= 3. `turn` [rad/sqrt(s)] adds a
    random wiggle. Walls end a leg and turn it inward."""
    rng = wp.rand_init(ctx.seed + ctx.tick[0], i + 0x30000000)
    p = ctx.pos[i]
    l = leg[i]
    a = ang[i]
    if l <= 0.0:
        a = 2.0 * wp.pi * wp.randf(rng)
        u = wp.max(wp.randf(rng), 1.0e-6)
        l = wp.min(step * wp.pow(u, -1.0 / wp.max(mu - 1.0, 0.05)), max_leg)
    elif turn > 0.0:
        a = a + turn * wp.sqrt(ctx.dt) * wp.randn(rng)
    l = l - wp.max(wp.length(ctx.vel[i]), 0.25 * speed) * ctx.dt
    d = wp.vec3(wp.cos(a), wp.sin(a), 0.0)
    w = wall_push(p, ctx.half_size, 1.0)
    if wp.length(w) > 0.0 and wp.dot(w, d) < 0.0:
        d = safe_normalize(d + 2.0 * w, d)
        a = wp.atan2(d[1], d[0])
    leg[i] = l
    ang[i] = a
    return speed * d


@wp.func
def home_vec(home: wp.array2d(dtype=float), i: int):
    return wp.vec3(home[i, 0], home[i, 1], 0.0)


@wp.func
def best_object(i: int, p: wp.vec3, ob: ObjectsView, home: wp.array2d(dtype=float), max_range: float,
                max_holders: int, prefer_held: float, min_home: float, kind: int):
    """The object in sight (surface within max_range) with the lowest score, distance minus prefer_held if
    someone holds it; only objects with fewer than max_holders holders, of type `kind` (-1 any), that the
    robot believes are at least min_home from home. -1 if none."""
    best = int(-1)
    if ob.n == 0:
        return best
    best_s = float(1.0e30)
    g = ob.sense_grid  # the result does not depend on the order of the visits
    rq = max_range + ob.max_bound + 1.0e-3
    x0 = grid_coord((p[0] - rq) * g.inv)
    x1 = grid_end(x0, grid_coord((p[0] + rq) * g.inv), g.dim)
    y0 = grid_coord((p[1] - rq) * g.inv)
    y1 = grid_end(y0, grid_coord((p[1] + rq) * g.inv), g.dim)
    est = home_vec(home, i)
    for cy in range(y0, y1 + 1):
        for cx in range(x0, x1 + 1):
            bk = grid_bucket(cx, cy, g.dim)
            for s in range(g.starts[bk], g.ends[bk]):
                j = g.ids[s]
                if ob.alive[j] != 0 and ob.held_count[j] < max_holders and (kind < 0 or ob.type_id[j] == kind):
                    c = ob.pos[j]
                    d = wp.length(c - p) - ob.bound[j]
                    if d <= max_range:
                        ok = True
                        if min_home > 0.0:
                            ok = wp.length(est + c - p) >= min_home
                        if ok:
                            sc = d
                            if ob.held_count[j] > 0:
                                sc = sc - prefer_held
                            if sc < best_s or (sc == best_s and j < best):
                                best_s = sc
                                best = j
    return best


_WALK = {"speed": Param(0.0, _INF, "0.8*max_speed", kind="speed"),
         "step": Param(0.05, _INF, 1.0, doc="shortest leg [m]"),
         "mu": Param(1.1, 5.0, 2.0, doc="leg length exponent: about 2 Levy flight, 3 or more short random walk"),
         "max_leg": Param(0.1, _INF, 20.0, doc="longest leg [m]"),
         "turn": Param(0.0, 3.0, 0.3, model=False)}


@skill(name="explore", params=dict(_WALK), inputs=["attr:walk_leg", "attr:walk_dir"],
       description="Wander: straight legs in random directions, leg lengths from a power law (Levy walk).")
def explore(i: int, ctx: SkillContext, q: Params, leg: wp.array(dtype=float), ang: wp.array(dtype=float)):
    return levy_walk(i, ctx, q.speed, q.step, q.mu, q.max_leg, q.turn, leg, ang), RUNNING


@skill(name="search",
       params={**_WALK, "sense": Param(0.0, _INF, 1.0, model=False), "max_holders": Param(1, 64, 1, kind="int", model=False),
               "min_home": Param(0.0, _INF, 0.0, model=False), "kind": Param(-1, 1 << 20, -1, kind="int", model=False)},
       inputs=["objects", HOME, "attr:walk_leg", "attr:walk_dir"],
       description="Wander (Levy walk) until a free seed is in sight; done then.")
def search(i: int, ctx: SkillContext, q: Params, ob: ObjectsView, home: wp.array2d(dtype=float),
           leg: wp.array(dtype=float), ang: wp.array(dtype=float)):
    if best_object(i, ctx.pos[i], ob, home, q.sense, q.max_holders, 0.0, q.min_home, q.kind) >= 0:
        return wp.vec3(0.0, 0.0, 0.0), DONE
    return levy_walk(i, ctx, q.speed, q.step, q.mu, q.max_leg, q.turn, leg, ang), RUNNING


@skill(name="pick_up",
       params={"speed": Param(0.0, _INF, "0.5*max_speed", kind="speed"), "sense": Param(0.0, _INF, 1.0, model=False),
               "max_holders": Param(1, 64, 1, kind="int", doc="join objects that fewer than this many already hold"),
               "prefer_held": Param(0.0, _INF, 0.0, doc="meters of preference for objects others already hold"),
               "min_home": Param(0.0, _INF, 0.0, model=False), "kind": Param(-1, 1 << 20, -1, kind="int", model=False)},
       inputs=["objects", HOME],
       description="Go to the nearest seed in sight and grasp it; done when holding it, fails if none is in sight.")
def pick_up(i: int, ctx: SkillContext, q: Params, ob: ObjectsView, home: wp.array2d(dtype=float)):
    p = ctx.pos[i]
    out = wp.vec3(0.0, 0.0, 0.0)
    st = RUNNING
    if ob.n > 0 and ob.held[i] >= 0:
        return out, DONE
    o = best_object(i, p, ob, home, q.sense, q.max_holders, q.prefer_held, q.min_home, q.kind)
    if o < 0:
        st = FAILED
    else:
        pt, n, sd = closest_on_body(p, ob.shape[o], ob.pos[o], ob.angle[o], ob.size[o])
        gap = sd - ob.radius[i]
        if gap <= ob.reach:
            ob.held[i] = o
            ob.grip[i] = rotate(-ob.angle[o], p - ob.pos[o])
            st = DONE
        else:
            out = q.speed * wp.min(1.0, gap / 0.5 + 0.1) * safe_normalize(pt - p, ctx.heading[i])
    return out, st


@wp.func
def drive_to(est: wp.vec3, target: wp.vec3, speed: float, tolerance: float):
    to = target - est
    d = wp.length(to)
    if d < tolerance:
        return wp.vec3(0.0, 0.0, 0.0), DONE
    return speed * wp.min(d, 1.0) * to / d, RUNNING


@skill(name="carry_home",
       params={"speed": Param(0.0, _INF, "0.5*max_speed", kind="speed"), "tolerance": Param(0.05, _INF, 1.0)},
       inputs=["objects", HOME],
       description="Carry the seed you hold home (by your home vector); done within `tolerance` of home, fails if you hold nothing.")
def carry_home(i: int, ctx: SkillContext, q: Params, ob: ObjectsView, home: wp.array2d(dtype=float)):
    if ob.n == 0 or ob.held[i] < 0:
        return wp.vec3(0.0, 0.0, 0.0), FAILED
    return drive_to(home_vec(home, i), wp.vec3(0.0, 0.0, 0.0), q.speed, q.tolerance)


@skill(name="go_home",
       params={"speed": Param(0.0, _INF, "0.8*max_speed", kind="speed"), "tolerance": Param(0.05, _INF, 1.0)},
       inputs=[HOME], description="Drive home by your home vector; done within `tolerance` of home.")
def go_home(i: int, ctx: SkillContext, q: Params, home: wp.array2d(dtype=float)):
    return drive_to(home_vec(home, i), wp.vec3(0.0, 0.0, 0.0), q.speed, q.tolerance)


@skill(name="go_to_site",
       params={"x": Param("-half_size", "half_size", None), "y": Param("-half_size", "half_size", None),
               "speed": Param(0.0, _INF, "0.8*max_speed", kind="speed"), "tolerance": Param(0.05, _INF, 0.5)},
       inputs=[HOME],
       description="Drive to (x, y) relative to home (your home-vector frame, e.g. where you found seeds); done within `tolerance`.")
def go_to_site(i: int, ctx: SkillContext, q: Params, home: wp.array2d(dtype=float)):
    return drive_to(home_vec(home, i), wp.vec3(q.x, q.y, 0.0), q.speed, q.tolerance)


composite("bring_home", [Step("carry_home", {"tolerance": "$tolerance"}), Step("release")],
          params={"tolerance": Param(0.05, _INF, 1.0)},
          description="Carry the seed you hold home and drop it there.")


# ---- conditions of skill blocks (murmind.conditions) -----------------------------------------------
from murmind.conditions import predicate  # noqa: E402


@predicate(name="carrying", inputs=["objects"], description="You hold an object (a seed).")
def carrying(i: int, ctx: SkillContext, ob: ObjectsView):
    return ob.n > 0 and ob.held[i] >= 0


@predicate(name="seed_in_sight", params={"sense": Param(0.0, _INF, 1.0)}, inputs=["objects", HOME],
           description="A free seed is within `sense` meters.")
def seed_in_sight(i: int, ctx: SkillContext, q: Params, ob: ObjectsView, home: wp.array2d(dtype=float)):
    return best_object(i, ctx.pos[i], ob, home, q.sense, 1, 0.0, 0.0, -1) >= 0


@predicate(name="at_home", params={"tolerance": Param(0.0, _INF, 1.0)}, inputs=[HOME],
           description="You are within `tolerance` meters of home (by your home vector).")
def at_home(i: int, ctx: SkillContext, q: Params, home: wp.array2d(dtype=float)):
    return wp.length(home_vec(home, i)) < q.tolerance


# ---- categories (murmind.skilllearn.phases): reactions to the surroundings ---------------------------
from murmind.skilllearn.phases import tag  # noqa: E402

tag("environment", conditions=["seed_in_sight", "at_home"])
