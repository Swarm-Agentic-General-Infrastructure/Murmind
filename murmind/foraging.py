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

Skills that use the robots in sight (a Neighbors sensor named "neighbors" with holding=True,
murmind.sensors.neighbors: neighbors the robot sees, and whether each visibly carries something):

    back_trail       walk back along the trail of the nearest neighbor that carries something: toward
                     the point `behind` meters behind it, against its heading (a returning forager
                     came from there); the point is kept when the carrier leaves sight. Done there
                     or when a free object comes into sight, fails if no carrier was seen
    follow_neighbor  walk `gap` meters behind the nearest neighbor that carries (carrying=1) or does
                     not carry (0) or either (-1), optionally only one heading away from home; done
                     when a free object comes into sight, fails if no such neighbor is in sight
    disperse         walk away from the neighbors within `radius` (filtered as above); done when none is left

Positions in the home frame are the robot's own estimates (sensor "home", output "pos"), so a
remembered site is where the robot believes it was, with its odometry error. Objects that the
robot estimates to lie within `min_home` of home are ignored (e.g. seeds already in the nest).
Importing this module registers the skills; the world needs the home sensor for all but explore and
disperse, and the neighbors sensor for the last three.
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
for _k, _d in (("trail_x", "x"), ("trail_y", "y")):
    registry.register("attribute", _k, AttributeSpec(_k, wp.float32, 0.0, record=False,
                                                     description=f"back_trail: {_d} of the point it walks to (home frame) [m]"))
registry.register("attribute", "trail_on", AttributeSpec("trail_on", wp.float32, 0.0, record=False,
                                                         description="back_trail: 1 while it has a point to walk to"))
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

# ---- skills that use the robots in sight ----------------------------------------------------------
NBR = ["sensor:neighbors.ids", "sensor:neighbors.count", "sensor:neighbors.valid", "sensor:neighbors.holding"]
_SIGHT = {"sense": Param(0.0, _INF, 1.0, model=False), "max_holders": Param(1, 64, 1, kind="int", model=False),
          "min_home": Param(0.0, _INF, 0.0, model=False), "kind": Param(-1, 1 << 20, -1, kind="int", model=False)}
_WHO = {"carrying": Param(-1, 1, -1, kind="int", doc="1: neighbors that carry something, 0: that carry nothing, -1: any")}


@wp.func
def seen_neighbor(i: int, ctx: SkillContext, ids: wp.array2d(dtype=int), count: wp.array(dtype=int),
                  valid: wp.array(dtype=int), holding: wp.array2d(dtype=int), carrying: int, outbound: int, est: wp.vec3):
    """The nearest neighbor in sight that carries something (carrying 1), nothing (0) or either (-1), and with
    outbound 1 only one heading away from home (est: own position in the home frame). -1 if none."""
    if valid[i] == 0:
        return int(-1)
    for m in range(count[i]):
        j = ids[i, m]
        if j >= 0:
            c = int(0)
            if holding[i, m] >= 0:
                c = 1
            ok = carrying < 0 or c == carrying
            if ok and outbound != 0:
                ok = wp.dot(ctx.heading[j], est + ctx.pos[j] - ctx.pos[i]) > 0.0
            if ok:
                return j
    return int(-1)


@skill(name="back_trail",
       params={"speed": Param(0.0, _INF, "0.8*max_speed", kind="speed"),
               "behind": Param(0.0, _INF, 4.0, doc="meters behind the carrier, against its heading"),
               "tolerance": Param(0.05, _INF, 0.5), **_SIGHT},
       inputs=["objects", HOME, *NBR, "attr:trail_x", "attr:trail_y", "attr:trail_on"],
       description="Walk back along the trail of the nearest robot in sight that carries a seed, to the point `behind` "
                   "meters behind it (where it came from); done there or when a free seed comes into sight, fails if no "
                   "carrier was seen.")
def back_trail(i: int, ctx: SkillContext, q: Params, ob: ObjectsView, home: wp.array2d(dtype=float),
               ids: wp.array2d(dtype=int), count: wp.array(dtype=int), valid: wp.array(dtype=int),
               holding: wp.array2d(dtype=int), tx: wp.array(dtype=float), ty: wp.array(dtype=float),
               ton: wp.array(dtype=float)):
    p = ctx.pos[i]
    zero = wp.vec3(0.0, 0.0, 0.0)
    if best_object(i, p, ob, home, q.sense, q.max_holders, 0.0, q.min_home, q.kind) >= 0:
        ton[i] = 0.0
        return zero, DONE
    est = home_vec(home, i)
    j = seen_neighbor(i, ctx, ids, count, valid, holding, 1, 0, est)
    if j >= 0:
        w = ctx.pos[j] - q.behind * ctx.heading[j]  # the point in the world, kept inside the walls
        lim = ctx.half_size - 0.5
        w = wp.vec3(wp.clamp(w[0], -lim, lim), wp.clamp(w[1], -lim, lim), 0.0)
        t = est + w - p
        tx[i] = t[0]
        ty[i] = t[1]
        ton[i] = 1.0
    if ton[i] == 0.0:
        return zero, FAILED
    v, st = drive_to(est, wp.vec3(tx[i], ty[i], 0.0), q.speed, q.tolerance)
    if st == DONE:
        ton[i] = 0.0
    return v, st


@skill(name="follow_neighbor",
       params={"speed": Param(0.0, _INF, "0.8*max_speed", kind="speed"), "gap": Param(0.3, _INF, 1.0, doc="meters behind it"),
               **_WHO, "outbound": Param(0, 1, 0, kind="int", doc="1: only neighbors heading away from home"), **_SIGHT},
       inputs=["objects", HOME, *NBR],
       description="Walk `gap` meters behind the nearest robot in sight that matches `carrying` (and `outbound`); done "
                   "when a free seed comes into sight, fails if no such robot is in sight.")
def follow_neighbor(i: int, ctx: SkillContext, q: Params, ob: ObjectsView, home: wp.array2d(dtype=float),
                    ids: wp.array2d(dtype=int), count: wp.array(dtype=int), valid: wp.array(dtype=int),
                    holding: wp.array2d(dtype=int)):
    p = ctx.pos[i]
    zero = wp.vec3(0.0, 0.0, 0.0)
    if best_object(i, p, ob, home, q.sense, q.max_holders, 0.0, q.min_home, q.kind) >= 0:
        return zero, DONE
    j = seen_neighbor(i, ctx, ids, count, valid, holding, q.carrying, q.outbound, home_vec(home, i))
    if j < 0:
        return zero, FAILED
    hj = ctx.heading[j]
    to = ctx.pos[j] - q.gap * hj - p
    d = wp.length(to)
    if d < 0.05:
        return q.speed * hj, RUNNING
    return q.speed * wp.min(d, 1.0) * to / d, RUNNING


@skill(name="disperse",
       params={"speed": Param(0.0, _INF, "0.8*max_speed", kind="speed"), "radius": Param(0.1, _INF, 2.0), **_WHO},
       inputs=[*NBR],
       description="Walk away from the robots in sight within `radius` that match `carrying`; done when none is left.")
def disperse(i: int, ctx: SkillContext, q: Params, ids: wp.array2d(dtype=int), count: wp.array(dtype=int),
             valid: wp.array(dtype=int), holding: wp.array2d(dtype=int)):
    p = ctx.pos[i]
    f = wp.vec3(0.0, 0.0, 0.0)
    c = int(0)
    if valid[i] != 0:
        for m in range(count[i]):
            j = ids[i, m]
            h = int(0)
            if holding[i, m] >= 0:
                h = 1
            if j >= 0 and (q.carrying < 0 or h == q.carrying):
                e = ctx.pos[j] - p
                d = wp.length(e)
                if d < q.radius:
                    c += 1
                    if d > 1.0e-6:
                        f = f - e / d * (q.radius - d) / q.radius
    if c == 0:
        return wp.vec3(0.0, 0.0, 0.0), DONE
    f = f + wall_push(p, ctx.half_size, 1.0)
    return q.speed * safe_normalize(f, ctx.heading[i]), RUNNING


tag("social", skills=["back_trail", "follow_neighbor", "disperse"])
