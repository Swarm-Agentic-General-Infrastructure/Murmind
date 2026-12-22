"""Manipulation skills (design 4.2): grasp, release, push, carry_to and carry_with, written as plugins.

They read the objects through the skill input "objects" (murmind.objects.ObjectsView) and are
registered when this module is imported, which World.add_objects does, so models are offered
them only in worlds with objects. A model names an object by a local handle ("object:k", from
what its sensors report, see murmind.cognition.localize), never by a global id; the kernel gets
the object's index and fails when the object is out of sight or gone.

Status: grasp is done once the agent holds the object; release is done at once; push is done
when the object's center is within `tolerance` of the goal; carry_to is done when the held
object is there; carry_with is done when the partner lets go. A skill on an object fails when
the object is removed, out of sight (farther than `max_range` from the agent), or, for the
carrying skills, when the agent holds nothing.
"""

from __future__ import annotations

import warp as wp

from murmind.objects import ObjectsView, closest_on_body, empty_view, rotate
from murmind.skillkit import DONE, FAILED, RUNNING, Param, Params, SkillContext, Step, composite, register_input, \
    safe_normalize, skill

_INF = float("inf")

register_input("objects", ObjectsView,
               lambda world, _arg: world.objects.view if world.objects is not None else empty_view(world),
               "the world's objects and the agents' grips (murmind.objects)")

_TARGET = Param(kind="object", doc="an object handle you see, e.g. 'object:0'")


@wp.func
def object_in_sight(i: int, o: int, p: wp.vec3, ob: ObjectsView, max_range: float):
    """1 if object o exists and its surface is within max_range of agent i."""
    if o < 0 or o >= ob.n:
        return 0
    if ob.alive[o] == 0:
        return 0
    if wp.length(ob.pos[o] - p) - ob.bound[o] > max_range:
        return 0
    return 1


@skill(name="grasp", params={"target": _TARGET, "speed": Param(0.0, _INF, "0.5*max_speed", kind="speed"),
                             "max_range": Param(0.0, _INF, 3.0, model=False)},
       inputs=["objects"], description="Go to a visible object and grasp it; done when holding it, fails when it is out of sight.")
def grasp(i: int, ctx: SkillContext, q: Params, ob: ObjectsView):
    p = ctx.pos[i]
    o = q.target
    out = wp.vec3(0.0, 0.0, 0.0)
    st = RUNNING
    if object_in_sight(i, o, p, ob, q.max_range) == 0:
        st = FAILED
    elif ob.held[i] == o:
        st = DONE
    else:
        pt, n, sd = closest_on_body(p, ob.shape[o], ob.pos[o], ob.angle[o], ob.size[o])
        gap = sd - ob.radius[i]
        if gap <= ob.reach:
            ob.held[i] = o
            ob.grip[i] = rotate(-ob.angle[o], p - ob.pos[o])
            st = DONE
        else:
            to = pt - p
            out = q.speed * wp.min(1.0, gap / 0.5 + 0.1) * safe_normalize(to, ctx.heading[i])
    return out, st


@skill(name="release", inputs=["objects"], description="Let go of the object you hold.")
def release(i: int, ctx: SkillContext, ob: ObjectsView):
    if ob.n > 0:
        ob.held[i] = -1
    return wp.vec3(0.0, 0.0, 0.0), DONE


@skill(name="push", params={"target": _TARGET, "x": Param("-half_size", "half_size", None),
                            "y": Param("-half_size", "half_size", None),
                            "speed": Param(0.0, _INF, "0.5*max_speed", kind="speed"), "tolerance": Param(0.05, _INF, 0.5),
                            "max_range": Param(0.0, _INF, 3.0, model=False)},
       inputs=["objects"],
       description="Push a visible object toward (x, y) by going behind it; done when it is within `tolerance`.")
def push(i: int, ctx: SkillContext, q: Params, ob: ObjectsView):
    p = ctx.pos[i]
    o = q.target
    out = wp.vec3(0.0, 0.0, 0.0)
    st = RUNNING
    if object_in_sight(i, o, p, ob, q.max_range) == 0:
        st = FAILED
    else:
        c = ob.pos[o]
        to = wp.vec3(q.x - c[0], q.y - c[1], 0.0)
        dg = wp.length(to)
        if dg < q.tolerance:
            st = DONE
        else:
            u = to / dg
            side = wp.vec3(-u[1], u[0], 0.0)
            rel = p - c
            along = wp.dot(rel, u)
            lat = wp.dot(rel, side)
            clear = ob.bound[o] + ob.radius[i]
            if along < 0.0 and wp.abs(lat) < 0.6 * ob.bound[o]:
                # behind the object: drive through its center toward the goal
                out = q.speed * safe_normalize(safe_normalize(c - p, u) + u, u)
            else:
                # get behind it, around its side
                way = c - u * (clear + 0.1)
                if along > -0.5 * clear:
                    s = 1.0
                    if lat < 0.0:
                        s = -1.0
                    way = c + side * (s * (clear + 0.3)) - u * (0.5 * clear)
                out = q.speed * safe_normalize(way - p, u)
    return out, st


@skill(name="carry_to", params={"x": Param("-half_size", "half_size", None), "y": Param("-half_size", "half_size", None),
                                "speed": Param(0.0, _INF, "0.5*max_speed", kind="speed"),
                                "tolerance": Param(0.05, _INF, 0.5)},
       inputs=["objects"],
       description="Carry the object you hold toward (x, y); done when it is within `tolerance`, fails if you hold nothing.")
def carry_to(i: int, ctx: SkillContext, q: Params, ob: ObjectsView):
    out = wp.vec3(0.0, 0.0, 0.0)
    st = RUNNING
    o = int(-1)
    if ob.n > 0:
        o = ob.held[i]
    if o < 0:
        st = FAILED
    else:
        c = ob.pos[o]
        to = wp.vec3(q.x - c[0], q.y - c[1], 0.0)
        d = wp.length(to)
        if d < q.tolerance:
            st = DONE
        else:
            out = q.speed * wp.min(d, 1.0) * to / d
    return out, st


@skill(name="carry_with", params={"partner": Param(kind="neighbor", doc="a neighbor holding the same object"),
                                  "speed": Param(0.0, _INF, "0.5*max_speed", kind="speed")},
       inputs=["neighbors", "objects"],
       description="Help a neighbor carry the object you both hold: pull where it heads; done when it lets go.")
def carry_with(i: int, ctx: SkillContext, q: Params, ob: ObjectsView):
    out = wp.vec3(0.0, 0.0, 0.0)
    st = RUNNING
    o = int(-1)
    if ob.n > 0:
        o = ob.held[i]
    j = q.partner
    seen = int(0)
    base = i * ctx.capacity
    for m in range(ctx.nbr_count[i]):
        if ctx.nbr[base + m] == j:
            seen = 1
    if o < 0 or seen == 0:
        st = FAILED
    elif ob.held[j] != o:
        st = DONE
    else:
        out = q.speed * ctx.heading[j]
    return out, st


composite("deliver", [Step("carry_to", {"x": "$x", "y": "$y", "tolerance": "$tolerance"}), Step("release")],
          params={"x": Param("-half_size", "half_size", None), "y": Param("-half_size", "half_size", None),
                  "tolerance": Param(0.05, _INF, 0.5)},
          description="Carry the object you hold to (x, y) and let go of it there.")
