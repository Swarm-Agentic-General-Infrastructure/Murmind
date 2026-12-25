"""Objects: passive bodies that agents push, grasp and carry (manipulation skills, design 4.2).

Objects are a second kind of body next to the agents: discs or oriented boxes with their own
mass, ground friction and type, stored per object on the GPU (structure of arrays, like the
agents). They are added and removed during a run:

    ids = world.add_objects(pos, shape="box", size=(0.4, 0.25), mass=3.0, friction=0.5)
    world.objects.state()        # positions, angles, holders, ... (observer side)
    world.remove_objects(ids[:2])

Physics (2.5D, penalty contacts with the world's k_contact and c_contact, every physics tick):
contacts agent-object, object-object, object-wall and object-obstacle box, found through a hash
grid over the living objects and the world's agent grid. A box collides through its corners (corner of
one body inside the other) and through its closest point to a disc. The ground acts on an
object by Coulomb friction (static below `v_static`, force `friction * mass * gravity`, and a
torque from the same force at the radius of gyration) plus viscous `damping`. An agent pushes
with its drive force, at most `mass * k_drive * speed` when it stalls, so an object whose static
friction exceeds that needs several agents.

Grasping: an agent holds at most one object, by a stiff damped spring (`k_grip`, `c_grip`) from
its center to the point of the object where it grasped (kept in the object's frame), so several
holders carry one object together and its rotation follows their forces. A grip lets go when it
is stretched beyond `break_dist`, or when the object is removed or the agent dies. Where a grip would be too stiff
for the time step (a light object, a grasp point far from its center, several holders) its spring and damping are
scaled down together, by the effective mass at the grasp point, so that stepping it stays stable. Every force
between an agent and an object is computed twice, once by each side, from the same state with
the same function, so the results are reproducible (no atomics) and the forces equal and opposite.

All of this runs only when the world has objects; a world without objects runs the same kernels
as before and gives the same results. Skills reach the objects through the input "objects" (an
ObjectsView); the built-in manipulation skills are grasp, release, push, carry_to and carry_with.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from types import SimpleNamespace

import numpy as np
import warp as wp

from murmind import registry
from murmind.grid import Grid, GridView, grid_bucket, grid_coord, grid_end
from murmind.sensors.contact import touch

DISC = 0
BOX = 1
PRIMITIVES = {"disc": DISC, "box": BOX}


@dataclass
class ObjectShape:
    """A named object shape for world.add_objects(shape=name), registered under the kind "object_shape" of
    murmind.registry. Contacts, grasping and sensing know two geometries, the disc and the oriented box
    (`primitive`); a shape gives the size of that primitive from its own options (`size`, called as
    size(radius, size, **shape_args) -> (k, 2) half extents, (r, r) for a disc) and may give its own moment of inertia
    (`inertia(mass, half_extents) -> (k,)`, e.g. for a hollow body). Other contact geometries need a change in
    this module."""

    name: str
    primitive: str = "disc"
    size: Callable | None = None
    inertia: Callable | None = None
    description: str = ""


for _s in (ObjectShape("disc", "disc", description="a solid disc of `radius`"),
           ObjectShape("box", "box", description="a solid oriented box of half extents `size`")):
    registry.register("object_shape", _s.name, _s, description=_s.description)
SHAPES = registry.view("object_shape")  # name -> ObjectShape


@dataclass
class ObjectConfig:
    capacity: int = 64  # object slots allocated at first; doubles when full (the captured graph is redone)
    gravity: float = 9.81
    k_grip: float = 2000.0  # grip spring [N/m]
    c_grip: float = 60.0  # grip damping [N s/m]
    reach: float = 0.1  # largest gap between an agent's body and an object's surface for a grasp [m]
    break_dist: float = 0.2  # a grip lets go when stretched this far [m]
    v_static: float = 0.01  # below this speed [m/s] (or a tenth of it in rad/s) static friction can hold an object
    sense_cell: float = 1.0  # [m] cell of the coarser object grid for range queries (ObjectsView.sense_grid)


@wp.struct
class ObjectsView:
    """What skills and sensors see of the objects (input "objects"). Per object: arrays of length `n`
    (the capacity); per agent: `held` (object index or -1) and `grip` (grasp point in the object's frame)."""

    pos: wp.array(dtype=wp.vec3)
    vel: wp.array(dtype=wp.vec3)
    angle: wp.array(dtype=float)
    omega: wp.array(dtype=float)
    shape: wp.array(dtype=int)
    size: wp.array(dtype=wp.vec2)  # disc: (radius, radius); box: half extents
    bound: wp.array(dtype=float)  # radius of the smallest disc around the object
    alive: wp.array(dtype=int)
    type_id: wp.array(dtype=int)
    held_count: wp.array(dtype=int)  # agents holding it (updated every physics tick)
    held: wp.array(dtype=int)
    grip: wp.array(dtype=wp.vec3)
    radius: wp.array(dtype=float)  # agents' body radius
    grid: GridView
    sense_grid: GridView  # the same objects in cells of at least ObjectConfig.sense_cell, rebuilt at the start of
    # every skill period: for queries over a range of a meter or more whose result does not depend on the order in
    # which they visit the objects (the nearest, the k nearest with ties by index, the first hit of a ray)
    n: int
    max_bound: float
    reach: float


# ---- geometry ---------------------------------------------------------------------------------
@wp.func
def rotate(a: float, v: wp.vec3):
    c = wp.cos(a)
    s = wp.sin(a)
    return wp.vec3(c * v[0] - s * v[1], s * v[0] + c * v[1], 0.0)


@wp.func
def cross2(r: wp.vec3, f: wp.vec3):
    return r[0] * f[1] - r[1] * f[0]


@wp.func
def sgn(x: float):
    if x < 0.0:
        return -1.0
    return 1.0


@wp.func
def corner_sign(c: int, axis: int):
    """+1 or -1: the side of corner c (0..3) of a box along an axis."""
    b = c % 2
    if axis == 1:
        b = c // 2
    return float(1 - 2 * b)


@wp.func
def point_velocity(v: wp.vec3, w: float, r: wp.vec3):
    return wp.vec3(v[0] - w * r[1], v[1] + w * r[0], 0.0)


@wp.func
def closest_on_body(q: wp.vec3, shape: int, p: wp.vec3, ang: float, size: wp.vec2):
    """Closest surface point of a body to q, the outward normal there and the signed distance of q
    (negative inside), as (point, normal, distance)."""
    if shape == 0:
        d = q - p
        dist = wp.length(d)
        n = wp.vec3(1.0, 0.0, 0.0)
        if dist > 1.0e-9:
            n = d / dist
        return p + n * size[0], n, dist - size[0]
    l = rotate(-ang, q - p)
    hx = size[0]
    hy = size[1]
    cx = wp.clamp(l[0], -hx, hx)
    cy = wp.clamp(l[1], -hy, hy)
    dx = l[0] - cx
    dy = l[1] - cy
    out = wp.sqrt(dx * dx + dy * dy)
    if out > 1.0e-9:
        n = rotate(ang, wp.vec3(dx / out, dy / out, 0.0))
        return p + rotate(ang, wp.vec3(cx, cy, 0.0)), n, out
    # inside: leave through the nearest face
    ex = hx - wp.abs(l[0])
    ey = hy - wp.abs(l[1])
    nl = wp.vec3(0.0, sgn(l[1]), 0.0)
    pl = wp.vec3(l[0], sgn(l[1]) * hy, 0.0)
    pen = ey
    if ex < ey:
        nl = wp.vec3(sgn(l[0]), 0.0, 0.0)
        pl = wp.vec3(sgn(l[0]) * hx, l[1], 0.0)
        pen = ex
    return p + rotate(ang, pl), rotate(ang, nl), -pen


@wp.func
def body_bound(shape: int, size: wp.vec2):
    if shape == 0:
        return size[0]
    return wp.sqrt(size[0] * size[0] + size[1] * size[1])


@wp.func
def disc_on_body(c: wp.vec3, vc: wp.vec3, r: float, shape: int, p: wp.vec3, v: wp.vec3, w: float, ang: float,
                 size: wp.vec2, k: float, damp: float):
    """Contact force on a disc (center c, velocity vc, radius r) from a body, and the contact point."""
    pt, n, sd = closest_on_body(c, shape, p, ang, size)
    pen = r - sd
    f = wp.vec3(0.0, 0.0, 0.0)
    if pen > 0.0:
        fn = k * pen - damp * wp.dot(vc - point_velocity(v, w, pt - p), n)
        if fn > 0.0:
            f = n * fn
    return f, pt


@wp.func
def corners_in(pa: wp.vec3, va: wp.vec3, wa: float, anga: float, sa: wp.vec2,
               shapeb: int, pb: wp.vec3, vb: wp.vec3, wb: float, angb: float, sb: wp.vec2, k: float, damp: float):
    """Force (xy) and torque (z) on box a from its corners inside body b."""
    out = wp.vec3(0.0, 0.0, 0.0)
    for c in range(4):
        r = rotate(anga, wp.vec3(corner_sign(c, 0) * sa[0], corner_sign(c, 1) * sa[1], 0.0))
        q = pa + r
        pt, n, sd = closest_on_body(q, shapeb, pb, angb, sb)
        if sd < 0.0:
            fn = -k * sd - damp * wp.dot(point_velocity(va, wa, r) - point_velocity(vb, wb, q - pb), n)
            if fn > 0.0:
                out = out + wp.vec3(n[0] * fn, n[1] * fn, cross2(r, n * fn))
    return out


@wp.func
def pair_force(pa: wp.vec3, va: wp.vec3, wa: float, anga: float, shapea: int, sa: wp.vec2,
               pb: wp.vec3, vb: wp.vec3, wb: float, angb: float, shapeb: int, sb: wp.vec2, k: float, damp: float):
    """Contact of body a with body b: force on a (xy) and torque on a (z). Discs have size (r, r), boxes their half
    extents. Swapping a and b gives the opposite force, computed the same way."""
    out = wp.vec3(0.0, 0.0, 0.0)
    d = pb - pa
    reach = body_bound(shapea, sa) + body_bound(shapeb, sb)
    if d[0] * d[0] + d[1] * d[1] >= reach * reach:
        return out
    if shapea == 0:
        f, pt = disc_on_body(pa, va, sa[0], shapeb, pb, vb, wb, angb, sb, k, damp)
        out = wp.vec3(f[0], f[1], 0.0)
    elif shapeb == 0:
        f, pt = disc_on_body(pb, vb, sb[0], shapea, pa, va, wa, anga, sa, k, damp)
        out = wp.vec3(-f[0], -f[1], cross2(pt - pa, -f))
    else:
        out = corners_in(pa, va, wa, anga, sa, shapeb, pb, vb, wb, angb, sb, k, damp)
        # b's corners inside a: minus b's force, with its lever about a's center
        for c in range(4):
            r = rotate(angb, wp.vec3(corner_sign(c, 0) * sb[0], corner_sign(c, 1) * sb[1], 0.0))
            q = pb + r
            pt, n, sd = closest_on_body(q, shapea, pa, anga, sa)
            if sd < 0.0:
                fn = -k * sd - damp * wp.dot(point_velocity(vb, wb, r) - point_velocity(va, wa, q - pa), n)
                if fn > 0.0:
                    out = out + wp.vec3(-n[0] * fn, -n[1] * fn, cross2(q - pa, -n * fn))
    return out


GRIP_BOUND = wp.constant(2.0)  # largest h * (k dt^2 + 2 c dt) / m_eff of a grip (explicit stepping is stable below 4)


@wp.func
def grip_force(pa: wp.vec3, va: wp.vec3, ma: float, po: wp.vec3, vo: wp.vec3, ang: float, w: float, anchor: wp.vec3,
               mo: float, io: float, fixed: int, holders: int, k: float, damp: float, dt: float):
    """Spring force on a holding agent toward its grasp point (anchor in the object's frame); returns (force, lever).
    The gains are lowered where the step would make the spring unstable: for a light object held far from its
    center, whose effective mass at the grasp point (agent, object and its rotation) is small."""
    r = rotate(ang, anchor)
    inv_m = 1.0 / ma
    if fixed == 0:
        inv_m = inv_m + 1.0 / mo + wp.dot(r, r) / io
    g = wp.max(1.0, float(wp.max(holders, 1)) * (k * dt + 2.0 * damp) * dt * inv_m / GRIP_BOUND)
    d = po + r - pa
    f = (k / g) * d + (damp / g) * (point_velocity(vo, w, r) - va)
    return wp.vec3(f[0], f[1], 0.0), r


# ---- kernels ----------------------------------------------------------------------------------
@wp.func
def _contact_cells(p: wp.vec3, ri: float, ob: ObjectsView):
    """The object-grid cells an agent at p of radius ri may touch: (x0, y0, nx, ny), visited row by row."""
    g = ob.grid
    rq = ri + ob.max_bound + TOUCH_MARGIN  # objects beyond ri + max_bound add exactly zero force
    x0 = grid_coord((p[0] - rq) * g.inv)
    x1 = grid_end(x0, grid_coord((p[0] + rq) * g.inv), g.dim)
    y0 = grid_coord((p[1] - rq) * g.inv)
    y1 = grid_end(y0, grid_coord((p[1] + rq) * g.inv), g.dim)
    return wp.vec4i(x0, y0, x1 - x0 + 1, y1 - y0 + 1)


@wp.func
def _contact(i: int, p: wp.vec3, v: wp.vec3, ri: float, j: int, ob: ObjectsView, k_contact: float, c_contact: float,
             touched: wp.array(dtype=int)):
    """Contact force on agent i from object j (alive); marks j touched when the agent may be in contact with it."""
    pj = ob.pos[j]
    dj = pj - p
    tr = ri + body_bound(ob.shape[j], ob.size[j]) + TOUCH_MARGIN
    if dj[0] * dj[0] + dj[1] * dj[1] < tr * tr:
        touched[j] = 1
    c = pair_force(p, v, 0.0, 0.0, 0, wp.vec2(ri, ri), pj, ob.vel[j], ob.omega[j], ob.angle[j], ob.shape[j], ob.size[j],
                   k_contact, c_contact)
    return wp.vec3(c[0], c[1], 0.0)


@wp.func
def _add_contact(f: wp.vec3, fc: wp.vec3, i: int, n_sectors: int, heading: wp.array(dtype=wp.vec3),
                 touch_acc: wp.array(dtype=float)):
    if n_sectors > 0:
        fl = wp.length(fc)
        if fl > 0.0:
            touch(touch_acc, i, n_sectors, heading[i], fc / fl, fl)
    return f + fc


@wp.func
def _object_contacts(i: int, p: wp.vec3, v: wp.vec3, ri: float, ob: ObjectsView, k_contact: float, c_contact: float,
                     heading: wp.array(dtype=wp.vec3), touch_acc: wp.array(dtype=float), n_sectors: int,
                     touched: wp.array(dtype=int)):
    """Sum of the contact forces of the objects on agent i, in the grid's order."""
    f = wp.vec3(0.0, 0.0, 0.0)
    g = ob.grid
    b = _contact_cells(p, ri, ob)
    for cy in range(b[1], b[1] + b[3]):
        for cx in range(b[0], b[0] + b[2]):
            bk = grid_bucket(cx, cy, g.dim)
            for s in range(g.starts[bk], g.ends[bk]):
                j = g.ids[s]
                if ob.alive[j] != 0:
                    f = _add_contact(f, _contact(i, p, v, ri, j, ob, k_contact, c_contact, touched), i, n_sectors,
                                     heading, touch_acc)
    return f


@wp.func
def _grip_part(i: int, p: wp.vec3, v: wp.vec3, amass: wp.array(dtype=float), f: wp.vec3, ob: ObjectsView,
               omass: wp.array(dtype=float), inertia: wp.array(dtype=float), fixed: wp.array(dtype=int), k_grip: float,
               c_grip: float, break_dist: float, dt: float, touched: wp.array(dtype=int)):
    """f plus the pull of agent i's grip; lets go of a dead object or one stretched beyond break_dist."""
    o = ob.held[i]
    if o >= 0:
        if ob.alive[o] == 0:
            ob.held[i] = -1
        else:
            fg, r = grip_force(p, v, amass[i], ob.pos[o], ob.vel[o], ob.angle[o], ob.omega[o], ob.grip[i], omass[o],
                               inertia[o], fixed[o], ob.held_count[o], k_grip, c_grip, dt)
            if wp.length(ob.pos[o] + r - p) > break_dist:
                ob.held[i] = -1
            else:
                f = f + fg
                touched[o] = 1
    return f


@wp.kernel
def agent_object_forces(agrid: GridView, pos: wp.array(dtype=wp.vec3), vel: wp.array(dtype=wp.vec3),
                        radius: wp.array(dtype=float), amass: wp.array(dtype=float), alive: wp.array(dtype=int),
                        force: wp.array(dtype=wp.vec3), ob: ObjectsView, omass: wp.array(dtype=float),
                        inertia: wp.array(dtype=float), fixed: wp.array(dtype=int), k_contact: float, c_contact: float,
                        k_grip: float, c_grip: float, break_dist: float, dt: float, heading: wp.array(dtype=wp.vec3),
                        touch_acc: wp.array(dtype=float), n_sectors: int, touched: wp.array(dtype=int)):
    """Adds to each agent's force its contacts with objects and the pull of its grip. Marks in `touched` the objects
    it may be in contact with (centers within the sum of the bounding radii plus TOUCH_MARGIN) and the one it holds:
    the agents can push or pull only these, so object_agent_part skips the others."""
    i = wp.tid()
    if alive[i] == 0:
        ob.held[i] = -1
        return
    p = pos[i]
    v = vel[i]
    f = _object_contacts(i, p, v, radius[i], ob, k_contact, c_contact, heading, touch_acc, n_sectors, touched)
    f = _grip_part(i, p, v, amass, f, ob, omass, inertia, fixed, k_grip, c_grip, break_dist, dt, touched)
    force[i] = force[i] + f


AGENT_LANES = wp.constant(8)  # threads per agent searching the objects around it (agent_object_lanes)
LANE_SLOTS = wp.constant(4)  # nonzero contacts a lane keeps; more and the agent sums them itself
_lane_ints = wp.types.vector(length=8, dtype=int)  # one counter per lane
SEARCH_LANES: bool | None = None  # default of Objects.lanes (None: on CUDA devices)


@wp.kernel
def agent_object_lanes(pos: wp.array(dtype=wp.vec3), vel: wp.array(dtype=wp.vec3), radius: wp.array(dtype=float),
                       alive: wp.array(dtype=int), ob: ObjectsView, k_contact: float, c_contact: float,
                       touched: wp.array(dtype=int), lane_f: wp.array(dtype=wp.vec3), lane_cell: wp.array(dtype=int),
                       lane_count: wp.array(dtype=int)):
    """The search of agent_object_forces spread over AGENT_LANES threads per agent, each over every AGENT_LANES-th
    cell: a lane keeps its nonzero contact forces with the cell they came from, in visiting order. Adding a zero
    changes no sum (a sum that starts at +0 never becomes -0), so agent_object_sum, which adds the kept forces in
    the order of the cells, gives the same bits as agent_object_forces."""
    tid = wp.tid()
    i = tid // AGENT_LANES
    lane = tid - i * AGENT_LANES
    cnt = int(0)
    if alive[i] != 0:
        p = pos[i]
        v = vel[i]
        ri = radius[i]
        g = ob.grid
        b = _contact_cells(p, ri, ob)
        for c in range(lane, b[2] * b[3], AGENT_LANES):
            cy = b[1] + c // b[2]
            cx = b[0] + c - (c // b[2]) * b[2]
            bk = grid_bucket(cx, cy, g.dim)
            for s in range(g.starts[bk], g.ends[bk]):
                j = g.ids[s]
                if ob.alive[j] != 0:
                    fc = _contact(i, p, v, ri, j, ob, k_contact, c_contact, touched)
                    if fc[0] != 0.0 or fc[1] != 0.0:
                        if cnt < LANE_SLOTS:
                            lane_f[tid * LANE_SLOTS + cnt] = fc
                            lane_cell[tid * LANE_SLOTS + cnt] = c
                        cnt += 1
    lane_count[tid] = cnt


@wp.kernel
def agent_object_sum(pos: wp.array(dtype=wp.vec3), vel: wp.array(dtype=wp.vec3), radius: wp.array(dtype=float),
                     amass: wp.array(dtype=float), alive: wp.array(dtype=int), force: wp.array(dtype=wp.vec3),
                     ob: ObjectsView, omass: wp.array(dtype=float), inertia: wp.array(dtype=float),
                     fixed: wp.array(dtype=int), k_contact: float, c_contact: float, k_grip: float, c_grip: float,
                     break_dist: float, dt: float, heading: wp.array(dtype=wp.vec3), touch_acc: wp.array(dtype=float),
                     n_sectors: int, touched: wp.array(dtype=int), lane_f: wp.array(dtype=wp.vec3),
                     lane_cell: wp.array(dtype=int), lane_count: wp.array(dtype=int)):
    """agent_object_forces from the lanes' contacts: merged by cell (a cell belongs to one lane, whose contacts are in
    visiting order), then the grip. An agent with a lane that kept too few slots searches again by itself."""
    i = wp.tid()
    if alive[i] == 0:
        ob.held[i] = -1
        return
    p = pos[i]
    v = vel[i]
    full = int(0)
    total = int(0)
    for l in range(AGENT_LANES):
        k = lane_count[i * AGENT_LANES + l]
        total += k
        if k > LANE_SLOTS:
            full = 1
    f = wp.vec3(0.0, 0.0, 0.0)
    if full != 0:
        f = _object_contacts(i, p, v, radius[i], ob, k_contact, c_contact, heading, touch_acc, n_sectors, touched)
    else:
        took = _lane_ints()
        for _ in range(total):
            best = int(-1)
            cell = int(0)
            for l in range(AGENT_LANES):
                if took[l] < lane_count[i * AGENT_LANES + l]:
                    c = lane_cell[(i * AGENT_LANES + l) * LANE_SLOTS + took[l]]
                    if best < 0 or c < cell:
                        best = l
                        cell = c
            f = _add_contact(f, lane_f[(i * AGENT_LANES + best) * LANE_SLOTS + took[best]], i, n_sectors, heading,
                             touch_acc)
            took[best] = took[best] + 1
    f = _grip_part(i, p, v, amass, f, ob, omass, inertia, fixed, k_grip, c_grip, break_dist, dt, touched)
    force[i] = force[i] + f


LANES = wp.constant(8)  # threads per object for the agents around it
TOUCH_MARGIN = wp.constant(1.0e-3)  # [m] slack of the contact test that marks objects as touched


@wp.kernel
def object_agent_part(ob: ObjectsView, agrid: GridView, apos: wp.array(dtype=wp.vec3), avel: wp.array(dtype=wp.vec3),
                      aradius: wp.array(dtype=float), amass: wp.array(dtype=float), aalive: wp.array(dtype=int),
                      max_aradius: float, omass: wp.array(dtype=float), inertia: wp.array(dtype=float),
                      fixed: wp.array(dtype=int), k_contact: float, c_contact: float, k_grip: float, c_grip: float,
                      break_dist: float, dt: float, part: wp.array(dtype=wp.vec3), part_holders: wp.array(dtype=int),
                      touched: wp.array(dtype=int)):
    """Force and torque on an object from the agents around it (contacts and grips), split over LANES threads per
    object, each over every LANES-th grid cell; object_forces adds the parts up in a fixed order. Objects that no
    agent touched this tick (agent_object_forces) are skipped: every agent would add exactly zero."""
    tid = wp.tid()
    o = tid // LANES
    if touched[o] == 0:
        return
    lane = tid - o * LANES
    out = wp.vec3(0.0, 0.0, 0.0)
    holders = int(0)
    if ob.alive[o] != 0:
        mo = omass[o]
        io = inertia[o]
        fx = fixed[o]
        hc = ob.held_count[o]
        p = ob.pos[o]
        v = ob.vel[o]
        w = ob.omega[o]
        ang = ob.angle[o]
        shp = ob.shape[o]
        sz = ob.size[o]
        rq = ob.bound[o] + max_aradius + break_dist  # a holder is at most break_dist beyond the surface
        x0 = grid_coord((p[0] - rq) * agrid.inv)
        x1 = grid_end(x0, grid_coord((p[0] + rq) * agrid.inv), agrid.dim)
        y0 = grid_coord((p[1] - rq) * agrid.inv)
        y1 = grid_end(y0, grid_coord((p[1] + rq) * agrid.inv), agrid.dim)
        nx = x1 - x0 + 1
        for c in range(lane, nx * (y1 - y0 + 1), LANES):
            cy = y0 + c // nx
            cx = x0 + c - (c // nx) * nx
            bk = grid_bucket(cx, cy, agrid.dim)
            for s in range(agrid.starts[bk], agrid.ends[bk]):
                j = agrid.ids[s]
                if aalive[j] != 0:
                    ra = aradius[j]
                    out = out + pair_force(p, v, w, ang, shp, sz, apos[j], avel[j], 0.0, 0.0, 0, wp.vec2(ra, ra),
                                           k_contact, c_contact)
                    if ob.held[j] == o:
                        fg, r = grip_force(apos[j], avel[j], amass[j], p, v, ang, w, ob.grip[j], mo, io, fx, hc, k_grip,
                                           c_grip, dt)
                        out = out + wp.vec3(-fg[0], -fg[1], cross2(r, -fg))
                        holders += 1
    part[tid] = out
    part_holders[tid] = holders


@wp.func
def same(a: float, b: float):
    """a and b have the same bits (NaN aside, which never compares equal: the object stays awake)."""
    if a != b:
        return False
    if a == 0.0:
        return (1.0 / a > 0.0) == (1.0 / b > 0.0)  # +0 and -0
    return True


@wp.func
def same3(a: wp.vec3, b: wp.vec3):
    return same(a[0], b[0]) and same(a[1], b[1]) and same(a[2], b[2])


@wp.func
def wake_near(ob: ObjectsView, p: wp.vec3, b: float, wake: wp.array(dtype=int)):
    """Wake the objects that a body of bounding radius b at p may touch."""
    g = ob.grid
    rq = b + ob.max_bound + TOUCH_MARGIN
    x0 = grid_coord((p[0] - rq) * g.inv)
    x1 = grid_end(x0, grid_coord((p[0] + rq) * g.inv), g.dim)
    y0 = grid_coord((p[1] - rq) * g.inv)
    y1 = grid_end(y0, grid_coord((p[1] + rq) * g.inv), g.dim)
    for cy in range(y0, y1 + 1):
        for cx in range(x0, x1 + 1):
            bk = grid_bucket(cx, cy, g.dim)
            for s in range(g.starts[bk], g.ends[bk]):
                j = g.ids[s]
                d = ob.pos[j] - p
                r = b + body_bound(ob.shape[j], ob.size[j]) + TOUCH_MARGIN
                if d[0] * d[0] + d[1] * d[1] < r * r:
                    wake[j] = 1


@wp.kernel
def object_changes(ob: ObjectsView, snap_pos: wp.array(dtype=wp.vec3), snap_vel: wp.array(dtype=wp.vec3),
                   snap_rot: wp.array(dtype=wp.vec4), snap_kind: wp.array(dtype=int), wake: wp.array(dtype=int)):
    """Objects whose state (position, velocity, angle, spin, size, shape, alive) differs from the last tick's wake
    themselves and the objects they touch or touched; the snapshot is then updated. Only woken objects, and those
    the agents touch, compute their contact forces in object_forces; the others have the same inputs as when they
    last computed them, so their stored force is what they would compute."""
    o = wp.tid()
    p = ob.pos[o]
    v = ob.vel[o]
    sz = ob.size[o]
    rot = wp.vec4(ob.angle[o], ob.omega[o], sz[0], sz[1])
    kind = ob.alive[o] + 2 * ob.shape[o]
    r0 = snap_rot[o]
    k0 = snap_kind[o]
    if kind == k0 and same3(p, snap_pos[o]) and same3(v, snap_vel[o]) and same(rot[0], r0[0]) and \
            same(rot[1], r0[1]) and same(rot[2], r0[2]) and same(rot[3], r0[3]):
        return
    wake[o] = 1
    if k0 % 2 != 0:  # alive before: wake what it touched
        wake_near(ob, snap_pos[o], body_bound(k0 // 2, wp.vec2(r0[2], r0[3])), wake)
    if kind % 2 != 0:
        wake_near(ob, p, body_bound(ob.shape[o], sz), wake)
    snap_pos[o] = p
    snap_vel[o] = v
    snap_rot[o] = rot
    snap_kind[o] = kind


@wp.kernel
def object_forces(ob: ObjectsView, part: wp.array(dtype=wp.vec3), part_holders: wp.array(dtype=int), k_contact: float,
                  c_contact: float, half_size: float, boxes: wp.array(dtype=wp.vec4), box_active: wp.array(dtype=int),
                  n_boxes: int, oforce: wp.array(dtype=wp.vec3), touched: wp.array(dtype=int),
                  was_touched: wp.array(dtype=int), wake: wp.array(dtype=int), wake_all: wp.array(dtype=int)):
    """Force (xy) and torque (z) on each object: the agents' part, other objects, obstacle boxes and walls. An object
    that is not awake (object_changes) and that no agent touched in this tick or the last keeps its force."""
    o = wp.tid()
    t = touched[o]
    awake = t + was_touched[o] + wake[o] + wake_all[0]
    touched[o] = 0  # cleared for the next tick
    was_touched[o] = t
    wake[o] = 0
    if ob.alive[o] == 0:
        oforce[o] = wp.vec3(0.0, 0.0, 0.0)
        ob.held_count[o] = 0
        return
    if awake == 0:
        return
    p = ob.pos[o]
    v = ob.vel[o]
    w = ob.omega[o]
    ang = ob.angle[o]
    shp = ob.shape[o]
    sz = ob.size[o]
    bd = ob.bound[o]
    out = wp.vec3(0.0, 0.0, 0.0)
    holders = int(0)
    if t != 0:  # untouched: the agents' parts are zero (not written)
        for k in range(LANES):
            out = out + part[o * LANES + k]
            holders += part_holders[o * LANES + k]
    ob.held_count[o] = holders
    # other objects
    g = ob.grid
    rq = bd + ob.max_bound
    x0 = grid_coord((p[0] - rq) * g.inv)
    x1 = grid_end(x0, grid_coord((p[0] + rq) * g.inv), g.dim)
    y0 = grid_coord((p[1] - rq) * g.inv)
    y1 = grid_end(y0, grid_coord((p[1] + rq) * g.inv), g.dim)
    for cy in range(y0, y1 + 1):
        for cx in range(x0, x1 + 1):
            bk = grid_bucket(cx, cy, g.dim)
            for s in range(g.starts[bk], g.ends[bk]):
                j = g.ids[s]
                if j != o and ob.alive[j] != 0:
                    out = out + pair_force(p, v, w, ang, shp, sz, ob.pos[j], ob.vel[j], ob.omega[j], ob.angle[j],
                                           ob.shape[j], ob.size[j], k_contact, c_contact)
    # obstacle boxes (static)
    zero = wp.vec3(0.0, 0.0, 0.0)
    for b in range(n_boxes):
        if box_active[b] != 0:
            bx = boxes[b]
            c = wp.vec3(0.5 * (bx[0] + bx[2]), 0.5 * (bx[1] + bx[3]), 0.0)
            out = out + pair_force(p, v, w, ang, shp, sz, c, zero, 0.0, 0.0, 1,
                                   wp.vec2(0.5 * (bx[2] - bx[0]), 0.5 * (bx[3] - bx[1])), k_contact, c_contact)
    # walls
    n_pts = 1
    if shp == 1:
        n_pts = 4
    for c in range(n_pts):
        r = wp.vec3(0.0, 0.0, 0.0)
        rad = sz[0]
        if shp == 1:
            r = rotate(ang, wp.vec3(corner_sign(c, 0) * sz[0], corner_sign(c, 1) * sz[1], 0.0))
            rad = 0.0
        q = p + r
        vq = point_velocity(v, w, r)
        for a in range(2):
            lo = q[a] - rad + half_size
            hi = half_size - (q[a] + rad)
            fw = wp.vec3(0.0, 0.0, 0.0)
            if lo < 0.0:
                fw[a] = wp.max(-k_contact * lo - c_contact * wp.min(vq[a], 0.0), 0.0)
            if hi < 0.0:
                fw[a] = -wp.max(-k_contact * hi + c_contact * wp.max(vq[a], 0.0), 0.0)
            out = out + wp.vec3(fw[0], fw[1], cross2(r, fw))
    oforce[o] = out


@wp.kernel
def object_integrate(ob: ObjectsView, mass: wp.array(dtype=float), inertia: wp.array(dtype=float),
                     friction: wp.array(dtype=float), damping: wp.array(dtype=float), fixed: wp.array(dtype=int),
                     oforce: wp.array(dtype=wp.vec3), gravity: float, v_static: float, dt: float,
                     wake_all: wp.array(dtype=int)):
    """Ground friction (Coulomb, static below v_static, plus viscous damping) and a semi-implicit Euler step."""
    o = wp.tid()
    if o == 0:
        wake_all[0] = 0  # object_forces has read it
    if ob.alive[o] == 0 or fixed[o] != 0:
        ob.vel[o] = wp.vec3(0.0, 0.0, 0.0)
        ob.omega[o] = 0.0
        return
    m = mass[o]
    I = inertia[o]
    fr = friction[o] * m * gravity
    tr = fr * wp.sqrt(I / m)
    v = ob.vel[o]
    w = ob.omega[o]
    t = oforce[o]
    f = wp.vec3(t[0], t[1], 0.0) - damping[o] * m * v
    tau = t[2] - damping[o] * I * w
    speed = wp.length(v)
    vn = v
    if speed < v_static:
        fl = wp.length(f)
        if fl <= fr:
            vn = wp.vec3(0.0, 0.0, 0.0)
        else:
            vn = v + (f - f * (fr / fl)) * (dt / m)
    else:
        vn = v + (f - v * (fr / speed)) * (dt / m)
        if wp.dot(vn, v) < 0.0:
            vn = wp.vec3(0.0, 0.0, 0.0)  # friction stops a body, it does not reverse it
    wn = w
    if wp.abs(w) < 0.1 * v_static:
        if wp.abs(tau) <= tr:
            wn = 0.0
        else:
            wn = w + (tau - sgn(tau) * tr) * (dt / I)
    else:
        wn = w + (tau - sgn(w) * tr) * (dt / I)
        if wn * w < 0.0:
            wn = 0.0
    ob.vel[o] = vn
    ob.omega[o] = wn
    ob.pos[o] = ob.pos[o] + vn * dt
    ob.angle[o] = ob.angle[o] + wn * dt


# ---- host side ----------------------------------------------------------------------------------
def _primitive(s) -> int:
    """GPU shape code of a primitive name, a registered shape name or a code."""
    if isinstance(s, str):
        return PRIMITIVES[s] if s in PRIMITIVES else PRIMITIVES[registry.get("object_shape", s).primitive]
    return int(s)


def _col(v, n: int, dtype, width: int | None = None) -> np.ndarray:
    a = np.asarray(v, dtype)
    shape = (n,) if width is None else (n, width)
    return np.broadcast_to(a, shape).copy()


class Objects:
    """The objects of a world: per-object arrays on the GPU (with free slots) and the agents' grips."""

    ARRAYS = (("pos", wp.vec3), ("vel", wp.vec3), ("angle", float), ("omega", float), ("shape", int), ("size", wp.vec2),
              ("bound", float), ("mass", float), ("inertia", float), ("friction", float), ("damping", float),
              ("fixed", int), ("alive", int), ("type_id", int), ("held_count", int), ("born", float),
              ("force", wp.vec3))

    def __init__(self, world, cfg: ObjectConfig | None = None):
        self.world, self.cfg = world, cfg or ObjectConfig()
        self.device = d = world.cfg.device
        # agents search the objects around them with AGENT_LANES threads each (agent_object_lanes, the same forces):
        # None for CUDA devices only, where one thread per agent leaves the device idle
        self.lanes: bool | None = SEARCH_LANES
        self.n = 0
        self.held = wp.full(world.n, -1, dtype=int, device=d)
        self.grip = wp.zeros(world.n, dtype=wp.vec3, device=d)
        self._alloc(max(1, self.cfg.capacity))

    # ---- storage ------------------------------------------------------------------------
    def _alloc(self, cap: int) -> None:
        old = {k: getattr(self, k).numpy() for k, _ in self.ARRAYS} if self.n else {}
        for k, t in self.ARRAYS:
            a = wp.zeros(cap, dtype=t, device=self.device)
            if k in old:
                h = a.numpy()
                m = min(self.n, cap)  # smaller only when a checkpoint is restored (its arrays are copied in after)
                h[:m] = old[k][:m]
                a.assign(h)
            setattr(self, k, a)
        self.n = cap
        self._part = wp.zeros(cap * LANES, dtype=wp.vec3, device=self.device)
        self._part_holders = wp.zeros(cap * LANES, dtype=int, device=self.device)
        # Scratch of the resting-object skip (object_changes, object_forces). Not saved in checkpoints (a plain
        # namespace, which murmind.checkpoint does not walk): a restore wakes every object for one tick instead.
        z = lambda t: wp.zeros(cap, dtype=t, device=self.device)  # noqa: E731
        self._scratch = SimpleNamespace(touched=z(int), was_touched=z(int), wake=z(int), snap_pos=z(wp.vec3),
                                        snap_vel=z(wp.vec3), snap_rot=z(wp.vec4), snap_kind=z(int),
                                        wake_all=wp.ones(1, dtype=int, device=self.device))
        self._env_key = None
        self._grid_cell = None
        self._view = None

    def wake(self) -> None:
        """Make every object compute its contact forces in the next physics tick (after a change that object_changes
        does not see: obstacles, contact constants, a restored checkpoint)."""
        self._scratch.wake_all.fill_(1)

    def _ensure_grid(self) -> None:
        bound = self.bound.numpy()[self.alive.numpy() != 0]
        mb = float(bound.max()) if len(bound) else 0.1
        if self._grid_cell is None or mb > self.max_bound:
            self.max_bound = mb
            self._grid_cell = 2.0 * mb
            self.grid = Grid(self.n, self._grid_cell, self.world.cfg.half_size, self.device, alive=self.alive,
                             skip_unchanged=True)
            self._make_sense_grid()
            self._view = None
        self.grid.build(self.pos)
        self._scratch.sense_grid.build(self.pos)

    def _make_sense_grid(self) -> None:
        # in the scratch namespace: rebuilt before every use, so not saved in checkpoints
        self._scratch.sense_grid = Grid(self.n, max(self._grid_cell, self.cfg.sense_cell), self.world.cfg.half_size,
                                        self.device, alive=self.alive, skip_unchanged=True)

    @property
    def view(self) -> ObjectsView:
        if self._view is None:
            v = ObjectsView()
            for k in ("pos", "vel", "angle", "omega", "shape", "size", "bound", "alive", "type_id", "held_count"):
                setattr(v, k, getattr(self, k))
            v.held, v.grip, v.radius, v.grid, v.n = self.held, self.grip, self.world.radius, self.grid.view, self.n
            v.sense_grid = self._scratch.sense_grid.view
            v.max_bound, v.reach = self.max_bound, self.cfg.reach
            self._view = v
        return self._view

    def add(self, pos, shape="disc", radius=0.2, size=None, mass=1.0, friction=0.5, damping=1.0, angle=0.0,
            fixed=False, type_id=0, shape_args: dict | None = None) -> np.ndarray:
        pos = np.asarray(pos, np.float32).reshape(-1, 2)
        k = len(pos)
        if k == 0:
            return np.zeros(0, np.int64)
        alive = self.alive.numpy()
        free = np.flatnonzero(alive == 0)
        if len(free) < k:
            cap = self.n
            while cap - int(alive.sum()) < k:
                cap *= 2
            self._alloc(cap)
            free = np.flatnonzero(self.alive.numpy() == 0)
        ids = free[:k]
        spec = None
        if isinstance(shape, str) and shape not in PRIMITIVES:  # a registered shape
            spec = registry.get("object_shape", shape)
            if spec.primitive not in PRIMITIVES:
                raise ValueError(f"object shape {shape!r}: primitive must be one of {list(PRIMITIVES)}")
            if spec.size is not None:
                size = np.asarray(spec.size(radius, size, **(shape_args or {})), np.float32)
            shape = spec.primitive
        elif shape_args:
            raise ValueError(f"shape_args are for registered shapes; {shape!r} takes radius or size")
        shp = _col([_primitive(s) for s in np.atleast_1d(shape)] if not isinstance(shape, str)
                   else PRIMITIVES[shape], k, np.int32)
        if size is None:
            sz = np.repeat(_col(radius, k, np.float32)[:, None], 2, 1)
        else:
            sz = _col(size, k, np.float32, 2)
            disc = shp == DISC
            sz[disc, 1] = sz[disc, 0]
        m = _col(mass, k, np.float32)
        if spec is not None and spec.inertia is not None:
            inertia = _col(np.asarray(spec.inertia(m, sz), np.float32), k, np.float32)
        else:
            inertia = np.where(shp == DISC, 0.5 * m * sz[:, 0] ** 2, m * (sz[:, 0] ** 2 + sz[:, 1] ** 2) / 3.0)
        bound = np.where(shp == DISC, sz[:, 0], np.hypot(sz[:, 0], sz[:, 1]))
        p3 = np.zeros((k, 3), np.float32)
        p3[:, :2] = pos
        cols = {"pos": p3, "vel": np.zeros((k, 3), np.float32), "angle": _col(angle, k, np.float32),
                "omega": np.zeros(k, np.float32), "shape": shp, "size": sz, "bound": bound.astype(np.float32),
                "mass": m, "inertia": inertia.astype(np.float32), "friction": _col(friction, k, np.float32),
                "damping": _col(damping, k, np.float32), "fixed": _col(fixed, k, np.int32),
                "alive": np.ones(k, np.int32), "type_id": _col(type_id, k, np.int32),
                "held_count": np.zeros(k, np.int32), "born": np.full(k, self.world.time, np.float32),
                "force": np.zeros((k, 3), np.float32)}
        for key, v in cols.items():
            a = getattr(self, key)
            h = a.numpy()
            h[ids] = v
            a.assign(h)
        self._ensure_grid()
        return ids

    def remove(self, ids) -> None:
        a = self.alive.numpy()
        a[np.asarray(ids)] = 0
        self.alive.assign(a)
        h = self.held.numpy()
        h[np.isin(h, np.asarray(ids))] = -1
        self.held.assign(h)

    def release(self, agents) -> None:
        """Make agents let go (observer side; skills use `release`)."""
        h = self.held.numpy()
        h[np.asarray(agents)] = -1
        self.held.assign(h)

    # ---- physics ------------------------------------------------------------------------
    def sense_ops(self, w) -> list:
        """Run at the start of each skill period, before the sensors and the skills (see World._sense_ops)."""
        return [(self._scratch.sense_grid, self.pos)]

    def physics_ops(self, w) -> list:
        """Run after the agents' contact forces and before their integration (see World._physics_ops). The grid is
        rebuilt after the step, so it holds the current positions for the next tick and for the sensors."""
        c, oc = w.cfg, self.cfg
        ob = self.view
        sc = self._scratch
        key = (c.k_contact, c.c_contact, c.half_size, w.n_boxes, w.boxes.ptr, w.box_active.ptr, w.env.active.tobytes())
        if key != self._env_key:  # what object_changes does not see
            self._env_key = key
            self.wake()
        if self.lanes if self.lanes is not None else wp.get_device(self.device).is_cuda:
            lb = getattr(sc, "lanes", None)
            if lb is None or lb.count.shape[0] != w.n * AGENT_LANES:
                k = w.n * AGENT_LANES
                lb = sc.lanes = SimpleNamespace(f=wp.zeros(k * LANE_SLOTS, dtype=wp.vec3, device=self.device),
                                                       cell=wp.zeros(k * LANE_SLOTS, dtype=int, device=self.device),
                                                       count=wp.zeros(k, dtype=int, device=self.device))
            agent = [(agent_object_lanes, w.n * AGENT_LANES, [w.pos, w.vel, w.radius, w.alive, ob, c.k_contact,
                                                               c.c_contact, sc.touched, lb.f, lb.cell, lb.count]),
                     (agent_object_sum, w.n, [w.pos, w.vel, w.radius, w.mass, w.alive, w.force, ob, self.mass,
                                              self.inertia, self.fixed, c.k_contact, c.c_contact, oc.k_grip, oc.c_grip,
                                              oc.break_dist, w.dt, w.heading, w._contact_acc, w._contact_sectors,
                                              sc.touched, lb.f, lb.cell, lb.count])]
        else:
            agent = [(agent_object_forces, w.n, [w.phys_grid.view, w.pos, w.vel, w.radius, w.mass, w.alive, w.force, ob,
                                                 self.mass, self.inertia, self.fixed, c.k_contact, c.c_contact,
                                                 oc.k_grip, oc.c_grip, oc.break_dist, w.dt, w.heading, w._contact_acc,
                                                 w._contact_sectors, sc.touched])]
        return [(object_changes, self.n, [ob, sc.snap_pos, sc.snap_vel, sc.snap_rot, sc.snap_kind, sc.wake])] + agent + [
                (object_agent_part, self.n * LANES, [ob, w.phys_grid.view, w.pos, w.vel, w.radius, w.mass, w.alive,
                                                     w.max_radius, self.mass, self.inertia, self.fixed, c.k_contact,
                                                     c.c_contact, oc.k_grip, oc.c_grip, oc.break_dist, w.dt,
                                                     self._part, self._part_holders, sc.touched]),
                (object_forces, self.n, [ob, self._part, self._part_holders, c.k_contact, c.c_contact, c.half_size,
                                         w.boxes, w.box_active, w.n_boxes, self.force, sc.touched, sc.was_touched,
                                         sc.wake, sc.wake_all]),
                (object_integrate, self.n, [ob, self.mass, self.inertia, self.friction, self.damping, self.fixed,
                                            self.force, oc.gravity, oc.v_static, w.dt, sc.wake_all]),
                (self.grid, self.pos)]

    # ---- checkpoints (murmind.checkpoint) ------------------------------------------------
    def layout(self) -> dict:
        """Host state that sizes the GPU arrays: storage capacity and the object grid's cell."""
        return {"capacity": self.n, "max_bound": self.max_bound, "grid_cell": self._grid_cell}

    def load_layout(self, d: dict) -> None:
        """Storage and grid sized as in `d` (the checkpoint's arrays are copied in afterwards)."""
        if int(d["capacity"]) != self.n:
            self._alloc(int(d["capacity"]))
        if self._grid_cell != d["grid_cell"]:
            self.max_bound, self._grid_cell = float(d["max_bound"]), float(d["grid_cell"])
            self.grid = Grid(self.n, self._grid_cell, self.world.cfg.half_size, self.device, alive=self.alive,
                             skip_unchanged=True)
            self._make_sense_grid()
        self.max_bound = float(d["max_bound"])
        self.grid.forget()  # its ids and ranges are copied in: the next build sorts
        self._scratch.sense_grid.forget()
        self._view = None
        self.wake()

    # ---- observer side ------------------------------------------------------------------
    def inside(self, center, radius: float) -> np.ndarray:
        """Indices of the objects whose center lies within `radius` of `center` (e.g. delivered to a nest)."""
        alive = self.alive.numpy() != 0
        d = np.linalg.norm(self.pos.numpy()[:, :2] - np.asarray(center, np.float32), axis=1)
        return np.flatnonzero(alive & (d < radius))

    @property
    def count(self) -> int:
        return int(self.alive.numpy().sum())

    def state(self) -> dict[str, np.ndarray]:
        """Per-object state over all slots (observer side); `alive` marks the slots in use."""
        return {"alive": self.alive.numpy().astype(bool), "pos": self.pos.numpy()[:, :2], "vel": self.vel.numpy()[:, :2],
                "angle": self.angle.numpy(), "shape": self.shape.numpy(), "size": self.size.numpy(),
                "mass": self.mass.numpy(), "type_id": self.type_id.numpy(), "held_count": self.held_count.numpy(),
                "born": self.born.numpy()}


def empty_view(world) -> ObjectsView:
    """A view with no objects (n = 0), for skills on a world without objects (they then fail)."""
    v = world.__dict__.get("_objects_empty")
    if v is None:
        d, n = world.cfg.device, world.n
        v = ObjectsView()
        v.pos, v.vel = wp.zeros(1, dtype=wp.vec3, device=d), wp.zeros(1, dtype=wp.vec3, device=d)
        v.angle, v.omega, v.bound = (wp.zeros(1, dtype=float, device=d) for _ in range(3))
        v.shape, v.alive, v.type_id, v.held_count = (wp.zeros(1, dtype=int, device=d) for _ in range(4))
        v.size = wp.zeros(1, dtype=wp.vec2, device=d)
        v.held = wp.full(n, -1, dtype=int, device=d)
        v.grip = wp.zeros(n, dtype=wp.vec3, device=d)
        v.radius = world.radius
        grid = Grid(1, 1.0, 1.0, d)
        v.grid, v.sense_grid, v.n, v.max_bound, v.reach = grid.view, grid.view, 0, 0.0, 0.0
        world._objects_empty = v
        world._objects_empty_grid = grid
    return v
