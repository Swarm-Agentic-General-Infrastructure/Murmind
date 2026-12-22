"""Image camera: a small egocentric picture of the agent's surroundings, for vision-language models (design 11.5).

The camera renders a top-down patch of the plane around the agent, rotated so that the agent's
heading points up: the agent sits at the center (or `ahead` meters behind it), the image is
`size = (H, W)` pixels and `2 * extent` meters wide, with square pixels. Every pixel is one GPU
thread that looks up what lies at its point of the plane through the same local indexes the
other sensors use (the box index, the world's agent grid, the object grid), so the cost grows
with the number of pixels rendered and not with the swarm.

What is drawn, from the top layer down:
    unknown     outside the field of view (`fov`), beyond `max_range`, or hidden behind an
                obstacle box from the agent's center (`occlude`)
    wall        outside the arena
    obstacle    an active obstacle box
    self        the agent's own body
    agent       another agent's body, colored by its type; its front half is lighter, so the
                picture shows where it heads
    object      an object (murmind.objects), colored by its type
    floor       the ground, tinted where a region (murmind.regions) lies and shaded by one scalar
                field (`field`, values mapped from `field_range` to 0..1) if one is chosen

`mode="rgb"` gives (H, W, 3) uint8 colors (the `palette`, overridable by key); `mode="labels"`
gives (H, W) uint8 class ids: 0 unknown, 1 floor, 2 region, 3 wall, 4 obstacle, 5 self, 8 + t
an agent of type t (t < 8), 16 + t an object of type t (t < 16).

Two ways to run it:

    on_demand=True (default)  nothing is rendered while the world steps. Images are rendered when
                              asked for, only for the agents asked about: `render(ids)` for a
                              batch, `image(i)` for one agent (cached for the current tick). A
                              Cognition renders the woken agents that carry the camera in one
                              batch before it builds their requests (`prepare`), so the cost
                              follows the number of decisions, not the swarm. `images` plugs
                              into a formatter:

        cam = world.add_sensor(ImageCamera(size=(48, 48), extent=4.0, field="food"), agents=vlm_ids)
        fmt = ChatFormatter(system=SYSTEM + cam.legend(), images=cam.images)

    on_demand=False           the camera renders every mounted agent at its rate inside the step
                              loop (in the CUDA graph), into the output `image` (H*W*C per agent,
                              row-major), e.g. for pixel observations in reinforcement learning
                              ("sensor:image.image").

Positions of other agents come from the world's agent grid as of the latest skill period; agents
are looked up within `slack` meters of where the grid put them, so an agent that moved less than
that since then is drawn where it is now. `pixel_noise` adds Gaussian noise (std in 0..255
units, rgb mode) to every channel; `dropout` blanks the whole image. Noise is drawn from the
sensor's seeded stream at the world tick of the rendering, so results are reproducible.
"""

from __future__ import annotations

import numpy as np
import warp as wp

from murmind.fields import FieldView, field_sample_layer
from murmind.grid import GridView, grid_bucket, grid_coord, grid_end
from murmind.objects import ObjectsView, closest_on_body
from murmind.regions import Regions, RegionTable, region_contains
from murmind.sensors.base import Sensor, sensor_start
from murmind.sensors.geometry import BoxIndex, body_bearing, box_cell, box_index, boxes_block, in_fov
from murmind.sensors.objects import objects_of

UNKNOWN, FLOOR, REGION, WALL, OBSTACLE, SELF, AGENT0, OBJECT0 = (wp.constant(v) for v in (0, 1, 2, 3, 4, 5, 8, 16))
N_AGENT_COLORS, N_OBJECT_COLORS = wp.constant(8), wp.constant(16)

PALETTE = {
    "unknown": (0, 0, 0), "floor": (60, 60, 60), "region": (40, 70, 130), "wall": (200, 200, 200),
    "obstacle": (140, 140, 140), "self": (255, 255, 255), "field": (40, 210, 40),
    "agents": [(66, 135, 245), (240, 70, 70), (250, 200, 40), (170, 100, 240), (60, 210, 210), (240, 130, 200),
               (150, 210, 90), (255, 160, 60)],
    "objects": [(255, 140, 0), (210, 60, 210), (0, 200, 120), (200, 200, 0), (120, 80, 40), (0, 150, 255),
                (255, 80, 120), (180, 255, 180)],
}


@wp.func
def _cls_color(cls: int, palette: wp.array(dtype=wp.vec3)):
    """Palette rows: 0 unknown, 1 floor, 2 region, 3 wall, 4 obstacle, 5 self, 6 field, 8.. agents, 16.. objects
    (object colors repeat after 8 types)."""
    if cls >= OBJECT0:
        return palette[OBJECT0 + (cls - OBJECT0) % 8]
    return palette[cls]


@wp.func
def _blend(a: wp.vec3, b: wp.vec3, t: float):
    return a + (b - a) * t


@wp.kernel
def _gate(count: wp.array(dtype=int), every: int, mounted: wp.array(dtype=int), alive: wp.array(dtype=int),
          seed: int, dropout: float, valid: wp.array(dtype=int)):
    i = wp.tid()
    sensor_start(i, count, every, mounted, alive, seed, dropout, valid)


@wp.kernel
def _render(rows: wp.array(dtype=int), gated: int, count: wp.array(dtype=int), every: int, valid: wp.array(dtype=int),
            stamp: int, seed: int, dropout: float,
            grid: GridView, pos: wp.array(dtype=wp.vec3), heading: wp.array(dtype=wp.vec3), radius: wp.array(dtype=float),
            alive: wp.array(dtype=int), type_id: wp.array(dtype=int), max_radius: float, slack: float,
            bidx: BoxIndex, half_size: float, ob: ObjectsView, regions: RegionTable,
            fld: FieldView, use_field: int, field_layer: int, f_lo: float, f_hi: float,
            height: int, width: int, mpp: float, ahead: float, fov: float, max_range: float, occlude: int,
            rgb: int, pixel_noise: float, palette: wp.array(dtype=wp.vec3), out: wp.array2d(dtype=wp.uint8)):
    tid = wp.tid()
    hw = height * width
    b = tid // hw
    pix = tid - b * hw
    r = pix // width
    c = pix - r * width
    i = rows[b]
    st = stamp  # on demand: the world tick; in the step loop: the reading count
    if gated != 0:
        if count[0] % every != 0 or valid[i] == 0:
            return
        st = count[0]
    p = pos[i]
    h = heading[i]
    fwd = (0.5 * float(height) - float(r) - 0.5) * mpp + ahead
    left = (0.5 * float(width) - float(c) - 0.5) * mpp
    q = wp.vec3(p[0] + fwd * h[0] - left * h[1], p[1] + fwd * h[1] + left * h[0], 0.0)
    e = q - p
    d = wp.length(e)
    cls = int(FLOOR)
    shade = float(0.0)  # the field's share of a floor pixel
    nose = int(0)
    blank = alive[i] == 0
    if gated == 0 and dropout > 0.0:
        rd = wp.rand_init(seed + stamp, i + 0x40000000)
        if wp.randf(rd) < dropout:
            blank = True
    if blank or d > max_range or (d > radius[i] and not in_fov(body_bearing(h, e), fov)):
        cls = UNKNOWN
    else:
        # an obstacle box under the pixel
        box = int(-1)
        cx = box_cell(q[0], bidx)
        cy = box_cell(q[1], bidx)
        cc = cy * bidx.dim + cx
        for s in range(bidx.starts[cc], bidx.starts[cc + 1]):
            k = bidx.ids[s]
            bx = bidx.boxes[k]
            if bidx.active[k] != 0 and q[0] >= bx[0] and q[0] <= bx[2] and q[1] >= bx[1] and q[1] <= bx[3]:
                box = k
        if occlude != 0 and boxes_block(p, q, bidx, box) != 0:
            cls = UNKNOWN
        elif wp.abs(q[0]) > half_size or wp.abs(q[1]) > half_size:
            cls = WALL
        elif box >= 0:
            cls = OBSTACLE
        elif d <= radius[i]:
            cls = SELF
            if wp.dot(e, h) > 0.5 * radius[i]:
                nose = 1
        else:
            # another agent's body
            rq = max_radius + slack
            x0 = grid_coord((q[0] - rq) * grid.inv)
            x1 = grid_end(x0, grid_coord((q[0] + rq) * grid.inv), grid.dim)
            y0 = grid_coord((q[1] - rq) * grid.inv)
            y1 = grid_end(y0, grid_coord((q[1] + rq) * grid.inv), grid.dim)
            best = float(1.0e30)
            hit = int(-1)
            for gy in range(y0, y1 + 1):
                for gx in range(x0, x1 + 1):
                    bk = grid_bucket(gx, gy, grid.dim)
                    for s in range(grid.starts[bk], grid.ends[bk]):
                        j = grid.ids[s]
                        if j != i and alive[j] != 0:
                            dj = wp.length(q - pos[j])
                            if dj <= radius[j] and dj < best:
                                best = dj
                                hit = j
            if hit >= 0:
                cls = AGENT0 + wp.clamp(type_id[hit], 0, N_AGENT_COLORS - 1)
                if wp.dot(q - pos[hit], heading[hit]) > 0.5 * radius[hit]:
                    nose = 1
            elif ob.n > 0:
                g = ob.grid
                rb = ob.max_bound
                x0 = grid_coord((q[0] - rb) * g.inv)
                x1 = grid_end(x0, grid_coord((q[0] + rb) * g.inv), g.dim)
                y0 = grid_coord((q[1] - rb) * g.inv)
                y1 = grid_end(y0, grid_coord((q[1] + rb) * g.inv), g.dim)
                for gy in range(y0, y1 + 1):
                    for gx in range(x0, x1 + 1):
                        bk = grid_bucket(gx, gy, g.dim)
                        for s in range(g.starts[bk], g.ends[bk]):
                            j = g.ids[s]
                            if ob.alive[j] != 0 and cls == FLOOR:
                                pt, nrm, sd = closest_on_body(q, ob.shape[j], ob.pos[j], ob.angle[j], ob.size[j])
                                if sd <= 0.0:
                                    cls = OBJECT0 + wp.clamp(ob.type_id[j], 0, N_OBJECT_COLORS - 1)
        if cls == FLOOR:
            for k in range(regions.n):
                if region_contains(regions, k, q):
                    cls = REGION
            if use_field != 0:
                shade = wp.clamp((field_sample_layer(fld, field_layer, q) - f_lo) / (f_hi - f_lo), 0.0, 1.0)
    if rgb == 0:
        out[b, pix] = wp.uint8(cls)
        return
    col = _cls_color(cls, palette)
    if cls == FLOOR or cls == REGION:
        col = _blend(col, palette[6], shade)
    if nose != 0:
        col = _blend(col, wp.vec3(255.0, 255.0, 255.0), 0.5)
    if pixel_noise > 0.0 and cls != UNKNOWN:
        rn = wp.rand_init(seed + st, i * hw + pix)
        col = col + pixel_noise * wp.vec3(wp.randn(rn), wp.randn(rn), wp.randn(rn))
    for k in range(3):
        out[b, pix * 3 + k] = wp.uint8(int(wp.clamp(col[k] + 0.5, 0.0, 255.0)))


class ImageCamera(Sensor):
    """Egocentric top-down image of the agent's surroundings (see the module docstring). Output (on_demand=False):
    `image` (H*W*C,) uint8."""

    def __init__(self, size=(32, 32), extent: float = 4.0, ahead: float = 0.0, fov: float = 6.283185307179586,
                 max_range: float | None = None, occlude: bool = True, mode: str = "rgb", field: str | None = None,
                 field_layer: int = 0, field_range=(0.0, 1.0), pixel_noise: float = 0.0, palette: dict | None = None,
                 on_demand: bool = True, slack: float = 0.5, name: str = "image", rate_hz: float | None = None,
                 dropout: float = 0.0):
        super().__init__(name, rate_hz, None, dropout)
        if mode not in ("rgb", "labels"):
            raise ValueError("mode must be 'rgb' or 'labels'")
        self.size = (int(size[0]), int(size[1])) if not np.isscalar(size) else (int(size), int(size))
        self.extent, self.ahead, self.fov = float(extent), float(ahead), float(fov)
        self.max_range = float(max_range) if max_range is not None else 1.0e30
        self.occlude, self.mode, self.on_demand, self.slack = occlude, mode, on_demand, float(slack)
        self.field, self.field_layer = field, int(field_layer)
        self.field_range = (float(field_range[0]), float(field_range[1]))
        assert self.field_range[1] > self.field_range[0], "field_range must be (low, high) with low < high"
        self.pixel_noise = float(pixel_noise)
        self.colors = {**PALETTE, **(palette or {})}
        self.channels = 3 if mode == "rgb" else 1
        self.renders = 0  # agent images rendered on demand
        self._cache_tick = -1

    @property
    def meters_per_pixel(self) -> float:
        return 2.0 * self.extent / self.size[1]

    def declare(self, world) -> dict:
        h, w = self.size
        return {} if self.on_demand else {"image": (wp.uint8, (h * w * self.channels,))}

    def setup(self, world) -> None:
        c = self.colors
        pad = lambda cs: (list(cs) + [(0, 0, 0)] * 8)[:8]  # noqa: E731
        rows = [c["unknown"], c["floor"], c["region"], c["wall"], c["obstacle"], c["self"], c["field"], (0, 0, 0)]
        rows += pad(c["agents"]) + pad(c["objects"])
        self._palette = wp.array(np.asarray(rows, np.float32), dtype=wp.vec3, device=self.device)
        self._type = wp.array(np.asarray(world.type_id, np.int32), dtype=int, device=self.device)
        self._carries = self.mounted.numpy() != 0  # host copy of the mount mask (it does not change)
        self._rows = wp.array(np.arange(self.n, dtype=np.int32), dtype=int, device=self.device)
        t = RegionTable()  # stands in when the world has no regions
        t.n = 0
        t.shape = wp.zeros(1, dtype=int, device=self.device)
        t.geom = wp.zeros(1, dtype=wp.vec4, device=self.device)
        t.deliver, t.released, t.type_mask = t.shape, t.shape, t.shape
        self._no_regions = t
        box_index(world)  # shared indexes, built now so that the world's state does not change at the first image
        objects_of(world)
        if self.field is not None and self.field not in world.fields:
            raise KeyError(f"no field {self.field!r} in this world (fields: {sorted(world.fields)})")

    def _regions(self, w) -> RegionTable:
        for ext in w._extensions:
            if isinstance(ext, Regions) and getattr(ext, "table", None) is not None:
                return ext.table
        return self._no_regions

    def _inputs(self, w, rows, gated: int, stamp: int, out) -> list:
        f = w.fields[self.field] if self.field is not None else w._none
        h, wd = self.size
        return [rows, gated, self.count, self.every, self.valid, stamp, self.seed, self.dropout, w.sense_grid.view,
                w.pos, w.heading, w.radius, w.alive, self._type, w.max_radius, self.slack, box_index(w),
                w.cfg.half_size, objects_of(w), self._regions(w), f.view, int(self.field is not None),
                self.field_layer, self.field_range[0], self.field_range[1], h, wd, self.meters_per_pixel, self.ahead,
                self.fov, self.max_range, int(self.occlude), int(self.mode == "rgb"), self.pixel_noise, self._palette,
                out]

    def ops(self, w) -> list:
        if self.on_demand:
            return []
        h, wd = self.size
        return [(_gate, self.n, self.args()),
                (_render, self.n * h * wd, self._inputs(w, self._rows, 1, 0, self.outputs["image"]))]

    def stage_ops(self, world, stage: str) -> list:
        if self.on_demand:
            return []  # nothing runs inside the step loop (and the update counter stays put)
        return super().stage_ops(world, stage)

    # ---- images on demand -------------------------------------------------------------------
    def _shape(self, n: int) -> tuple:
        h, w = self.size
        return (n, h, w, 3) if self.mode == "rgb" else (n, h, w)

    def render(self, ids) -> np.ndarray:
        """Render agents `ids` now: (len(ids), H, W, 3) or (len(ids), H, W) uint8. Works in both modes."""
        w = self.world
        ids = np.asarray(ids, np.int32).reshape(-1)
        h, wd = self.size
        if len(ids) == 0:
            return np.zeros(self._shape(0), np.uint8)
        out = wp.zeros((len(ids), h * wd * self.channels), dtype=wp.uint8, device=self.device)
        rows = wp.array(ids, dtype=int, device=self.device)
        wp.launch(_render, dim=len(ids) * h * wd, inputs=self._inputs(w, rows, 0, int(w.tick), out), device=self.device)
        self.renders += len(ids)
        imgs = out.numpy().reshape(self._shape(len(ids)))
        if self._cache_tick != w.tick:  # images of earlier ticks are stale
            for k in [k for k in self._cache if isinstance(k, tuple)]:
                del self._cache[k]
            self._cache_tick = w.tick
        for k, i in enumerate(ids.tolist()):
            self._cache[("image", i)] = (w.tick, imgs[k])
        return imgs

    def prepare(self, ids) -> None:
        """Render, in one batch, the agents among `ids` that carry the camera, are alive and have no image of this
        tick yet (Cognition calls it with the agents it is about to wake)."""
        if not self.on_demand:
            return
        ids = np.asarray(ids, np.int64).reshape(-1)
        if not len(ids):
            return
        t = self.world.tick
        m = self._carries[ids]
        todo = [int(i) for i in ids[m] if self._cache.get(("image", int(i)), (None,))[0] != t]
        if todo:
            self.render(todo)

    def image(self, i: int) -> np.ndarray:
        """Agent i's image now: (H, W, 3) or (H, W) uint8."""
        if not self.on_demand:
            return self.read("image")[i].reshape(self._shape(1)[1:])
        hit = self._cache.get(("image", int(i)))
        if hit is not None and hit[0] == self.world.tick:
            return hit[1]
        return self.render([i])[0]

    def images(self, agent_id: int, event=None, obs=None) -> list:
        """[agent's image] if it carries the camera, else []: plugs into ChatFormatter(images=...)."""
        if not self._carries[agent_id]:
            return []
        return [self.image(agent_id)]

    def legend(self) -> str:
        """How to read the image, for a system prompt."""
        h, w = self.size
        where = "at the center" if self.ahead == 0 else f"{self.ahead:g} m behind the center"
        text = (f"Your camera image is a {w}x{h} top-down view of the ground around you, {2 * self.extent:g} m across "
                f"({self.meters_per_pixel:.2f} m per pixel). You are the white disc {where}, facing up; up is ahead, "
                "left is your left. ")
        if self.mode == "labels":
            return text + ("Pixel values: 0 unknown, 1 floor, 2 region, 3 wall, 4 obstacle, 5 you, 8+t robot of type t, "
                           "16+t object of type t.")
        rgb = lambda k: "rgb" + str(tuple(int(x) for x in self.colors[k]))  # noqa: E731
        parts = ["black: not visible", f"{rgb('floor')}: floor", f"{rgb('wall')}: outside the arena",
                 f"{rgb('obstacle')}: obstacle"]
        if self.field is not None:
            parts.append(f"floor shaded toward {rgb('field')}: more {self.field}")
        parts.append(f"{rgb('region')}: a marked area")
        parts += [f"rgb{tuple(c)}: robot of type {t}" for t, c in enumerate(self.colors["agents"][:N_AGENT_COLORS])]
        parts.append("a robot's lighter half is its front")
        parts += [f"rgb{tuple(c)}: object of type {t}" for t, c in enumerate(self.colors["objects"][:8])]
        return text + "Colors: " + "; ".join(parts) + "."

    def describe(self, i: int) -> list[dict]:
        """What the image is (the image itself goes to the model as an image part), e.g. for a prompt."""
        if not self._carries[i]:
            return []
        h, w = self.size
        return [{"image": f"{w}x{h} top-down, heading up", "meters_per_pixel": round(self.meters_per_pixel, 3)}]
