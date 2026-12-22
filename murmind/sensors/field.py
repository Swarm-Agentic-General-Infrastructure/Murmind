"""Field sensor: what an agent senses of a field (murmind.fields) where it stands (design 11.5, ground and fields).

A field is a resource, a chemical, a temperature or any other quantity laid out over the arena
(`world.add_field`, the ecology's "resource"). The sensor samples one field (one layer of it)
around the agent only, so it follows the locality principle:

    value     (C,)        the value in the cell the agent stands in (C = 1, or 2 for a vec2 field)
    gradient  (2,)        the central-difference gradient over one cell on each side, in value per
                          meter (scalar fields only)
    patch     (P*P*C,)    a P x P grid of samples centered on the agent, `spacing` meters apart,
                          row-major; row 0 is the farthest ahead and column 0 the farthest left
                          in the body frame (in the compass frame: row 0 north, column 0 west)

`frame="body"` (default) gives vectors (the gradient, the values of a vec2 field) as (forward,
left) in the agent's body frame, as a robot with a local sensor would measure them;
`frame="compass"` gives them as (east, north), for agents with a compass. Every output can carry
Gaussian noise (`noise`, std + rel * |value|) and the whole reading can drop out (`dropout`).

    world.add_sensor(FieldSensor("food", patch=5, spacing=1.0, noise=GaussianNoise(0.05)), types=[0])
    world.add_sensor("field", field="food")                  # by registered name
    world.sensors["field_food"].read("value")                # (N, 1)
    world.sensors["field_food"].describe(i)                  # [{"field": "food", "value": ..., ...}] for a prompt

The field is looked up by name at every skill period, so a field that is replaced (a new grid)
or changed by its update or by agents is read as it is now. Skills bind the outputs as
"sensor:field_food.value" and so on.
"""

from __future__ import annotations

import numpy as np
import warp as wp

from murmind.fields import FieldView, FieldView2, field_cell
from murmind.sensors.base import GaussianNoise, Sensor, noisy, sensor_start


@wp.func
def _to_frame(v: wp.vec3, h: wp.vec3, body: int):
    """A planar vector in the body frame (forward, left) or as it is (east, north)."""
    if body == 0:
        return v
    return wp.vec3(h[0] * v[0] + h[1] * v[1], -h[1] * v[0] + h[0] * v[1], 0.0)


@wp.func
def _patch_point(p: wp.vec3, h: wp.vec3, body: int, r: int, c: int, half: float, spacing: float):
    """World point of patch cell (r, c): row 0 ahead (north), column 0 left (west)."""
    fwd = (half - float(r)) * spacing
    left = (half - float(c)) * spacing
    if body == 0:
        return wp.vec3(p[0] - left, p[1] + fwd, 0.0)
    return wp.vec3(p[0] + fwd * h[0] - left * h[1], p[1] + fwd * h[1] + left * h[0], 0.0)


@wp.func
def _at(f: FieldView, layer: int, x: float, y: float):
    return f.data[layer * f.w * f.h + field_cell(f.x0, f.y0, f.cell, f.w, f.h, x, y)]


@wp.func
def _at2(f: FieldView2, layer: int, x: float, y: float):
    return f.data[layer * f.w * f.h + field_cell(f.x0, f.y0, f.cell, f.w, f.h, x, y)]


@wp.kernel
def _sense_scalar(count: wp.array(dtype=int), every: int, mounted: wp.array(dtype=int), alive: wp.array(dtype=int),
                  seed: int, dropout: float, valid: wp.array(dtype=int),
                  f: FieldView, layer: int, pos: wp.array(dtype=wp.vec3), heading: wp.array(dtype=wp.vec3), body: int,
                  want_grad: int, patch: int, spacing: float, std: float, rel: float,
                  value: wp.array2d(dtype=float), grad: wp.array2d(dtype=float), out_patch: wp.array2d(dtype=float)):
    i = wp.tid()
    if sensor_start(i, count, every, mounted, alive, seed, dropout, valid) == 0:
        return
    p = pos[i]
    h = heading[i]
    noise = std > 0.0 or rel > 0.0
    rng = wp.rand_init(seed + count[0], i)
    v = _at(f, layer, p[0], p[1])
    if noise:
        v = noisy(v, std, rel, wp.randn(rng))
    value[i, 0] = v
    if want_grad != 0:
        e = f.cell
        g = wp.vec3(_at(f, layer, p[0] + e, p[1]) - _at(f, layer, p[0] - e, p[1]),
                    _at(f, layer, p[0], p[1] + e) - _at(f, layer, p[0], p[1] - e), 0.0) / (2.0 * e)
        g = _to_frame(g, h, body)
        for k in range(2):
            gk = g[k]
            if noise:
                gk = noisy(gk, std, rel, wp.randn(rng))
            grad[i, k] = gk
    half = 0.5 * float(patch - 1)
    for r in range(patch):
        for c in range(patch):
            q = _patch_point(p, h, body, r, c, half, spacing)
            s = _at(f, layer, q[0], q[1])
            if noise:
                s = noisy(s, std, rel, wp.randn(rng))
            out_patch[i, r * patch + c] = s


@wp.kernel
def _sense_vec2(count: wp.array(dtype=int), every: int, mounted: wp.array(dtype=int), alive: wp.array(dtype=int),
                seed: int, dropout: float, valid: wp.array(dtype=int),
                f: FieldView2, layer: int, pos: wp.array(dtype=wp.vec3), heading: wp.array(dtype=wp.vec3), body: int,
                patch: int, spacing: float, std: float, rel: float,
                value: wp.array2d(dtype=float), out_patch: wp.array2d(dtype=float)):
    i = wp.tid()
    if sensor_start(i, count, every, mounted, alive, seed, dropout, valid) == 0:
        return
    p = pos[i]
    h = heading[i]
    noise = std > 0.0 or rel > 0.0
    rng = wp.rand_init(seed + count[0], i)
    a = _at2(f, layer, p[0], p[1])
    v = _to_frame(wp.vec3(a[0], a[1], 0.0), h, body)
    for k in range(2):
        vk = v[k]
        if noise:
            vk = noisy(vk, std, rel, wp.randn(rng))
        value[i, k] = vk
    half = 0.5 * float(patch - 1)
    for r in range(patch):
        for c in range(patch):
            q = _patch_point(p, h, body, r, c, half, spacing)
            b = _at2(f, layer, q[0], q[1])
            u = _to_frame(wp.vec3(b[0], b[1], 0.0), h, body)
            for k in range(2):
                uk = u[k]
                if noise:
                    uk = noisy(uk, std, rel, wp.randn(rng))
                out_patch[i, (r * patch + c) * 2 + k] = uk


class FieldSensor(Sensor):
    """Samples of one field around the agent: `value`, `gradient`, `patch` (see the module docstring)."""

    def __init__(self, field: str, layer: int = 0, gradient: bool = True, patch: int = 0, spacing: float | None = None,
                 frame: str = "body", noise: GaussianNoise | None = None, name: str | None = None,
                 rate_hz: float | None = None, dropout: float = 0.0):
        super().__init__(name or f"field_{field}", rate_hz, noise, dropout)
        if frame not in ("body", "compass"):
            raise ValueError("frame must be 'body' or 'compass'")
        self.field, self.layer, self.patch, self.spacing, self.frame = field, int(layer), int(patch), spacing, frame
        self.gradient = gradient

    def _field(self, world):
        f = world.fields.get(self.field)
        if f is None:
            raise KeyError(f"no field {self.field!r} in this world (fields: {sorted(world.fields)})")
        return f

    def declare(self, world) -> dict:
        f = self._field(world)
        assert 0 <= self.layer < f.layers, f"field {self.field!r} has {f.layers} layer(s)"
        self.vector = f.dtype is wp.vec2
        self.channels = 2 if self.vector else 1
        if self.vector:
            self.gradient = False
        out = {"value": (float, (self.channels,))}
        if self.gradient:
            out["gradient"] = (float, (2,))
        if self.patch > 0:
            out["patch"] = (float, (self.patch * self.patch * self.channels,))
        return out

    def setup(self, world) -> None:
        if self.spacing is None:
            self.spacing = float(self._field(world).grid.cell)
        self._none = wp.zeros((1, 1), dtype=float, device=self.device)  # stands in for absent outputs

    def ops(self, w) -> list:
        f, o = self._field(w), self.outputs
        body = int(self.frame == "body")
        if self.vector:
            return [(_sense_vec2, self.n, [*self.args(), f.view, self.layer, w.pos, w.heading, body, self.patch,
                                           float(self.spacing), self.noise.std, self.noise.rel, o["value"],
                                           o.get("patch", self._none)])]
        return [(_sense_scalar, self.n, [*self.args(), f.view, self.layer, w.pos, w.heading, body, int(self.gradient),
                                         self.patch, float(self.spacing), self.noise.std, self.noise.rel, o["value"],
                                         o.get("gradient", self._none), o.get("patch", self._none)])]

    def patch_of(self, i: int) -> np.ndarray:
        """Agent i's patch as (P, P) or (P, P, 2)."""
        x = self.read("patch")[i]
        return x.reshape(self.patch, self.patch, -1) if self.vector else x.reshape(self.patch, self.patch)

    def describe(self, i: int, digits: int = 2) -> list[dict]:
        """Agent i's reading, e.g. for a prompt."""
        if not self.read("valid")[i]:
            return []
        axes = ("forward", "left") if self.frame == "body" else ("east", "north")
        r = round
        v = self.read("value")[i]
        d = {"field": self.field}
        if self.vector:
            d["value"] = {axes[0]: r(float(v[0]), digits), axes[1]: r(float(v[1]), digits)}
        else:
            d["value"] = r(float(v[0]), digits)
        if self.gradient:
            g = self.read("gradient")[i]
            d["gradient_per_m"] = {axes[0]: r(float(g[0]), digits), axes[1]: r(float(g[1]), digits)}
        if self.patch > 0:
            d["patch"] = np.round(self.patch_of(i).astype(np.float64), digits).tolist()
            d["patch_layout"] = (f"{self.patch}x{self.patch} samples {self.spacing:g} m apart around you; first row "
                                 + ("ahead, first column left" if self.frame == "body" else "north, first column west"))
        return [d]
