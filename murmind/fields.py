"""Fields: values laid out on a grid over the arena (resources, a map's directions, obstacle repulsion).

A field is a regular grid of square cells, scalar (float) or 2D vector (vec2), optionally with
several layers (e.g. one navigation field per goal). It lives on the GPU as one flat array,
indexed (layer * h + row) * w + column; row 0 is the lowest y. It is static, or changes during
the run: `update(t, dt)` is called `update_hz` times per second (simulated) and returns the new
values (or None after writing them itself, e.g. with a kernel), which are copied in place.

    g = FieldGrid.arena(half_size=50, cell=1.0)
    world.add_field("food", g, init=capacity, update=my_update, update_hz=1.0)
    world.fields["food"].numpy()     # (h, w) on the host

Agents only read a field where they are (locality): kernels take the field as one argument,
a FieldView (FieldView2 for vec2 fields) carrying the array and the grid, and call

    field_sample(f, p)            value in the cell containing p (clamped to the grid)
    field_sample_layer(f, k, p)   the same in layer k
    field_delta(f, p)             vec3(v(p + cell x) - v(p - cell x), v(p + cell y) - v(p - cell y), 0):
                                  the central difference over one cell on each side (FORAGE's gradient)
    field_gradient(f, p)          field_delta / (2 cell), in value per meter
    field_add(f, p, amount)       atomic add to the cell containing p (writable fields)

Writable fields (`writable=True`) may be changed by agents, e.g. consumed. Writes are atomic
adds, so no write is lost, but readers in the same kernel launch may or may not see writes made
by other agents in that launch; everything written is visible from the next launch on. Atomic
float additions are applied in an unspecified order, so sums of different amounts may differ in
the last bits from run to run. For bitwise reproducible results, add only equal amounts or
integers in one launch, or do as the ecology does: agents first post requests (atomic adds of
equal amounts), the next launch resolves them per cell, and a third applies the result.
Fields that are not writable are only changed between launches, by their update.

A field whose grid changes shape (e.g. obstacle repulsion rebuilt when obstacles switch) is
reallocated with `replace`; the world notices the new array and recaptures its CUDA graph.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import warp as wp


@dataclass
class FieldGrid:
    origin: tuple[float, float]  # world coordinates of the lower-left corner of cell (0, 0)
    cell: float
    shape: tuple[int, int]  # (h, w): rows along y, columns along x

    @classmethod
    def arena(cls, half_size: float, cell: float) -> FieldGrid:
        """A square grid covering the arena [-half_size, half_size]^2."""
        n = int(np.ceil(2 * half_size / cell))
        return cls((-half_size, -half_size), cell, (n, n))

    @property
    def meta(self) -> tuple[float, float, float, int, int]:
        """x0, y0, cell, w, h: the scalars kernels take for a grid."""
        return float(self.origin[0]), float(self.origin[1]), float(self.cell), int(self.shape[1]), int(self.shape[0])

    def cell_index(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Row and column of the cells containing points xy (..., 2), clamped like the kernels."""
        xy = np.asarray(xy, np.float32)
        cx = np.clip(((xy[..., 0] - np.float32(self.origin[0])) / np.float32(self.cell)).astype(np.int32), 0, self.shape[1] - 1)
        cy = np.clip(((xy[..., 1] - np.float32(self.origin[1])) / np.float32(self.cell)).astype(np.int32), 0, self.shape[0] - 1)
        return cy, cx


@wp.struct
class FieldView:
    data: wp.array(dtype=float)
    x0: float
    y0: float
    cell: float
    w: int
    h: int
    layers: int


@wp.struct
class FieldView2:
    data: wp.array(dtype=wp.vec2)
    x0: float
    y0: float
    cell: float
    w: int
    h: int
    layers: int


@wp.func
def field_cell(x0: float, y0: float, cell: float, w: int, h: int, x: float, y: float):
    cx = wp.clamp(int((x - x0) / cell), 0, w - 1)
    cy = wp.clamp(int((y - y0) / cell), 0, h - 1)
    return cy * w + cx


@wp.func
def field_sample(f: FieldView, p: wp.vec3):
    return f.data[field_cell(f.x0, f.y0, f.cell, f.w, f.h, p[0], p[1])]


@wp.func
def field_sample(f: FieldView2, p: wp.vec3):
    return f.data[field_cell(f.x0, f.y0, f.cell, f.w, f.h, p[0], p[1])]


@wp.func
def field_sample_layer(f: FieldView, layer: int, p: wp.vec3):
    return f.data[layer * f.w * f.h + field_cell(f.x0, f.y0, f.cell, f.w, f.h, p[0], p[1])]


@wp.func
def field_sample_layer(f: FieldView2, layer: int, p: wp.vec3):
    return f.data[layer * f.w * f.h + field_cell(f.x0, f.y0, f.cell, f.w, f.h, p[0], p[1])]


@wp.func
def field_delta(f: FieldView, p: wp.vec3):
    e = f.cell
    gx = f.data[field_cell(f.x0, f.y0, f.cell, f.w, f.h, p[0] + e, p[1])] - f.data[field_cell(f.x0, f.y0, f.cell, f.w, f.h, p[0] - e, p[1])]
    gy = f.data[field_cell(f.x0, f.y0, f.cell, f.w, f.h, p[0], p[1] + e)] - f.data[field_cell(f.x0, f.y0, f.cell, f.w, f.h, p[0], p[1] - e)]
    return wp.vec3(gx, gy, 0.0)


@wp.func
def field_gradient(f: FieldView, p: wp.vec3):
    return field_delta(f, p) / (2.0 * f.cell)


@wp.func
def field_add(f: FieldView, p: wp.vec3, amount: float):
    wp.atomic_add(f.data, field_cell(f.x0, f.y0, f.cell, f.w, f.h, p[0], p[1]), amount)


class Field:
    """One field of a world: its grid, its GPU array and how it changes."""

    def __init__(self, name: str, grid: FieldGrid, init: Any = 0.0, dtype=float, layers: int = 1,
                 update: Callable[[float, float], np.ndarray | None] | None = None, update_hz: float = 1.0,
                 writable: bool = False, device=None, description: str = ""):
        assert dtype in (float, wp.float32, wp.vec2), "fields are float or vec2"
        self.name, self.layers, self.writable, self.description = name, layers, writable, description
        self.dtype = wp.vec2 if dtype is wp.vec2 else float
        self.update, self.update_hz = update, update_hz
        self.device = device
        self.grid = grid
        self.data: wp.array = None
        self.view = None
        self._allocate(grid, init)

    def _host_shape(self, grid: FieldGrid) -> tuple:
        return ((self.layers,) if self.layers > 1 else ()) + tuple(grid.shape) + ((2,) if self.dtype is wp.vec2 else ())

    def _flat(self, values, shape: tuple) -> np.ndarray:
        x = np.asarray(values, np.float32)
        x = x.reshape(shape) if x.size == np.prod(shape) else np.broadcast_to(x, shape)
        return np.ascontiguousarray(x.reshape((-1, 2) if self.dtype is wp.vec2 else -1))

    def _allocate(self, grid: FieldGrid, values) -> None:
        self.grid = grid
        self.data = wp.array(self._flat(values, self._host_shape(grid)), dtype=self.dtype, device=self.device)
        v = FieldView2() if self.dtype is wp.vec2 else FieldView()
        v.data = self.data
        v.x0, v.y0, v.cell, v.w, v.h = grid.meta
        v.layers = self.layers
        self.view = v

    @property
    def meta(self) -> tuple[float, float, float, int, int]:
        return self.grid.meta

    @property
    def shape(self) -> tuple:
        return self._host_shape(self.grid)

    def numpy(self) -> np.ndarray:
        return self.data.numpy().reshape(self.shape)

    def set(self, values) -> None:
        """New values on the same grid, copied in place (the array keeps its address)."""
        self.data.assign(self._flat(values, self.shape))

    def replace(self, grid: FieldGrid, values) -> None:
        """New grid and values: the array is reallocated (CUDA graphs that used it are recaptured)."""
        self._allocate(grid, values)

    def sample(self, xy: np.ndarray, layer: int = 0) -> np.ndarray:
        """Host-side lookup at points xy (..., 2), as field_sample does on the device (for analysis)."""
        cy, cx = self.grid.cell_index(xy)
        x = self.numpy()
        return (x[layer] if self.layers > 1 else x)[cy, cx]


class FieldUpdater:
    """Observer that applies a time-varying field: calls `field.update(t, dt)` `update_hz` times per second."""

    def __init__(self, world, field: Field):
        self.field = field
        self.every = max(1, round(world.cfg.physics_hz / field.update_hz))

    def on_tick(self, world) -> None:
        if world.tick > 0 and world.tick % self.every == 0:
            v = self.field.update(world.time, self.every * world.dt)
            if v is not None:
                self.field.set(v)
