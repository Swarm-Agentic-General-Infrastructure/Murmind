"""Per-agent attributes: named quantities that every agent has its own value of (battery, energy, age).

An attribute is one GPU array with one entry per agent slot, allocated once when the attribute
is added; its address never changes afterwards (values are written in place), so kernels and
captured CUDA graphs that use it stay valid. Plugins and users add attributes to a world, and
the world treats them all alike:

    world.add_attribute("battery", wp.float32, default=1.0)
    world.attr["battery"]        # wp.array of length N (shape (N, *shape) for array-valued ones)
    world.battery                # the same array, as long as the name is not taken by the World

- spawn: World.spawn sets each attribute of the new agents to a value passed by name
  (`world.spawn(..., battery=0.5)`), otherwise according to `on_spawn`: "default" resets it,
  "keep" leaves what the slot held, a callable `(world, ids) -> values` computes it.
- kill: according to `on_kill`: "keep" (default) leaves the value, "default" resets it.
- World.agent_state() includes every attribute; a Recorder can record any attribute by name,
  and records those with `record=True` unless its fields are given explicitly.

Kernels read and write attributes like any other per-agent array. Attributes that should exist
under a fixed meaning can be registered as an AttributeSpec in murmind.registry (kind
"attribute"), so `world.add_attribute(name)` finds them by name.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import warp as wp


@dataclass
class AttributeSpec:
    name: str
    dtype: Any = wp.float32  # a Warp scalar or vector type
    default: Any = 0.0
    shape: tuple = ()  # per-agent shape for array-valued attributes, e.g. (4,)
    record: bool = True  # recorded by default
    on_spawn: str | Callable = "default"  # "default", "keep" or (world, ids) -> values
    on_kill: str = "keep"  # "keep" or "default"
    record_dtype: Any = None  # numpy dtype on disk; default the attribute's own
    description: str = ""

    def __post_init__(self):
        self.dtype = {float: wp.float32, int: wp.int32, bool: wp.bool}.get(self.dtype, self.dtype)
        self.shape = tuple(self.shape)
        assert self.on_spawn in ("default", "keep") or callable(self.on_spawn), f"bad on_spawn {self.on_spawn!r}"
        assert self.on_kill in ("keep", "default"), f"bad on_kill {self.on_kill!r}"

    @property
    def np_dtype(self) -> np.dtype:
        return np.dtype(wp.dtype_to_numpy(getattr(self.dtype, "_wp_scalar_type_", self.dtype)))

    @property
    def disk_dtype(self) -> np.dtype:
        return np.dtype(self.record_dtype) if self.record_dtype is not None else self.np_dtype

    def allocate(self, n: int, device) -> wp.array:
        a = wp.empty((n, *self.shape) if self.shape else n, dtype=self.dtype, device=device)
        self.fill(a, slice(None))
        return a

    def fill(self, array: wp.array, ids, values=None) -> None:
        """Write `values` (or the default) into the entries of agents `ids`, in place."""
        x = array.numpy()
        x[ids] = np.asarray(self.default if values is None else values, x.dtype)
        array.assign(x)


class Attributes:
    """The attributes of one world: name -> wp.array, in the order they were added."""

    def __init__(self, n: int, device):
        self.n, self.device = n, device
        self._arrays: dict[str, wp.array] = {}
        self.specs: dict[str, AttributeSpec] = {}

    def add(self, spec: AttributeSpec) -> wp.array:
        old = self.specs.get(spec.name)
        if old is not None:
            if (old.dtype, old.shape) != (spec.dtype, spec.shape):
                raise ValueError(f"attribute {spec.name!r} already exists with dtype {old.dtype} and shape {old.shape}")
            return self._arrays[spec.name]
        self.specs[spec.name] = spec
        self._arrays[spec.name] = spec.allocate(self.n, self.device)
        return self._arrays[spec.name]

    def __getitem__(self, name: str) -> wp.array:
        return self._arrays[name]

    def __contains__(self, name) -> bool:
        return name in self._arrays

    def __iter__(self):
        return iter(self._arrays)

    def __len__(self) -> int:
        return len(self._arrays)

    def keys(self):
        return self._arrays.keys()

    def items(self):
        return self._arrays.items()

    def numpy(self) -> dict[str, np.ndarray]:
        return {k: a.numpy() for k, a in self._arrays.items()}

    def on_spawn(self, world, ids: np.ndarray, values: dict) -> None:
        unknown = set(values) - set(self._arrays)
        if unknown:
            raise KeyError(f"spawn got values for unknown attributes {sorted(unknown)}; attributes are {list(self._arrays)}")
        for name, a in self._arrays.items():
            s = self.specs[name]
            if name in values:
                s.fill(a, ids, values[name])
            elif callable(s.on_spawn):
                s.fill(a, ids, s.on_spawn(world, ids))
            elif s.on_spawn == "default":
                s.fill(a, ids)

    def on_kill(self, ids) -> None:
        for name, a in self._arrays.items():
            if self.specs[name].on_kill == "default":
                self.specs[name].fill(a, ids)
