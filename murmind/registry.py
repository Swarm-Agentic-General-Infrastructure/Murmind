"""Plugin registry: names to plugins, for built-in and third-party extensions alike.

Every extension point of the simulator has a kind, and every plugin is registered under a
(kind, name) pair. Built-in plugins register themselves when their module is imported; a user's
plugins do the same from their own code, so both are looked up the same way.

Kinds and what is registered under them:

    attribute  AttributeSpec: a per-agent quantity (murmind.attributes), added with world.add_attribute(name)
    field      a callable building a field's values, e.g. random_resources (murmind.fields, murmind.ecology)
    extension  a class whose instances `install(world)` and may contribute GPU ops (see World.use),
               e.g. the ecology plugin
    skill      a skill (murmind.skills)
    sensor     a sensor (murmind.sensing)
    channel    a communication channel (murmind.comm)
    backend    a model backend factory, factory(**options) -> backend (murmind.inference)
    formatter  an observation formatter for model controllers (murmind.models)
    parser     a decision parser for model controllers (murmind.models)
    scene      a scene generator, generator(half_size, ..., seed) -> Scene (murmind.scenes)
    metric     an observer-side measurement for scenario runs, fn(run, **options) -> dict (murmind.scenario)
    placement  positions for agents or objects, fn(n, [half_size, seed, rng,] **options) -> (n, 2) (murmind.placement)
    controller a controller factory for scenario files, factory([run,] **options) -> controller (murmind.agents)
    event      a wake source for model controllers, factory([run,] **options) -> fn(now) -> [(agents, info)]
               (murmind.cognition.Cognition.add_event_source)
    latency    a latency model for fast mode, factory(**options) -> model (murmind.inference)
    operator   a variation operator of per-agent skill libraries (murmind.skilllearn.libraries)
    selection  a selection rule of per-agent skill libraries, rule(scores, rng, alive) -> parents
    score      a per-agent score for selection, fn(run, **options) -> (N,) array (murmind.scenario)

Registering:

    from murmind import registry

    @registry.register("field", "ring")
    def ring_field(half_size, ...): ...

    registry.register("attribute", "battery", AttributeSpec("battery", wp.float32, 1.0))

A name may be registered once per kind; registering a different object under a taken name
raises unless `replace=True` (registering the same object again is a no-op, so re-importing a
module is harmless). Extra keyword arguments are kept as the entry's metadata (`entry().meta`),
which plugin kinds may use for descriptions, parameter ranges or declared inputs.

Third-party packages are found through the Python entry point group "murmind.plugins":

    # pyproject.toml of my_package
    [project.entry-points."murmind.plugins"]
    my_plugins = "my_package.plugins"            # a module: importing it registers its plugins
    more = "my_package.extra:register"           # a callable: called with the registry

Entry points are loaded once, on the first lookup of a name that is not registered yet, or
explicitly with `discover()`. A plugin that fails to load is skipped with a warning.
"""

from __future__ import annotations

import types
import warnings
from dataclasses import dataclass, field
from importlib.metadata import entry_points
from typing import Any, Callable

KINDS = ("attribute", "field", "extension", "skill", "sensor", "channel", "backend", "formatter", "parser", "scene",
         "metric", "placement", "controller", "event", "latency", "operator", "selection", "score")
GROUP = "murmind.plugins"


@dataclass
class Entry:
    kind: str
    name: str
    obj: Any
    meta: dict = field(default_factory=dict)
    source: str = ""  # module that registered it


class Registry:
    def __init__(self, group: str = GROUP):
        self.group = group
        self._entries: dict[str, dict[str, Entry]] = {k: {} for k in KINDS}
        self._discovered = False

    def register(self, kind: str, name: str | None = None, obj: Any = None, *, replace: bool = False, **meta):
        """Register `obj` as `kind`/`name`; without `obj`, return a decorator (name defaults to the object's)."""
        if kind not in self._entries:
            raise KeyError(f"unknown plugin kind {kind!r}; kinds are {list(self._entries)}")
        if obj is None:
            return lambda o: self.register(kind, name, o, replace=replace, **meta)
        name = name or getattr(obj, "name", None) or obj.__name__
        old = self._entries[kind].get(name)
        if old is not None and old.obj is not obj and not replace:
            raise ValueError(f"{kind} {name!r} is already registered (from {old.source}); pass replace=True to override")
        self._entries[kind][name] = Entry(kind, name, obj, meta, getattr(obj, "__module__", "") or "")
        return obj

    def unregister(self, kind: str, name: str) -> None:
        self._entries[kind].pop(name, None)

    def entry(self, kind: str, name: str) -> Entry:
        e = self._entries[kind].get(name)
        if e is None and not self._discovered:
            self.discover()
            e = self._entries[kind].get(name)
        if e is None:
            raise KeyError(f"no {kind} named {name!r}; registered: {self.names(kind)}")
        return e

    def get(self, kind: str, name: str) -> Any:
        return self.entry(kind, name).obj

    def has(self, kind: str, name: str) -> bool:
        try:
            self.entry(kind, name)
            return True
        except KeyError:
            return False

    def names(self, kind: str) -> list[str]:
        if not self._discovered:
            self.discover()
        return sorted(self._entries[kind])

    def entries(self, kind: str) -> list[Entry]:
        return [self._entries[kind][n] for n in self.names(kind)]

    def add_kind(self, kind: str) -> None:
        """A new extension point (for plugins that define their own kinds)."""
        self._entries.setdefault(kind, {})

    def discover(self) -> None:
        """Load the third-party plugins declared under the entry point group (once)."""
        self._discovered = True
        for ep in entry_points(group=self.group):
            try:
                obj = ep.load()
                if callable(obj) and not isinstance(obj, types.ModuleType):
                    obj(self)
            except Exception as e:  # noqa: BLE001
                warnings.warn(f"murmind plugin {ep.name!r} ({ep.value}) failed to load: {e}")


registry = Registry()
register: Callable = registry.register
get = registry.get
has = registry.has
names = registry.names
entry = registry.entry
discover = registry.discover
