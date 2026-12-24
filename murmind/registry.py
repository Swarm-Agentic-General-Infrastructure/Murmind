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
    transfer_trigger  when an agent sends a skill to its neighbors (murmind.skilllearn.transfer): model, periodic
    transfer_accept   whether a received skill joins the receiver's library, rule(transfer, agent, message, rng) -> bool
    event_kind an EventKind (why an agent is woken), defined with murmind.agents.event_kind(name, priority)
    region_shape  a RegionShape: a shape of murmind.regions.Region (disc, box, polygon, or the user's own)
    object_shape  an ObjectShape: a named object geometry for world.add_objects(shape=name) (murmind.objects)
    parent     how a Lifecycle's population policy picks the parent of a refill, factory(**options) -> rule(world,
               living, slots, rng) -> parents (murmind.evolution: uniform, fitness, tournament, local)
    predicate  a condition of skill blocks over an agent's own state and surroundings (murmind.conditions)
    task       a benchmark Task (murmind.bench.register)
    foraging_controller  a controller factory for the foraging benchmark (murmind.bench.foraging.register_controller)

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
from collections.abc import Mapping
from typing import Any, Callable

KINDS = ("attribute", "field", "extension", "skill", "sensor", "channel", "backend", "formatter", "parser", "scene",
         "metric", "placement", "controller", "event", "latency", "operator", "selection", "score",
         "transfer_trigger", "transfer_accept", "event_kind", "region_shape", "object_shape", "task", "foraging_controller",
         "action", "parent", "predicate")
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

    def view(self, kind: str) -> "KindView":
        """A read-only mapping name -> object over one kind, always current (third-party plugins included)."""
        return KindView(self, kind)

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


class KindView(Mapping):
    def __init__(self, reg: Registry, kind: str):
        self._reg, self._kind = reg, kind

    def __getitem__(self, name: str):
        return self._reg.get(self._kind, name)

    def __iter__(self):
        return iter(self._reg.names(self._kind))

    def __len__(self) -> int:
        return len(self._reg.names(self._kind))

    def __contains__(self, name) -> bool:
        return isinstance(name, str) and self._reg.has(self._kind, name)

    def __repr__(self) -> str:
        return f"<{self._kind} plugins: {', '.join(self)}>"


registry = Registry()
register: Callable = registry.register
get = registry.get
has = registry.has
names = registry.names
entry = registry.entry
discover = registry.discover
view = registry.view
