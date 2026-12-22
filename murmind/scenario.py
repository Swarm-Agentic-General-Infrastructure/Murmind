"""Scenario files: a whole experiment described declaratively, then built and run from that one file.

    from murmind import scenario
    sc = scenario.load("examples/scenarios/flocking.yaml", overrides={"vars.n": 2000})
    run = sc.build()             # world, sensors, controllers, recorder, ... (a Run)
    result = sc.run(out="runs/flocking")   # the time series and final numbers, as murmind.bench returns them

or from the command line: `murmind run flocking.yaml --set vars.n=2000 --out runs/flocking` (see murmind.cli).

A scenario is YAML (with PyYAML installed) or JSON. Everything that has a registry name (scene
generators, field generators, skills, sensors, backends, formatters, parsers, metrics) is referred
to by that name, so third-party plugins listed under `plugins` work without code changes. Unknown
keys and names are errors, with a suggestion.

Values: `vars` holds named values; any string "${expr}" elsewhere is replaced by the value of the
arithmetic expression (vars, `seed`, pi, sqrt, min, max, radians, ...). Overrides are dotted keys
into the file (`vars.n`, `environment.resources.length`, `agents.0.count` or `agents.flock.count`).

Random draws use one generator, numpy.random.default_rng(seed), in a fixed order: for each agent
group in turn, first the `fraction` subsets (one rng.random(count) each), then random initial skill
parameters, then the placement, then the `count` subsets (rng.choice); objects built later with
`{call: ...}` that take an `rng` argument get this generator. Scene and resource generators get
`seed` unless it is given.

What does not fit a declarative file goes into a hook (`hooks`): a Python object with optional
`every` (simulated seconds) and `on_step(run)`, `sample(run) -> dict` (added to each measurement),
`result(run) -> dict` (added to the final numbers) and `close(run)`.
"""

from __future__ import annotations

import ast
import copy
import difflib
import importlib
import importlib.util
import inspect
import json
import math
import operator
import re
import sys
import types
import typing
from dataclasses import MISSING, dataclass, field, fields
from pathlib import Path
from typing import Any, Union

import numpy as np

from murmind import registry


class ScenarioError(ValueError):
    """A scenario that cannot be built: unknown key or name, wrong type, bad value."""


def _hint(name, options) -> str:
    options = [str(o) for o in options]
    m = difflib.get_close_matches(str(name), options, n=1, cutoff=0.5)
    if m:
        return f"; did you mean {m[0]!r}?"
    return f"; expected one of: {', '.join(sorted(options))}" if options else ""


def _doc(default=MISSING, doc: str = "", factory=None):
    meta = {"doc": doc}
    if factory is not None:
        return field(default_factory=factory, metadata=meta)
    return field(default=default, metadata=meta)


# ---- schema ------------------------------------------------------------------------------------
@dataclass
class Component:
    """A registered plugin by name, with its options: `name` or `{type: name, option: value, ...}`.

    Options are the factory's keyword arguments, checked against its signature. An option value
    `{call: "module:attr", ...}` is replaced by the result of calling that object with the other
    keys (and `rng` if it takes one); `{ref: "module:attr"}` by the object itself. An option
    `<name>_file` reads a text file into option `<name>` (path relative to the scenario file,
    one trailing newline removed).
    """

    type: str
    options: dict = field(default_factory=dict)


@dataclass
class Environment:
    scene: Component | None = _doc(None, "scene generator (kind scene: open_arena, pillars, wall_with_gaps, ...); "
                                         "gets half_size and seed")
    boxes: list = _doc(doc="extra obstacles [[x0, y0, x1, y1], ...]", factory=list)
    resources: Component | None = _doc(None, "resource field for the ecology (kind field: uniform_resources, "
                                             "random_resources, patchy_resources; short: uniform, random, patchy)")
    navigation: dict | None = _doc(None, "shortest-path fields to goals: {goals: [[x, y], ...], cell, clearance}")


@dataclass
class FieldSpec:
    type: str = _doc(doc="field generator (kind field); returns values (h, w) or a ResourceField")
    cell: float = _doc(1.0, "cell size [m] when the generator returns plain values")
    update_hz: float | None = _doc(None, "how often a time-varying field is updated (default the generator's)")
    writable: bool = _doc(False, "agents may change it (field_add)")
    description: str = _doc("", "")
    options: dict = _doc(doc="generator options (any other key)", factory=dict)


@dataclass
class Body:
    radius: float = 0.15
    mass: float = 1.0
    sense_radius: float = 3.0
    turn_rate: float = _doc(3.0, "max heading change [rad/s]")
    k_nearest: int = 7


@dataclass
class Placement:
    shape: str = _doc("uniform", "uniform | disc | free | points")
    extent: float = _doc(1.0, "uniform: square of this fraction of half_size")
    box: list | None = _doc(None, "uniform / free: [x0, y0, x1, y1] instead")
    center: list = _doc(doc="disc / free: center [x, y]", factory=lambda: [0.0, 0.0])
    radius: float | None = _doc(None, "disc / free: radius")
    clearance: float = _doc(0.3, "free: distance kept from obstacles and walls")
    points: list | str | None = _doc(None, "points: [[x, y], ...] or a .npy file")


@dataclass
class SkillRef:
    name: str = _doc(doc="registered skill, preset (or model-facing tool name)")
    params: list | dict | str | None = _doc(None, "list (positional, rest 0), dict by name (rest default), "
                                                  "'genome' (random from the lifecycle genome) or {sample: file.npz, key}")


@dataclass
class Controller:
    type: str = _doc("model", "model | rule")
    backend: str | Component | None = _doc(None, "model: name in `backends` or a backend {type: mock|openai|function, ...}")
    formatter: Component | None = _doc(None, "model: observation formatter (kind formatter: json, text, chat); default json")
    parser: Component | None = _doc(None, "model: decision parser (kind parser: json, tool_calls); default plain JSON")
    max_tokens: int = 128
    model: str | None = _doc(None, "model: which model of the backend")
    name: str | None = _doc(None, "label in decision records")
    version: str | None = None
    call: str | None = _doc(None, "rule: 'module:fn', fn(agent_id, event, obs) -> Decision")
    skill: str | None = _doc(None, "rule: always answer with this skill call")


@dataclass
class Subset:
    name: str = _doc(doc="name, usable in sensors.agents, failures.agents and hooks (run.groups)")
    count: int | None = _doc(None, "this many agents of the parent")
    fraction: float | None = _doc(None, "each agent of the group with this probability (groups only)")
    select: str = _doc("random", "count: random (rng.choice) | first (the parent's first ones, in its order)")
    type_id: int | None = None
    body: dict = _doc(doc="body overrides", factory=dict)
    skill: str | SkillRef | None = None
    sensors: list = _doc(doc="sensors on these agents", factory=list)
    controller: Controller | None = None
    memory: dict | None = _doc(None, "initial memory of model-controlled agents")
    subsets: list[Subset] = _doc(doc="nested subsets", factory=list)


@dataclass
class Group:
    count: int = _doc(doc="agent slots")
    name: str | None = _doc(None, "default group<k>")
    alive: int | None = _doc(None, "alive at the start (the rest are free slots, e.g. for offspring); default all")
    type_id: int | None = _doc(None, "default: the group's index")
    body: Body = _doc(doc="", factory=Body)
    placement: Placement = _doc(doc="", factory=Placement)
    skill: str | SkillRef = _doc("stop", "initial skill")
    sensors: list = _doc(doc="sensors (names or components) on these agents", factory=list)
    controller: Controller | None = _doc(None, "none: the agents just run their skill")
    memory: dict | None = None
    subsets: list[Subset] = _doc(doc="", factory=list)


@dataclass
class Skills:
    presets: list = _doc(doc="skillkit.preset arguments: {name, base, values, description, expose}", factory=list)
    composites: list = _doc(doc="skillkit.composite arguments: {name, steps, params, description}; a step may name a composite listed before it", factory=list)
    library: list = _doc(doc="skill library files (JSON lines, skillkit.save_library)", factory=list)


@dataclass
class Cognition:
    mode: str = "async"
    check_hz: float = 10.0
    heartbeat: float = 10.0
    heartbeat_max: float | None = None
    heartbeat_growth: float = 2.0
    cooldown: float = 1.0
    neighbor_change: int = 3
    max_retries: int = 2
    max_neighbors_in_obs: int = 8
    log: bool | str = _doc(False, "decision log: true (decisions.jsonl in the output dir) or a path")
    channel: dict | None = _doc(None, "local message channel (comm.ChannelConfig: range, delay, drop, max_tokens)")
    max_speed: float = 1.0
    skill_defaults: dict = _doc(doc="skill -> parameters used when a model omits them", factory=dict)
    observe_sensors: list = _doc(doc="sensors whose readings go into observations", factory=list)


@dataclass
class Lifecycle:
    genome: str | dict = _doc("forage", "'forage' or {call: 'module:fn', ...} returning an evolution.Genome")
    skill: str = "forage"
    reproduce_at: float = 4.0
    birth_radius: float = 0.6
    rate_hz: float = 2.0
    reproduce: str | dict | None = _doc(None, "{call: ...} or 'module:fn': (params, energy, rng) -> (child, e_child, e_parent)")
    log: bool | str = _doc(False, "birth log: true (births.jsonl in the output dir) or a path")


@dataclass
class Metrics:
    every: float = _doc(1.0, "simulated seconds between measurements")
    log: list = _doc(doc="metrics (kind metric: order, groups, lifecycle, food, cognition, goal, ...)",
                     factory=lambda: ["order"])
    summary: dict = _doc(doc="final numbers: name -> last | mean | tail_mean | max | min | "
                             "{metric, reduce} | {metric, time_to: x}; default: last of every metric", factory=dict)


@dataclass
class Record:
    fps: float = 25.0
    fields: list | None = _doc(None, "recorded fields (default: recording.DEFAULT_FIELDS and recorded attributes)")
    sensors: list = _doc(doc="sensors whose outputs are recorded", factory=list)
    path: str = _doc("run.mrec", "relative to the output dir")


@dataclass
class Failure:
    at: float = _doc(doc="simulated time [s]")
    fraction: float = _doc(doc="share of the agents that fail")
    agents: list | None = _doc(None, "group or subset names (default all)")
    action: str = _doc("stop", "stop (skill STOP) | kill")


@dataclass
class Outputs:
    dir: str | None = _doc(None, "output directory (the CLI's --out)")
    metrics: str = "metrics.jsonl"
    result: str = "result.json"
    state: bool = _doc(False, "save the final agent state (state.npz)")
    skills: bool = _doc(False, "save the skill library (skills.jsonl)")


@dataclass
class Spec:
    world: dict = _doc(doc="WorldConfig fields except seed and ecology: half_size (required), physics_hz, skill_hz, "
                           "neighbor_capacity, k_contact, c_contact, k_drive, ground_damping, device, cuda_graph")
    agents: list[Group] = _doc(doc="agent groups, in id order")
    duration: float = _doc(doc="simulated seconds")
    name: str = "scenario"
    description: str = ""
    seed: int = 0
    vars: dict = _doc(doc="named values for ${expressions}", factory=dict)
    plugins: list = _doc(doc="modules (or .py files) to import first; they register their plugins", factory=list)
    environment: Environment = _doc(doc="", factory=Environment)
    fields: dict[str, FieldSpec] = _doc(doc="extra fields over the arena, name -> field", factory=dict)
    skills: Skills = _doc(doc="presets, composites and libraries to register", factory=Skills)
    sensors: list = _doc(doc="sensors; components with extra keys agents (names) or types (type ids)", factory=list)
    backends: dict[str, Component] = _doc(doc="named model backends shared by controllers", factory=dict)
    cognition: Cognition | None = _doc(None, "event-driven controllers (created when some agents have a controller)")
    ecology: dict | None = _doc(None, "ecology.EcologyConfig fields (energy); {} for the defaults")
    lifecycle: Lifecycle | None = None
    metrics: Metrics = _doc(doc="", factory=Metrics)
    record: Record | None = None
    failures: list[Failure] = _doc(doc="", factory=list)
    hooks: list = _doc(doc="'module', 'module:factory' or {call: ..., options}; see the module docstring", factory=list)
    outputs: Outputs = _doc(doc="", factory=Outputs)


# ---- validation --------------------------------------------------------------------------------
def _tname(tp) -> str:
    if isinstance(tp, type):
        return tp.__name__
    return str(tp).replace("typing.", "")


def _kind(v) -> str:
    return {dict: "a mapping", list: "a list", str: "a string", bool: "a boolean", type(None): "null"}.get(
        type(v), "a number" if isinstance(v, (int, float)) else type(v).__name__)


def _check(tp, v, path: str):
    if tp is Any:
        return v
    origin, args = typing.get_origin(tp), typing.get_args(tp)
    if origin in (Union, types.UnionType):
        if v is None:
            if type(None) in args:
                return None
            raise ScenarioError(f"{path}: must not be null")
        arms = [a for a in args if a is not type(None)]
        def fits(a):
            o = typing.get_origin(a) or a
            if isinstance(v, dict):
                return o is dict or (isinstance(o, type) and hasattr(o, "__dataclass_fields__"))
            if isinstance(v, list):
                return o is list
            if isinstance(v, bool):
                return o is bool
            if isinstance(v, (int, float)):
                return o in (int, float)
            return o is str or (o is Component and isinstance(v, str))
        for a in arms:
            if fits(a):
                return _check(a, v, path)
        raise ScenarioError(f"{path}: expected {' or '.join(_tname(a) for a in arms)}, got {_kind(v)} ({v!r})")
    if tp is Component:
        return _component(v, path)
    if isinstance(tp, type) and hasattr(tp, "__dataclass_fields__"):
        return _make(tp, v, path)
    if origin is list or tp is list:
        if not isinstance(v, list):
            raise ScenarioError(f"{path}: expected a list, got {_kind(v)}")
        return [_check(args[0], x, f"{path}.{i}") for i, x in enumerate(v)] if args else v
    if origin is dict or tp is dict:
        if not isinstance(v, dict):
            raise ScenarioError(f"{path}: expected a mapping, got {_kind(v)}")
        return {k: _check(args[1], x, f"{path}.{k}") for k, x in v.items()} if args else v
    if tp is float:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ScenarioError(f"{path}: expected a number, got {_kind(v)} ({v!r})")
        return v
    if tp is int:
        if isinstance(v, float) and v.is_integer():
            return int(v)
        if isinstance(v, bool) or not isinstance(v, int):
            raise ScenarioError(f"{path}: expected an integer, got {_kind(v)} ({v!r})")
        return v
    if tp in (str, bool) and not isinstance(v, tp):
        raise ScenarioError(f"{path}: expected {'a string' if tp is str else 'true or false'}, got {_kind(v)} ({v!r})")
    return v


def _join(path: str, k) -> str:
    return f"{path}.{k}" if path else str(k)


def _make(cls, d, path: str):
    if not isinstance(d, dict):
        raise ScenarioError(f"{path or 'scenario'}: expected a mapping, got {_kind(d)} ({d!r})")
    hints = typing.get_type_hints(cls)
    names = [f.name for f in fields(cls)]
    d = dict(d)
    if "options" in names and cls is not Component:  # free keys go to options
        d["options"] = {**d.get("options", {}), **{k: d.pop(k) for k in list(d) if k not in names}}
    for k in d:
        if k not in names:
            raise ScenarioError(f"{path or 'scenario'}: unknown key {k!r}{_hint(k, names)}")
    for f in fields(cls):
        if f.name not in d and f.default is MISSING and f.default_factory is MISSING:
            raise ScenarioError(f"{path or 'scenario'}: missing required key {f.name!r}")
    return cls(**{k: _check(hints[k], v, _join(path, k)) for k, v in d.items()})


def _component(v, path: str) -> Component:
    if isinstance(v, str):
        return Component(v)
    if not isinstance(v, dict) or "type" not in v:
        raise ScenarioError(f"{path}: expected a name or a mapping with 'type', got {v!r}")
    d = dict(v)
    t = d.pop("type")
    if not isinstance(t, str):
        raise ScenarioError(f"{path}.type: expected a name, got {t!r}")
    return Component(t, d)


def _accepts(fn) -> tuple[set, bool]:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return set(), True
    ps = sig.parameters.values()
    return {p.name for p in ps if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)}, \
        any(p.kind == p.VAR_KEYWORD for p in ps)


def _check_options(fn, options: dict, path: str, injected: tuple = ()) -> None:
    names, anything = _accepts(fn)
    if anything:
        return
    names -= set(injected)
    for k in options:
        base = k[:-5] if k.endswith("_file") and k not in names else k
        if base not in names:
            raise ScenarioError(f"{path}: {getattr(fn, '__name__', fn)} has no option {k!r}{_hint(k, sorted(names))}")


def _lookup(kind: str, name: str, path: str, aliases: tuple = ()):
    for n in (name, *(a.format(name) for a in aliases)):
        if registry.has(kind, n):
            return registry.get(kind, n)
    raise ScenarioError(f"{path}: no {kind} named {name!r}{_hint(name, registry.names(kind))}")


def _import(target: str, path: str):
    mod, _, attr = target.partition(":")
    try:
        m = importlib.import_module(mod)
    except ImportError as e:
        raise ScenarioError(f"{path}: cannot import {mod!r} ({e})") from None
    if not attr:
        return m
    obj = m
    for a in attr.split("."):
        if not hasattr(obj, a):
            raise ScenarioError(f"{path}: {mod} has no {attr!r}{_hint(a, [x for x in dir(obj) if not x.startswith('_')])}")
        obj = getattr(obj, a)
    return obj


def _import_plugin(p: str, base: Path, path: str) -> None:
    if p.endswith(".py"):
        f = (base / p).resolve()
        if not f.exists():
            raise ScenarioError(f"{path}: no file {f}")
        name = f"murmind_plugin_{f.stem}"
        if name in sys.modules:
            return
        spec = importlib.util.spec_from_file_location(name, f)
        m = importlib.util.module_from_spec(spec)
        sys.modules[name] = m
        spec.loader.exec_module(m)
    else:
        _import(p, path)


# ---- expressions -------------------------------------------------------------------------------
_FUNCS = {k: getattr(math, k) for k in ("sqrt", "sin", "cos", "tan", "atan2", "exp", "log", "log10", "radians",
                                        "degrees", "floor", "ceil", "hypot")}
_FUNCS.update(min=min, max=max, abs=abs, round=round, int=int, float=float, len=len)
_CONST = {"pi": math.pi, "e": math.e, "inf": math.inf}
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow, ast.USub: operator.neg,
        ast.UAdd: operator.pos, ast.Not: operator.not_, ast.Eq: operator.eq, ast.NotEq: operator.ne,
        ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge}


def evaluate(expr: str, names: dict, path: str = "expression"):
    """Value of an arithmetic expression over `names` (no attribute access, no other calls)."""
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError as e:
        raise ScenarioError(f"{path}: cannot parse {expr!r} ({e.msg})") from None

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and (n.value is None or isinstance(n.value, (int, float, str, bool))):
            return n.value
        if isinstance(n, ast.Name):
            if n.id in names:
                return names[n.id]
            if n.id in _CONST:
                return _CONST[n.id]
            raise ScenarioError(f"{path}: unknown name {n.id!r} in {expr!r}{_hint(n.id, [*names, *_CONST])}")
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand))
        if isinstance(n, ast.BoolOp):
            vals = [ev(x) for x in n.values]
            return all(vals) if isinstance(n.op, ast.And) else any(vals)
        if isinstance(n, ast.Compare) and all(type(o) in _OPS for o in n.ops):
            left = ev(n.left)
            for o, c in zip(n.ops, n.comparators):
                right = ev(c)
                if not _OPS[type(o)](left, right):
                    return False
                left = right
            return True
        if isinstance(n, ast.IfExp):
            return ev(n.body) if ev(n.test) else ev(n.orelse)
        if isinstance(n, (ast.List, ast.Tuple)):
            return [ev(x) for x in n.elts]
        if isinstance(n, ast.Subscript):
            return ev(n.value)[ev(n.slice)]
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and not n.keywords:
            if n.func.id not in _FUNCS:
                raise ScenarioError(f"{path}: unknown function {n.func.id!r}{_hint(n.func.id, _FUNCS)}")
            return _FUNCS[n.func.id](*[ev(a) for a in n.args])
        raise ScenarioError(f"{path}: {ast.unparse(n)!r} is not allowed in an expression")

    return ev(tree)


_FULL = re.compile(r"^\$\{(.*)\}$", re.S)
_PART = re.compile(r"\$\{(.*?)\}")


def _substitute(v, names: dict, path: str):
    if isinstance(v, dict):
        return {k: _substitute(x, names, f"{path}.{k}" if path else str(k)) for k, x in v.items()}
    if isinstance(v, list):
        return [_substitute(x, names, f"{path}.{i}") for i, x in enumerate(v)]
    if isinstance(v, str) and "${" in v:
        m = _FULL.match(v)
        if m:
            return evaluate(m.group(1), names, path)
        return _PART.sub(lambda mm: str(evaluate(mm.group(1), names, path)), v)
    return v


def resolve(raw: dict) -> tuple[dict, dict]:
    """Vars in order (each may use `seed` and earlier vars), then every ${expr} in the rest."""
    seed = raw.get("seed", 0)
    names = {"seed": seed}
    vs = raw.get("vars") or {}
    if not isinstance(vs, dict):
        raise ScenarioError("vars: expected a mapping")
    for k, v in vs.items():
        names[k] = _substitute(v, names, f"vars.{k}")
    out = {k: (v if k == "vars" else _substitute(v, names, k)) for k, v in raw.items()}
    out["vars"] = {k: names[k] for k in vs}
    return out, names


# ---- files and overrides -----------------------------------------------------------------------
def _yaml():
    try:
        import yaml
    except ImportError:
        raise ScenarioError("reading YAML needs PyYAML (pip install 'murmind[yaml]'); JSON files always work") from None

    class Loader(yaml.SafeLoader):
        pass

    # YAML 1.1 reads 1e-3 or 2.0e4 as strings; read them as numbers
    Loader.add_implicit_resolver("tag:yaml.org,2002:float", re.compile(
        r"^[-+]?(?:[0-9][0-9_]*(?:\.[0-9_]*)?|\.[0-9_]+)(?:[eE][-+]?[0-9]+)$|^[-+]?(?:[0-9][0-9_]*)\.[0-9_]*$"
        r"|^[-+]?\.[0-9_]+$|^[-+]?\.(?:inf|Inf|INF)$|^\.(?:nan|NaN|NAN)$"), list("-+0123456789."))
    return yaml, Loader


def read(path: str | Path) -> dict:
    p = Path(path)
    text = p.read_text()
    if p.suffix in (".yaml", ".yml"):
        yaml, loader = _yaml()
        d = yaml.load(text, Loader=loader)
    else:
        d = json.loads(text)
    if not isinstance(d, dict):
        raise ScenarioError(f"{p}: a scenario is a mapping at the top level")
    return d


def parse_value(s: str):
    """A command-line value: JSON if it parses (numbers, true, [1, 2], {...}), else the string."""
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        return {"none": None, "null": None}.get(s.lower(), s) if s.lower() in ("none", "null") else s


def _step_into(node, part: str, key: str, create: bool):
    if isinstance(node, list):
        if part.lstrip("-").isdigit():
            i = int(part)
            if not -len(node) <= i < len(node):
                raise ScenarioError(f"override {key!r}: no item {i} (the list has {len(node)})")
            return i
        named = [x.get("name") for x in node if isinstance(x, dict)]
        if part in named:
            return named.index(part)
        raise ScenarioError(f"override {key!r}: no item named {part!r}{_hint(part, [n for n in named if n])}")
    if isinstance(node, dict):
        if part not in node and create:
            node[part] = {}
        return part
    raise ScenarioError(f"override {key!r}: cannot go into {_kind(node)} at {part!r}")


def set_key(raw: dict, key: str, value) -> None:
    parts = key.split(".")
    node = raw
    for part in parts[:-1]:
        k = _step_into(node, part, key, True)
        if node[k] is None:
            node[k] = {}
        node = node[k]
    node[_step_into(node, parts[-1], key, False)] = value


def get_key(raw: dict, key: str, default=None):
    node = raw
    for part in key.split("."):
        try:
            node = node[_step_into(node, part, key, False)]
        except (ScenarioError, KeyError, TypeError):
            return default
    return node


# ---- scenario ----------------------------------------------------------------------------------
def load(src: str | Path | dict, overrides: dict | None = None) -> Scenario:
    """A scenario from a file (YAML or JSON) or a dict, with dotted-key overrides; validated."""
    if isinstance(src, dict):
        raw, base, source = copy.deepcopy(src), Path.cwd(), None
    else:
        raw, base, source = read(src), Path(src).resolve().parent, str(src)
    return Scenario(raw, base, source, overrides)


class Scenario:
    def __init__(self, raw: dict, base_dir: Path, source: str | None = None, overrides: dict | None = None):
        raw = copy.deepcopy(raw)
        for k, v in (overrides or {}).items():
            set_key(raw, k, v)
        self.raw, self.base_dir, self.source = raw, Path(base_dir), source
        _builtins()
        for i, p in enumerate(raw.get("plugins") or []):
            _import_plugin(p, self.base_dir, f"plugins.{i}")
        values, self.names = resolve(raw)
        self.spec: Spec = _make(Spec, values, "")
        _validate(self)

    @property
    def name(self) -> str:
        return self.spec.name

    def get(self, key: str, default=None):
        return get_key(self.raw, key, default)

    def with_overrides(self, overrides: dict) -> Scenario:
        return Scenario(self.raw, self.base_dir, self.source, overrides)

    def path(self, p: str) -> Path:
        return (self.base_dir / p) if not Path(p).is_absolute() else Path(p)

    def build(self, out: str | Path | None = None, write: bool = True) -> Run:
        """The world and everything attached to it. With `write`, the files of `outputs`, `record`,
        `cognition.log` and `lifecycle.log` go to `out` (default outputs.dir, else the current dir)."""
        return Run(self, out if out is not None else self.spec.outputs.dir, write)

    def task(self, keys=()) -> ScenarioTask:
        return ScenarioTask(self, keys)

    def run(self, out: str | Path | None = None, device: str | None = None, verbose: bool = False) -> dict:
        """Run once (murmind.bench.run) and return its time series and final numbers; with `out`, write them."""
        from murmind import bench

        out = out if out is not None else self.spec.outputs.dir
        task = ScenarioTask(self, (), out=out)
        r = bench.run(task, {}, seed=self.spec.seed, device=device or self.spec.world.get("device", "cuda:0"),
                      sample_every=self.spec.metrics.every, verbose=verbose)
        if out is not None:
            o = Path(out)
            o.mkdir(parents=True, exist_ok=True)
            with open(o / self.spec.outputs.metrics, "w") as f:
                for row in r["series"]:
                    f.write(json.dumps(row) + "\n")
            (o / self.spec.outputs.result).write_text(json.dumps({k: v for k, v in r.items() if k != "series"}, indent=1))
            (o / "scenario.json").write_text(json.dumps(self.raw, indent=1))
        return r


def _builtins() -> None:
    import murmind.inference  # noqa: F401  (registers backends)
    import murmind.models  # noqa: F401  (formatters, parsers)
    import murmind.scenes  # noqa: F401
    import murmind.sensors  # noqa: F401
    import murmind.world  # noqa: F401  (skills, ecology)


def _skill(ref, path: str):
    from murmind import skillkit

    name = ref if isinstance(ref, str) else ref.name
    try:
        return skillkit.get(name)
    except skillkit.SkillError:
        raise ScenarioError(f"{path}: unknown skill {name!r}{_hint(name, list(skillkit.REGISTRY))}") from None


def _walk_groups(spec: Spec):
    """(path, group or subset, depth) for every group and subset, depth first."""
    def sub(s, path, depth):
        yield path, s, depth
        for j, c in enumerate(s.subsets):
            yield from sub(c, f"{path}.subsets.{j}", depth + 1)
    for i, g in enumerate(spec.agents):
        yield from sub(g, f"agents.{i}", 0)


def _validate(sc: Scenario) -> None:
    from murmind import skillkit
    from murmind.ecology import EcologyConfig
    from murmind.world import WorldConfig

    s = sc.spec
    world_keys = [f.name for f in fields(WorldConfig) if f.name not in ("seed", "ecology")]
    for k in s.world:
        if k not in world_keys:
            raise ScenarioError(f"world: unknown key {k!r}{_hint(k, world_keys)}")
    if "half_size" not in s.world:
        raise ScenarioError("world: missing required key 'half_size'")
    if s.ecology is not None:
        _check_options(EcologyConfig, s.ecology, "ecology")
    if s.duration <= 0:
        raise ScenarioError("duration: must be positive")
    if not s.agents:
        raise ScenarioError("agents: at least one group is needed")
    env = s.environment
    if env.scene is not None:
        _check_options(_lookup("scene", env.scene.type, "environment.scene.type"), env.scene.options,
                       "environment.scene", ("half_size",))
    if env.resources is not None:
        _check_options(_lookup("field", env.resources.type, "environment.resources.type", ("{}_resources",)),
                       env.resources.options, "environment.resources", ("half_size",))
    for name, f in s.fields.items():
        _check_options(_lookup("field", f.type, f"fields.{name}.type", ("{}_resources",)), f.options, f"fields.{name}",
                       ("half_size",))
    for i, p in enumerate(s.skills.presets):
        _check_options(skillkit.preset, p, f"skills.presets.{i}")
        skillkit.preset(**p)
    for i, c in enumerate(s.skills.composites):
        _check_options(skillkit.composite, c, f"skills.composites.{i}")
        skillkit.composite(**c)
    for i, lib in enumerate(s.skills.library):
        skillkit.load_library(str(sc.path(lib)))
    names = set()
    for path, g, depth in _walk_groups(s):
        if depth == 0:
            if g.alive is not None and not 0 <= g.alive <= g.count:
                raise ScenarioError(f"{path}.alive: must be between 0 and count ({g.count})")
            if g.placement.shape not in ("uniform", "disc", "free", "points"):
                raise ScenarioError(f"{path}.placement.shape: {g.placement.shape!r}{_hint(g.placement.shape, ['uniform', 'disc', 'free', 'points'])}")
        else:
            if (g.count is None) == (g.fraction is None):
                raise ScenarioError(f"{path}: give count or fraction")
            if g.fraction is not None and depth > 1:
                raise ScenarioError(f"{path}: fraction subsets only directly under a group")
            if g.select not in ("random", "first"):
                raise ScenarioError(f"{path}.select: {g.select!r}{_hint(g.select, ['random', 'first'])}")
            _check_options(Body, g.body, f"{path}.body")
        name = g.name
        if name is not None:
            if name in names:
                raise ScenarioError(f"{path}.name: {name!r} is used twice")
            names.add(name)
        if g.skill is not None:
            spec = _skill(g.skill, f"{path}.skill")
            if isinstance(g.skill, SkillRef):
                if isinstance(g.skill.params, dict) and "sample" not in g.skill.params:
                    bad = sorted(set(g.skill.params) - set(spec.runs.params))
                    if bad:
                        raise ScenarioError(f"{path}.skill.params: {spec.runs.name} has no parameter {bad[0]!r}"
                                            f"{_hint(bad[0], spec.runs.params)}")
                if g.skill.params == "genome" and s.lifecycle is None:
                    raise ScenarioError(f"{path}.skill.params: 'genome' needs a lifecycle section")
                if isinstance(g.skill.params, str) and g.skill.params != "genome":
                    raise ScenarioError(f"{path}.skill.params: expected a list, a mapping or 'genome'")
                if depth and isinstance(g.skill.params, (str, dict)) and (g.skill.params == "genome" or "sample" in g.skill.params):
                    raise ScenarioError(f"{path}.skill.params: random initial parameters only for whole groups")
        for j, x in enumerate(g.sensors):
            _sensor_component(x, f"{path}.sensors.{j}", group=True)
        if g.controller is not None:
            _validate_controller(sc, g.controller, f"{path}.controller")
    for j, x in enumerate(s.sensors):
        c = _sensor_component(x, f"sensors.{j}")
        for a in c.options.get("agents") or []:
            if a not in names:
                raise ScenarioError(f"sensors.{j}.agents: no group or subset {a!r}{_hint(a, names)}")
    for k, b in s.backends.items():
        _check_options(_lookup("backend", b.type, f"backends.{k}.type"), b.options, f"backends.{k}")
    for j, m in enumerate(s.metrics.log):
        c = _check(Component, m, f"metrics.log.{j}")
        _check_options(_lookup("metric", c.type, f"metrics.log.{j}"), c.options, f"metrics.log.{j}", ("run",))
    for j, f in enumerate(s.failures):
        if f.action not in ("stop", "kill"):
            raise ScenarioError(f"failures.{j}.action: {f.action!r}{_hint(f.action, ['stop', 'kill'])}")
        for a in f.agents or []:
            if a not in names:
                raise ScenarioError(f"failures.{j}.agents: no group or subset {a!r}{_hint(a, names)}")
    if s.cognition is not None:
        from murmind.comm import ChannelConfig

        if s.cognition.channel is not None:
            _check_options(ChannelConfig, s.cognition.channel, "cognition.channel")
        if s.cognition.mode not in ("async", "sync"):
            raise ScenarioError(f"cognition.mode: {s.cognition.mode!r}{_hint(s.cognition.mode, ['async', 'sync'])}")
        for k in s.cognition.skill_defaults:
            _skill(k, f"cognition.skill_defaults.{k}")
    if s.lifecycle is not None:
        _skill(s.lifecycle.skill, "lifecycle.skill")
    for j, h in enumerate(s.hooks):
        _hook_target(sc, h, f"hooks.{j}")


def _sensor_component(x, path: str, group: bool = False) -> Component:
    c = _check(Component, x, path)
    opts = dict(c.options)
    place = {k: opts.pop(k) for k in ("agents", "types") if k in opts}
    if group and place:
        raise ScenarioError(f"{path}: agents and types only in the top-level sensors list")
    _check_options(_lookup("sensor", c.type, f"{path}.type"), opts, path)
    return c


def _validate_controller(sc: Scenario, c: Controller, path: str) -> None:
    if c.type == "rule":
        if (c.call is None) == (c.skill is None):
            raise ScenarioError(f"{path}: a rule controller needs call or skill")
        if c.call:
            _import(c.call, f"{path}.call")
        if c.skill:
            _skill(c.skill, f"{path}.skill")
    elif c.type == "model":
        if c.backend is None:
            raise ScenarioError(f"{path}.backend: a model controller needs a backend")
        if isinstance(c.backend, str):
            if c.backend not in sc.spec.backends:
                raise ScenarioError(f"{path}.backend: no backend {c.backend!r} in backends{_hint(c.backend, sc.spec.backends)}")
        else:
            _check_options(_lookup("backend", c.backend.type, f"{path}.backend.type"), c.backend.options, f"{path}.backend")
        if c.formatter is not None:
            _check_options(_lookup("formatter", c.formatter.type, f"{path}.formatter.type"), c.formatter.options,
                           f"{path}.formatter")
        if c.parser is not None:
            _check_options(_lookup("parser", c.parser.type, f"{path}.parser.type"), c.parser.options, f"{path}.parser")
    else:
        raise ScenarioError(f"{path}.type: {c.type!r}{_hint(c.type, ['model', 'rule'])}")


def _hook_target(sc: Scenario, h, path: str):
    target, opts = (h, {}) if isinstance(h, str) else (h.get("call"), {k: v for k, v in h.items() if k != "call"})
    if not isinstance(target, str):
        raise ScenarioError(f"{path}: expected 'module', 'module:factory' or {{call: ..., options}}")
    if target.endswith(".py") or (":" in target and target.split(":")[0].endswith(".py")):
        file, _, attr = target.partition(":")
        _import_plugin(file, sc.base_dir, path)
        obj = sys.modules[f"murmind_plugin_{Path(file).stem}"]
        if attr:
            obj = getattr(obj, attr)
    else:
        obj = _import(target, path)
    if not isinstance(obj, types.ModuleType):
        _check_options(obj, opts, path, ("run",))
    return obj, opts


# ---- building ----------------------------------------------------------------------------------
def _resolve_options(sc: Scenario, opts: dict, rng) -> dict:
    """Options with {call: ...} / {ref: ...} objects made and <name>_file read."""

    def make(v, path):
        if isinstance(v, dict) and "call" in v:
            fn = _import(v["call"], path)
            kw = {k: make(x, f"{path}.{k}") for k, x in v.items() if k != "call"}
            names, _ = _accepts(fn)
            if "rng" in names and "rng" not in kw:
                kw["rng"] = rng
            return fn(**kw)
        if isinstance(v, dict) and set(v) == {"ref"}:
            return _import(v["ref"], path)
        if isinstance(v, dict):
            return {k: make(x, f"{path}.{k}") for k, x in v.items()}
        if isinstance(v, list):
            return [make(x, path) for x in v]
        return v

    out = {}
    for k, v in opts.items():
        if k.endswith("_file") and isinstance(v, str):
            text = sc.path(v).read_text()
            out[k[:-5]] = text[:-1] if text.endswith("\n") else text
        else:
            out[k] = make(v, k)
    return out


def _with_injected(fn, opts: dict, **values) -> dict:
    names, anything = _accepts(fn)
    return {**{k: v for k, v in values.items() if (k in names or anything) and k not in opts}, **opts}


class Run:
    """A built scenario: the world and what is attached to it. Hooks and metrics get this object.

    world, scene, env, rng (the scenario's generator), groups (name -> agent ids), sensors (name ->
    Sensor), backends (name -> backend), cognition, lifecycle, recorder, resources (ResourceField
    or None), vars (resolved), spec, scenario, out (output dir or None).
    """

    def __init__(self, sc: Scenario, out, write: bool = True):
        from murmind import skillkit
        from murmind.ecology import EcologyConfig
        from murmind.environment import Environment as Env, nav_fields
        from murmind.scenes import Scene, open_arena
        from murmind.world import World, WorldConfig

        s = sc.spec
        self.scenario, self.spec, self.vars = sc, s, dict(sc.names)
        self.out = Path(out) if out is not None and write else None
        self.write = write
        self.seed = seed = s.seed
        self.rng = rng = np.random.default_rng(seed)
        half = s.world["half_size"]
        env = s.environment
        if env.scene is not None:
            gen = registry.get("scene", env.scene.type)
            self.scene = gen(**_with_injected(gen, _resolve_options(sc, env.scene.options, rng), half_size=half, seed=seed))
        else:
            self.scene = open_arena(half)
        boxes = self.scene.env.boxes
        if env.boxes:
            boxes = np.concatenate([boxes, np.asarray(env.boxes, np.float32).reshape(-1, 4)])
            self.scene = Scene(half, Env(boxes=boxes), {**self.scene.params, "boxes": env.boxes})
        self.resources = None
        if env.resources is not None:
            gen = _lookup("field", env.resources.type, "", ("{}_resources",))
            self.resources = gen(**_with_injected(gen, _resolve_options(sc, env.resources.options, rng), half_size=half,
                                                  seed=seed))
        nav = None
        if env.navigation is not None:
            nav = nav_fields(half, boxes, **env.navigation)
        self.env = Env(boxes=boxes, active=self.scene.env.active if not env.boxes else None, fields=nav,
                       resources=self.resources)

        agents, members, plan = self._place(sc, half)
        cfg = WorldConfig(**{**s.world, "seed": seed,
                             "ecology": EcologyConfig(**s.ecology) if s.ecology is not None else None})
        self.world = world = World(cfg, agents, self.env)
        self.groups = members
        self._fields(sc)
        for ids, skill, params in plan["skills"]:
            world.set_skill(ids, skill, params)
        for ids in plan["dead"]:
            world.kill(ids)

        self.sensors = {}
        masks: dict = {}
        order = [(x, None) for x in s.sensors] + plan["sensors"]
        made: dict = {}
        for x, ids in order:
            c = _check(Component, x, "sensor")
            opts = dict(c.options)
            on, tps = opts.pop("agents", None), opts.pop("types", None)
            opts = _resolve_options(sc, opts, rng)
            if isinstance(opts.get("noise"), dict):
                from murmind.sensors import GaussianNoise

                opts["noise"] = GaussianNoise(**opts["noise"])
            key = opts.get("name", c.type)
            m = np.zeros(world.n, bool)
            if ids is not None:
                m[ids] = True
            if on:
                for a in on:
                    m[members[a]] = True
            if tps is not None:
                m |= np.isin(world.type_id, np.asarray(tps))
            if ids is None and not on and tps is None:
                m[:] = True
            if key in made:
                if made[key] != (c.type, opts):
                    raise ScenarioError(f"sensor {key!r} is declared twice with different options")
                masks[key] |= m
            else:
                made[key] = (c.type, opts)
                masks[key] = m
        for key, (t, opts) in made.items():
            sensor = world.add_sensor(t, agents=np.nonzero(masks[key])[0], **opts)
            self.sensors[sensor.name] = sensor

        self.lifecycle = None
        if s.lifecycle is not None:
            self.lifecycle = self._lifecycle(sc)
        self.backends, self.cognition = {}, None
        if plan["controllers"] or s.cognition is not None:
            self._cognition(sc, plan)
        self.recorder = None
        if s.record is not None and write:
            from murmind.recording import Recorder

            extra = {}
            for name in s.record.sensors:
                extra.update(self.sensors[name].record_fields())
            self.recorder = Recorder(world, self._file(s.record.path), fps=s.record.fps, fields=s.record.fields,
                                     extra=extra or None, info={"scenario": s.name, "seed": seed, "vars": s.vars,
                                                                "source": sc.source, "scene": self.scene.params})
        self.metrics = [(registry.get("metric", c.type), c.options)
                        for c in (_check(Component, m, "metric") for m in s.metrics.log)]
        self.hooks = []
        for j, h in enumerate(s.hooks):
            obj, opts = _hook_target(sc, h, f"hooks.{j}")
            self.hooks.append(obj if isinstance(obj, types.ModuleType) else obj(self, **_resolve_options(sc, opts, rng)))
        self._skillkit = skillkit

    def _file(self, p: str) -> str:
        if self.out is None:
            return p
        self.out.mkdir(parents=True, exist_ok=True)
        return str(self.out / p) if not Path(p).is_absolute() else p

    # -- agents
    def _place(self, sc: Scenario, half: float):
        from murmind.world import AgentSpec

        s, rng = sc.spec, self.rng
        pos, cols = [], {k: [] for k in ("radius", "mass", "sense_radius", "turn_rate", "k_nearest", "type_id")}
        members: dict[str, np.ndarray] = {}
        plan = {"skills": [], "dead": [], "sensors": [], "controllers": [], "memory": []}
        off = 0
        for gi, g in enumerate(s.agents):
            n = g.count
            ids = np.arange(off, off + n)
            body = {k: np.full(n, getattr(g.body, k), np.float64) for k in ("radius", "mass", "sense_radius", "turn_rate")}
            body["k_nearest"] = np.full(n, g.body.k_nearest, np.int64)
            body["type_id"] = np.full(n, gi if g.type_id is None else g.type_id, np.int64)
            local: dict[int, np.ndarray] = {}
            for j, sub in enumerate(g.subsets):  # 1. fraction subsets, before the placement
                if sub.fraction is not None:
                    local[id(sub)] = np.nonzero(rng.random(n) < sub.fraction)[0]
            alive = n if g.alive is None else g.alive
            params = g.skill.params if isinstance(g.skill, SkillRef) else None
            if params == "genome" or (isinstance(params, dict) and "sample" in params):  # 2. initial parameters
                if params == "genome":
                    traits = self._genome(sc).random(alive, rng)
                else:
                    pool = np.load(sc.path(params["sample"]))[params.get("key", "params")]
                    traits = pool[rng.integers(0, len(pool), alive)]
                params = np.zeros((n, traits.shape[1]), np.float32)
                params[:alive] = traits
            pos.append(self._positions(g.placement, n, half))  # 3. placement

            def subsets(parent_local, subs):  # 4. count subsets, in declaration order, depth first
                for sub in subs:
                    if sub.count is not None:
                        if sub.count > len(parent_local):
                            raise ScenarioError(f"subset {sub.name!r}: count {sub.count} exceeds its parent ({len(parent_local)})")
                        pick = rng.choice(len(parent_local), sub.count, replace=False) if sub.select == "random" \
                            else np.arange(sub.count)
                        local[id(sub)] = parent_local[pick]
                    subsets(local[id(sub)], sub.subsets)

            subsets(np.arange(n), g.subsets)
            gname = g.name or f"group{gi}"
            members[gname] = ids
            ctrl = [(np.arange(n), g.controller, g.memory)]
            skill = [(np.arange(n), g.skill, params)]
            sens = [(np.arange(n), x) for x in g.sensors]

            def apply(subs):
                for sub in subs:
                    loc = local[id(sub)]
                    if sub.type_id is not None:
                        body["type_id"][loc] = sub.type_id
                    for k, v in sub.body.items():
                        body[k][loc] = v
                    members[sub.name] = ids[loc]
                    if sub.skill is not None:
                        skill.append((loc, sub.skill, sub.skill.params if isinstance(sub.skill, SkillRef) else None))
                    if sub.controller is not None or sub.memory is not None:
                        ctrl.append((loc, sub.controller, sub.memory))
                    sens.extend((loc, x) for x in sub.sensors)
                    apply(sub.subsets)

            apply(g.subsets)
            for loc, sk, p in skill:
                plan["skills"].append((ids[loc], sk.name if isinstance(sk, SkillRef) else sk,
                                       p[loc] if isinstance(p, np.ndarray) else p))
            if alive < n:
                plan["dead"].append(ids[alive:])
            plan["sensors"].extend((x, ids[loc]) for loc, x in sens)
            for loc, c, mem in ctrl:
                if c is not None:
                    plan["controllers"].append((ids[loc], c))
                if mem is not None:
                    plan["memory"].append((ids[loc], mem))
            for k in cols:
                cols[k].append(body[k])
            off += n
        c = {k: np.concatenate(v) for k, v in cols.items()}
        spec = AgentSpec(pos=np.concatenate(pos), radius=c["radius"], mass=c["mass"], sense_radius=c["sense_radius"],
                         turn_rate=c["turn_rate"], k_nearest=c["k_nearest"], type_id=c["type_id"])
        return spec, members, plan

    def _positions(self, p: Placement, n: int, half: float) -> np.ndarray:
        rng = self.rng
        if p.shape == "uniform":
            if p.box is None:
                return rng.uniform(-p.extent * half, p.extent * half, (n, 2))
            x0, y0, x1, y1 = p.box
            if x0 == y0 and x1 == y1:
                return rng.uniform(x0, x1, (n, 2))
            return rng.uniform([x0, y0], [x1, y1], (n, 2))
        if p.shape == "disc":
            if p.radius is None:
                raise ScenarioError("placement disc: needs radius")
            a = rng.uniform(0, 2 * np.pi, n)
            rad = p.radius * np.sqrt(rng.uniform(0, 1, n))
            return np.asarray(p.center, float) + np.c_[rad * np.cos(a), rad * np.sin(a)]
        if p.shape == "free":
            region = tuple(p.box) if p.box is not None else ((*p.center, p.radius) if p.radius is not None else None)
            return self.scene.sample_free(n, rng, region, clearance=p.clearance)
        pts = np.load(self.scenario.path(p.points)) if isinstance(p.points, str) else np.asarray(p.points, float)
        if pts.shape != (n, 2):
            raise ScenarioError(f"placement points: expected ({n}, 2), got {pts.shape}")
        return pts

    def _fields(self, sc: Scenario) -> None:
        from murmind.ecology import ResourceField
        from murmind.fields import FieldGrid

        half = sc.spec.world["half_size"]
        for name, f in sc.spec.fields.items():
            gen = _lookup("field", f.type, "", ("{}_resources",))
            v = gen(**_with_injected(gen, _resolve_options(sc, f.options, self.rng), half_size=half, seed=self.seed))
            if isinstance(v, ResourceField):
                cap = np.asarray(v.capacity, np.float32)
                self.world.add_field(name, FieldGrid(v.origin, v.cell, cap.shape), cap, update=v.update,
                                     update_hz=f.update_hz or v.update_hz, writable=f.writable, description=f.description)
            else:
                v = np.asarray(v, np.float32)
                self.world.add_field(name, FieldGrid.arena(half, f.cell), v, writable=f.writable,
                                     description=f.description)

    def _genome(self, sc: Scenario):
        from murmind.evolution import forage_genome

        g = sc.spec.lifecycle.genome
        if not hasattr(self, "genome"):
            if g == "forage":
                self.genome = forage_genome()
            elif isinstance(g, dict):
                self.genome = _resolve_options(sc, {"g": g}, self.rng)["g"]
            else:
                self.genome = _import(g, "lifecycle.genome")()
        return self.genome

    def _lifecycle(self, sc: Scenario):
        from murmind.evolution import Lifecycle

        lc = sc.spec.lifecycle
        rep = lc.reproduce
        if isinstance(rep, str):
            rep = _import(rep, "lifecycle.reproduce")
        elif isinstance(rep, dict):
            rep = _resolve_options(sc, {"r": rep}, self.rng)["r"]
        log = None
        if lc.log and self.write:
            log = self._file("births.jsonl" if lc.log is True else lc.log)
        return Lifecycle(self.world, self._genome(sc), skill=self._skillkit_id(lc.skill), reproduce_at=lc.reproduce_at,
                         birth_radius=lc.birth_radius, rate_hz=lc.rate_hz, reproduce=rep, log_path=log, seed=self.seed)

    @staticmethod
    def _skillkit_id(name):
        from murmind import skillkit
        from murmind.skills import Skill

        sid = skillkit.get(name).runs.id
        try:
            return Skill(sid)
        except ValueError:
            return sid

    def _backend(self, sc: Scenario, c: Component):
        fn = registry.get("backend", c.type)
        return fn(**_resolve_options(sc, c.options, self.rng))

    def _cognition(self, sc: Scenario, plan: dict) -> None:
        from murmind.agents import Decision, RuleController, SkillCall
        from murmind.cognition import Cognition, CognitionConfig
        from murmind.comm import ChannelConfig, LocalChannel
        from murmind.inference import ModelController, parse_json_decision

        cs = sc.spec.cognition or Cognition()
        for k, b in sc.spec.backends.items():
            self.backends[k] = self._backend(sc, b)
        ctrls, first, made = [], None, {}
        for ids, c in plan["controllers"]:
            key = id(c)
            if key not in made:
                if c.type == "rule":
                    if c.call:
                        fn = _import(c.call, "controller.call")
                    else:
                        fn = (lambda name: lambda i, e, o: Decision([SkillCall(name)]))(c.skill)
                    made[key] = RuleController(fn)
                else:
                    if isinstance(c.backend, str):
                        b = self.backends[c.backend]
                    else:
                        b = self.backends[f"_{len(self.backends)}"] = self._backend(sc, c.backend)
                    first = first or b
                    fc = c.formatter or Component("json")
                    fmt = registry.get("formatter", fc.type)(**_resolve_options(sc, fc.options, self.rng))
                    parse = parse_json_decision if c.parser is None else \
                        registry.get("parser", c.parser.type)(**_resolve_options(sc, c.parser.options, self.rng))
                    made[key] = ModelController(b, fmt, max_tokens=c.max_tokens, parse=parse, model=c.model,
                                                version=c.version, name=c.name)
            ctrls.append((ids, made[key]))
        own = np.full(self.world.n, -1)
        for k, (ids, _) in enumerate(ctrls):
            own[ids] = k
        objs = [c for _, c in ctrls]
        controllers = [(np.nonzero(own == k)[0], objs[k]) for k in range(len(objs)) if (own == k).any()]
        log = None
        if cs.log and self.write:
            log = self._file("decisions.jsonl" if cs.log is True else cs.log)
        cfg = CognitionConfig(mode=cs.mode, check_hz=cs.check_hz, heartbeat=cs.heartbeat, heartbeat_max=cs.heartbeat_max,
                              heartbeat_growth=cs.heartbeat_growth, cooldown=cs.cooldown,
                              neighbor_change=cs.neighbor_change, max_retries=cs.max_retries,
                              max_neighbors_in_obs=cs.max_neighbors_in_obs, log_path=log)
        channel = LocalChannel(self.world.n, ChannelConfig(**cs.channel), seed=self.seed) if cs.channel is not None else None
        obs = {}
        for name in cs.observe_sensors:
            sen = self.sensors[name]
            obs[name] = getattr(sen, "describe", None) or getattr(sen, "received", None) or \
                (lambda i, sen=sen: [{k: np.asarray(v).tolist() for k, v in sen.readings(i).items()}])
        self.cognition = cog = Cognition(self.world, controllers, cfg, gateway=first, channel=channel,
                                         max_speed=cs.max_speed, skill_defaults=cs.skill_defaults, sensors=obs or None)
        for ids, mem in plan["memory"]:
            for i in ids:
                cog.memory[i].update(copy.deepcopy(mem))

    # -- measuring and closing
    def sample(self) -> dict:
        row = {}
        for fn, opts in self.metrics:
            row.update(fn(self, **opts))
        for h in self.hooks:
            if hasattr(h, "sample"):
                row.update(h.sample(self) or {})
        return row

    def results(self) -> dict:
        """Final numbers from the hooks."""
        out = {}
        for h in self.hooks:
            if hasattr(h, "result"):
                out.update(h.result(self) or {})
        return out

    def close(self) -> None:
        for h in self.hooks:
            if hasattr(h, "close"):
                h.close(self)
        if self.write and self.out is not None:
            if self.spec.outputs.state:
                np.savez_compressed(self._file("state.npz"), time=self.world.time, **self.world.agent_state())
            if self.spec.outputs.skills:
                self._skillkit.save_library(self._file("skills.jsonl"))
        if self.cognition is not None:
            self.cognition.close()
        for b in self.backends.values():
            if hasattr(b, "close"):
                b.close()
        if self.lifecycle is not None:
            self.lifecycle.close()
        if self.recorder is not None:
            self.recorder.close()


# ---- running (through murmind.bench) -----------------------------------------------------------
_REDUCE = {"last": lambda v: v[-1], "first": lambda v: v[0], "mean": np.mean, "max": max, "min": min,
           "tail_mean": lambda v: float(np.mean(v[int(len(v) * 0.75):]))}


def _summary(series: list[dict], spec: dict) -> dict:
    keys = []
    for r in series:
        keys += [k for k, v in r.items() if k != "t" and isinstance(v, (int, float)) and not isinstance(v, bool) and k not in keys]
    if not spec:
        return {k: next((r[k] for r in reversed(series) if k in r), None) for k in keys}
    out = {}
    for name, how in spec.items():
        d = {"metric": name, "reduce": how} if isinstance(how, str) else {"metric": name, **how}
        vals = [(r["t"], r[d["metric"]]) for r in series if isinstance(r.get(d["metric"]), (int, float))]
        if "time_to" in d:
            out[name] = next((t for t, v in vals if v >= d["time_to"]), None)
        elif vals:
            out[name] = float(_REDUCE[d.get("reduce", "last")]([v for _, v in vals]))
        else:
            out[name] = None
    return out


class ScenarioTask:
    """A scenario as a murmind.bench Task: `defaults` are the given dotted keys, so bench.sweep can
    vary them (resumable, with seeds) and bench.summarize reduce them (mean and 95% interval)."""

    description = ""

    def __init__(self, scenario: Scenario, keys=(), out=None):
        self.scenario = scenario
        self.name = scenario.name
        self.description = scenario.spec.description
        self.defaults = {k: scenario.get(k) for k in keys}
        self.out = out

    def build(self, p: dict, seed: int, device: str):
        from murmind.bench import Episode

        if p.get("fail_fraction"):
            raise ScenarioError("give failures in the scenario (failures: [{at, fraction}]), not fail_fraction")
        ov = {k: v for k, v in p.items() if k not in ("fail_fraction", "fail_at")}
        sc = self.scenario.with_overrides({**ov, "seed": seed, "world.device": device})
        run = sc.build(self.out, write=self.out is not None)
        s, world = sc.spec, run.world
        hz = world.cfg.physics_hz
        every = max(1, int(round(s.metrics.every * hz)))
        end = int(round(s.duration * hz))
        hooks = [(h, max(1, int(round(h.every * hz)))) for h in run.hooks if getattr(h, "every", None) and hasattr(h, "on_step")]
        frng = np.random.default_rng(seed + 7919)
        fails = sorted(((int(round(f.at * hz)), f) for f in s.failures), key=lambda x: x[0])
        ecology = s.ecology is not None
        holder = {}

        def fail(f) -> None:
            pool = np.concatenate([run.groups[a] for a in f.agents]) if f.agents else np.arange(world.n)
            ids = frng.choice(pool, int(round(f.fraction * len(pool))), replace=False)
            if f.action == "kill":
                world.kill(ids)
            else:
                world.set_skill(ids, "stop", [])

        def step(dt: float) -> None:  # to the next measurement time, so measurements fall on multiples of `every`
            target = min((world.tick // every + 1) * every, end)
            while world.tick < target:
                stops = [target] + [(world.tick // k + 1) * k for _, k in hooks] + [t for t, _ in fails if t > world.tick]
                world.step(min(stops) - world.tick)
                for h, k in hooks:
                    if world.tick % k == 0:
                        h.on_step(run)
                while fails and fails[0][0] <= world.tick:
                    fail(fails.pop(0)[1])
            if ecology and world.n_alive == 0:
                holder["ep"].seconds = world.time  # extinct: stop here

        def summarize(series):  # bench.run calls it before close
            return {**_summary(series, s.metrics.summary), **run.results()}

        ep = Episode(world, s.duration, run.sample, summarize, step=step, close=run.close,
                     info={"scenario": s.name, "scene": run.scene.params, "source": sc.source})
        holder["ep"] = ep
        self.last_run = run
        return ep


# ---- built-in metrics --------------------------------------------------------------------------
@registry.register("metric", "order")
def order(run) -> dict:
    """Polarization, local order, mean speed and the number alive (World.observe)."""
    return run.world.observe()


@registry.register("metric", "groups")
def groups(run, link: float = 1.6, angle: float | None = None, min_size: int = 5) -> dict:
    """Groups: neighbors closer than `link` heading within `angle` degrees (default 45) of each other."""
    from murmind.groups import group_labels, group_stats

    w = run.world
    cap = w.cfg.neighbor_capacity
    a = np.pi / 4 if angle is None else np.deg2rad(angle)
    lab = group_labels(w.pos.numpy()[:, :2], w.heading.numpy()[:, :2], w.nbr.numpy().reshape(-1, cap),
                       w.nbr_count.numpy(), link, a)
    return group_stats(lab, min_size, w.alive.numpy())


@registry.register("metric", "lifecycle")
def lifecycle(run) -> dict:
    """Population, births, deaths and the traits of the living (evolution.Lifecycle.stats)."""
    return run.lifecycle.stats() if run.lifecycle is not None else {}


@registry.register("metric", "food")
def food(run) -> dict:
    """Share of the living on a cell with food, capacity where they stand over the mean, resource left."""
    res, w = run.resources, run.world
    if res is None:
        return {}
    alive = w.alive.numpy().astype(bool)
    on_food = food_index = 0.0
    if alive.any():
        xy = w.pos.numpy()[alive, :2]
        c = np.clip(((xy - np.array(res.origin)) / res.cell).astype(int), 0, res.capacity.shape[0] - 1)
        here = res.capacity[c[:, 1], c[:, 0]]
        on_food = float((here > 0).mean())
        food_index = float(here.mean() / res.capacity.mean())
    return {"on_food": on_food, "food_index": food_index, "resource_left": float(w.res.numpy().sum() / res.total)}


@registry.register("metric", "goal")
def goal(run, target: list, radius: float, prefix: str = "") -> dict:
    """Share of agents within `radius` of `target` and the median distance to it."""
    d = np.linalg.norm(run.world.pos.numpy()[:, :2] - np.asarray(target, float), axis=1)
    return {f"{prefix}at_goal": float(np.mean(d < radius)), f"{prefix}median_dist": float(np.median(d))}


@registry.register("metric", "cognition")
def cognition(run, memory_key: str | None = None) -> dict:
    """Decisions, wakes, invalid answers, pending requests, messages; with memory_key, the share of
    controlled agents whose memory holds it."""
    cog = run.cognition
    if cog is None:
        return {}
    out = {**{k: v for k, v in cog.stats.items() if k != "by_event"}, "pending": len(cog.pending)}
    if cog.channel is not None:
        out["messages"] = cog.channel.stats["messages"]
    if memory_key:
        out[f"memory_{memory_key}"] = sum(1 for i in cog.ids if memory_key in cog.memory[i]) / max(1, len(cog.ids))
    return out


# ---- schema reference --------------------------------------------------------------------------
def reference() -> str:
    """The schema as Markdown tables, generated from the dataclasses above."""
    hints_name = {Spec: "top level", Environment: "environment", FieldSpec: "fields.<name>", Group: "agents[]",
                  Body: "agents[].body", Placement: "agents[].placement", SkillRef: "skill (mapping form)",
                  Subset: "agents[].subsets[]", Controller: "controller", Skills: "skills", Cognition: "cognition",
                  Lifecycle: "lifecycle", Metrics: "metrics", Record: "record", Failure: "failures[]", Outputs: "outputs"}
    out = []
    for cls, title in hints_name.items():
        out.append(f"#### {title}\n\n| key | type | default | |\n|---|---|---|---|")
        hints = typing.get_type_hints(cls)
        for f in fields(cls):
            if f.default is not MISSING:
                d = json.dumps(f.default)
            elif f.default_factory is not MISSING:
                v = f.default_factory()
                d = "{}" if hasattr(v, "__dataclass_fields__") else json.dumps(v)
            else:
                d = "required"
            t = _tname(hints[f.name]).replace("murmind.scenario.", "").replace("NoneType", "null").replace("|", "or")
            out.append(f"| `{f.name}` | {t} | {d} | {f.metadata.get('doc', '')} |")
        out.append("")
    return "\n".join(out)
