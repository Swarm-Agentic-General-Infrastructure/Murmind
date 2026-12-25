"""Pluggable skills: a skill is a Warp function with declared parameters and inputs.

    @skill(name="graze", params={"speed": (0.0, 2.0, 0.5), "noise": (0.0, 1.0, 0.3)}, inputs=["field:food"],
           description="Walk up the local food gradient.")
    def graze(i: int, ctx: SkillContext, p: Params, food: FieldView):
        ...
        return v_des, RUNNING

The function gets the agent index, a SkillContext (the agent's own state and its neighbor list),
a struct `p` with one field per declared parameter, and one argument per declared input. Inputs
are bound by name through `register_input`: "field:<name>" (a FieldView, murmind.fields),
"vfield:<name>" (a FieldView2), "sensor:<sensor>.<output>" (a sensor's array, typed by the skill's own
annotation; also the inputs a skill writes, e.g. "sensor:rab.tx"). What a skill has not declared does
not reach it, which keeps skills local. It returns the desired velocity and a status (RUNNING,
DONE, FAILED); the body's turn-rate limit is applied after it.

Every skill is compiled into its own kernel (generated from the declaration and cached by Warp),
launched over all agents and acting only on the agents that run it. The World launches the
kernels of the skills that some agent is running, inside its CUDA graph, and recaptures the graph
when that set changes. Parameters are stored per agent in one row of `World.params` that is as
wide as the widest registered skill (at least 8 floats).

The same declarations give the model side: `validate_call` turns a model's skill call into a
skill id and parameters (types, ranges, clamping to the body's max speed, neighbor handles that
must still be locally visible), and `skill_schemas` gives the tool descriptions (JSON schema).
Parameter presets and composite skills (sequences of skill calls) can be registered at any time,
also while a world runs; they need no compilation.

A step of a composite may itself be a composite (A = explore, pick_up; B = A, go_home, drop), up to
MAX_DEPTH levels; a composite may not reach itself. Steps refer to skills by name and are resolved
when a plan is expanded, so a newer version of a sub-skill registered under the same name is what
runs. A step's timeout on a composite step bounds the whole sub-sequence (see expand_calls). A skill
that registered composites use cannot be unregistered while they are there (see dependents).

Playbooks are a fourth kind of entry, kept apart from the skills (PLAYBOOKS): guidance in natural
language for model controllers on when and how to use the skills and messaging, as in the body of
an Agent Skills SKILL.md. A playbook adds no motion primitive and is not a tool; it reaches the
model through its observation (murmind.cognition, offer=), in full or by name and description
with the full text on request.

Learned skills (murmind.learned) are skills whose function is generated from a trained policy: the
policy's local observation features, its weights as an input, and declared termination conditions.
They are called, validated and offered like any skill, and saved in libraries and checkpoints with
their weights.
"""

from __future__ import annotations

import inspect
import json
import linecache
import math
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Callable

import numpy as np
import warp as wp

from murmind import registry


class Status(IntEnum):
    RUNNING = 0
    DONE = 1
    FAILED = 2


RUNNING = wp.constant(int(Status.RUNNING))
DONE = wp.constant(int(Status.DONE))
FAILED = wp.constant(int(Status.FAILED))
MIN_PARAMS = 8  # parameter row width at least this, so older code that reads 8 columns keeps working


@wp.struct
class SkillContext:
    """What every skill sees: the agent's own state and its local neighbor list."""

    pos: wp.array(dtype=wp.vec3)
    vel: wp.array(dtype=wp.vec3)
    heading: wp.array(dtype=wp.vec3)
    nbr: wp.array(dtype=int)  # neighbor ids of agent i: nbr[i * capacity + m] for m < nbr_count[i]
    nbr_dist: wp.array(dtype=float)
    nbr_count: wp.array(dtype=int)
    capacity: int
    half_size: float  # arena walls at +-half_size (the agent feels them, see skills.wall_push)
    seed: int  # random stream of this skill period: wp.rand_init(seed + tick[0], i), see skill_rng
    tick: wp.array(dtype=int)
    dt: float  # skill period [s]


@wp.func
def skill_rng(ctx: SkillContext, i: int):
    """The agent's random state for this skill period (the same stream the built-in skills use)."""
    return wp.rand_init(ctx.seed + ctx.tick[0], i)


class SkillError(ValueError):
    pass


# ---- declarations ----------------------------------------------------------------------------
@dataclass
class Param:
    """One skill parameter. Bounds and default may name the agent's context: "half_size", "-half_size",
    "max_speed" or "<number>*max_speed". kind: "float", "int", "speed" (clamped to the body's max speed)
    "neighbor" (a model gives a local handle such as "neighbor:0"; the kernel gets the agent id) or "object" (a handle
    such as "object:0" from what the agent senses; the kernel gets the object index, see murmind.objects)."""

    low: float | str = -math.inf
    high: float | str = math.inf
    default: float | str | None = None  # None: required from a model
    kind: str = "float"
    model: bool = True  # shown to and set by models; otherwise the default is used
    doc: str = ""

    @property
    def integer(self) -> bool:
        return self.kind in ("int", "neighbor", "object")


@dataclass
class SkillInput:
    """How a declared input reaches a skill: its Warp type and `bind(world, arg) -> value` (arg is the
    text after the colon in "kind:arg", or ""). With type None the skill function's annotation of that
    argument is the type (for inputs whose shape depends on the world, such as sensor outputs)."""

    type: Any
    bind: Callable[[Any, str], Any]
    doc: str = ""


INPUTS: dict[str, SkillInput] = {}
CORE_INPUTS = ("self", "neighbors")  # always in SkillContext; may be declared for documentation


def register_input(kind: str, type, bind: Callable[[Any, str], Any], doc: str = "") -> None:
    """Make inputs "kind" / "kind:<name>" available to skills (fields, sensor outputs, ...)."""
    INPUTS[kind] = SkillInput(type, bind, doc)


@dataclass(eq=False)
class SkillSpec:
    """A registered skill. `int(spec)` is its id, so it works wherever a Skill enum value does."""

    name: str
    id: int
    params: dict[str, Param]
    inputs: list[str]
    description: str = ""
    tool: str | None = None  # name models call it by; None: not offered to models
    func: Any = None  # the Warp function (callable from other skills)
    base: SkillSpec | None = None  # for presets: the skill that runs
    preset: dict = field(default_factory=dict)  # for presets: fixed parameter values
    meta: dict = field(default_factory=dict)  # provenance, scene, evaluation, usage (skill library)
    learned: Any = None  # for learned skills: the policy that runs it (murmind.learned.Learned)
    _kernel: Any = None
    _params_type: Any = None
    _input_types: list = field(default_factory=list)

    def __int__(self) -> int:
        return self.id

    __index__ = __int__

    @property
    def kind(self) -> str:
        return "preset" if self.base is not None else ("learned" if self.learned is not None else "code")

    @property
    def runs(self) -> SkillSpec:
        return self.base or self

    def row(self, values=None) -> list[float]:
        """Kernel parameters from a dict (missing ones take defaults) or a sequence (positional, rest 0)."""
        s = self.runs
        if values is None or isinstance(values, dict):
            v = {**self.preset, **(values or {})}
            unknown = set(v) - set(s.params)
            if unknown:
                raise SkillError(f"skill '{s.name}' has no parameter {', '.join(sorted(unknown))}")
            return [float(v[k]) if k in v else _default(p) for k, p in s.params.items()]
        return [float(x) for x in values]


@dataclass
class Step:
    """One block of a composite skill. Args may refer to the composite's parameters as "$name".
    The step ends when its skill is done; on timeout it moves on ("next") or wakes the controller ("wake"). When the
    skill is a composite, the step ends when its last step does, and the timeout bounds all of its steps.

    Optional fields make the block a gene with regulation (a composite that uses any of them is structured and runs
    in the block interpreter, murmind.genes; see the module text there):
        when / unless  conditions (murmind.conditions) that must all hold / none hold for the skill to run
        alts           further alternatives tried in order when one is held back or fails: [{"skill", "args",
                       "when", "unless"}] (a fallback inside the block)
        repeat         runs of the block, at most (an int, "$param", or "inf": no count, until a condition holds or the
                       time cap is up; needs an until condition or max_time)
        until          conditions that end the block whenever they hold: "cond" (done), "cond -> fail", "cond -> wake"
        max_time       simulated seconds the block may run in all, its repeats included; then it stops and wakes the
                       controller. A block with repeat "inf" without it is bounded by MAX_LOOP_TIME
        on_fail        what a failed block does: "fail" (the composite fails), "next" (go on), "wake" (stop, wake)
        inno           innovation number: the block's lineage, kept through edits of its conditions and parameters
    """

    skill: str
    args: dict = field(default_factory=dict)
    timeout: float | None = None
    on_timeout: str = "wake"
    when: list = field(default_factory=list)
    unless: list = field(default_factory=list)
    alts: list = field(default_factory=list)
    repeat: int | str = 1
    until: list = field(default_factory=list)
    on_fail: str = "fail"
    inno: int | None = None
    max_time: float | None = None

    @property
    def structured(self) -> bool:
        """Whether the block uses any field beyond (skill, args, timeout, on_timeout)."""
        return bool(self.when or self.unless or self.alts or self.until) or self.repeat != 1 or self.on_fail != "fail" \
            or self.max_time is not None

    def options(self) -> list[dict]:
        """The block's alternatives in order: [{"skill", "args", "when", "unless"}], the step's own first."""
        return [{"skill": self.skill, "args": self.args, "when": list(self.when), "unless": list(self.unless)}] + \
            [{"skill": a["skill"], "args": dict(a.get("args") or {}), "when": list(a.get("when") or []),
              "unless": list(a.get("unless") or [])} for a in self.alts]

    def skills(self) -> list[str]:
        """The skills the block may run (its own and its alternatives')."""
        return [self.skill] + [a["skill"] for a in self.alts]

    def to_dict(self) -> dict:
        """(skill, args, timeout, on_timeout) as before, plus the optional fields that differ from their defaults."""
        d = {"skill": self.skill, "args": self.args, "timeout": self.timeout, "on_timeout": self.on_timeout}
        for k, dflt in STEP_EXTRAS.items():
            v = getattr(self, k)
            if v != dflt:
                d[k] = v
        return d


STEP_EXTRAS = {"when": [], "unless": [], "alts": [], "repeat": 1, "until": [], "on_fail": "fail", "inno": None,
               "max_time": None}
ON_FAIL = ("fail", "next", "wake")
INF = "inf"  # repeat without a count: until a condition holds or the time cap is up
MAX_BLOCKS = 16  # blocks of a structured composite
MAX_ALTS = 4  # alternatives of a block (its own skill included)
MAX_CONDS = 3  # conditions per when / unless / until list
MAX_REPEAT = 16
MAX_LOOP_TIME = 300.0  # simulated seconds a loop runs at most: the cap of a loop without max_time, the ceiling of max_time
# simulated seconds a loop runs at most right now, below MAX_LOOP_TIME (a stage's loop_time_schedule); unlike
# MAX_LOOP_TIME it does not bound the max_time of new loops, so raising it later lets the same loops run longer
LOOP_TIME_CAP = math.inf
LIMITS = ("MAX_BLOCKS", "MAX_ALTS", "MAX_CONDS", "MAX_REPEAT", "MAX_DEPTH", "MAX_LOOP_TIME", "LOOP_TIME_CAP")


def set_limits(max_blocks: int | None = None, max_alts: int | None = None, max_conds: int | None = None,
               max_repeat: int | None = None, max_depth: int | None = None,
               max_loop_time: float | None = None, loop_time_cap: float | None = None) -> dict:
    """Change the global bounds of composites (None: keep); returns the previous ones, to restore with
    set_limits(**previous). Per-phase bounds that are lower: murmind.skilllearn.phases.PhaseRules.
    max_loop_time: simulated seconds a loop (a block with repeat "inf", or a composite's `loop`) runs at most before it
    stops and wakes the controller; it is the cap of a loop without max_time and the ceiling of every max_time.
    loop_time_cap: a further cap on how long a loop runs (inf: none) that leaves the max_time of new loops alone."""
    g = globals()
    prev = {k.lower(): g[k] for k in LIMITS}
    for k, v in (("MAX_BLOCKS", max_blocks), ("MAX_ALTS", max_alts), ("MAX_CONDS", max_conds),
                 ("MAX_REPEAT", max_repeat), ("MAX_DEPTH", max_depth)):
        if v is not None:
            if not isinstance(v, int) or isinstance(v, bool) or v < 1:
                raise SkillError(f"{k.lower()} must be a positive integer, got {v!r}")
            g[k] = v
    if max_loop_time is not None:
        if not isinstance(max_loop_time, (int, float)) or isinstance(max_loop_time, bool) \
                or not math.isfinite(max_loop_time) or max_loop_time <= 0:
            raise SkillError(f"max_loop_time must be a positive number of seconds, got {max_loop_time!r}")
        g["MAX_LOOP_TIME"] = float(max_loop_time)
    if loop_time_cap is not None:
        if not isinstance(loop_time_cap, (int, float)) or isinstance(loop_time_cap, bool) or not loop_time_cap > 0:
            raise SkillError(f"loop_time_cap must be a positive number of seconds (inf: none), got {loop_time_cap!r}")
        g["LOOP_TIME_CAP"] = float(loop_time_cap)
    return prev


def loop_cap(max_time: float | None, unbounded: bool) -> float:
    """The simulated seconds a loop may run: its max_time (at most MAX_LOOP_TIME and LOOP_TIME_CAP); without one,
    min(MAX_LOOP_TIME, LOOP_TIME_CAP) for an unbounded loop and no cap (inf) for one with a count."""
    if max_time is not None:
        return min(float(max_time), MAX_LOOP_TIME, LOOP_TIME_CAP)
    return min(MAX_LOOP_TIME, LOOP_TIME_CAP) if unbounded else math.inf


LOOP_KEYS = {"repeat": INF, "until": [], "max_time": None, "handle": []}
MAX_HANDLERS = 4  # handlers of a loop


def loop_dict(loop) -> dict | None:
    """A composite's loop in its full form {"repeat", "until", "max_time", "handle"} (None: no loop)."""
    if loop is None:
        return None
    if not isinstance(loop, dict) or set(loop) - set(LOOP_KEYS):
        raise SkillError(f"a loop is {{repeat, until, max_time, handle}}, got {loop!r}")
    return {"repeat": loop.get("repeat", INF), "until": list(loop.get("until") or []), "max_time": loop.get("max_time"),
            "handle": [dict(h) for h in loop.get("handle") or []]}


def handler_skills(loop: dict | None) -> list[str]:
    """The skills a loop's handlers run."""
    return [h["skill"] for h in (loop or {}).get("handle") or [] if isinstance(h, dict) and "skill" in h]


def loop_short(loop: dict | None) -> dict | None:
    """A loop without the fields at their defaults (how it is saved)."""
    if loop is None:
        return None
    d = loop_dict(loop)
    return {k: v for k, v in d.items() if v != LOOP_KEYS[k] or k == "repeat"}


@dataclass
class Composite:
    """A skill made of other skills (composites included), run one after another on the CPU side (like a model's plan)."""

    name: str
    steps: list[Step]
    params: dict[str, Param] = field(default_factory=dict)
    description: str = ""
    tool: str | None = None
    meta: dict = field(default_factory=dict)
    loop: dict | None = None  # the whole body repeated: {"repeat", "until", "max_time", "handle"} (see composite)
    kind = "composite"


REGISTRY: dict[str, SkillSpec | Composite] = {}  # registration order is the order models see
_BY_ID: dict[int, SkillSpec] = {}
_VERSION = [0]  # bumped whenever REGISTRY changes (caches derived from it check it)
_TOOLS: list = [None, None]  # (version and size of REGISTRY, {tool name: [skills with that tool, registration order]})
MAX_DEPTH = 8  # composites within composites, at most this many levels


def _param(v) -> Param:
    if isinstance(v, Param):
        return v
    lo, hi, d = v
    return Param(lo, hi, d)


def _ident(s: str) -> bool:
    return s.isidentifier() and not s.startswith("_")


def skill(name: str, params: dict | None = None, inputs: list[str] | None = None, description: str = "",
          tool: str | None | bool = True, id: int | None = None, meta: dict | None = None, learned: Any = None):
    """Register a skill function (see the module docstring). Returns the SkillSpec; the Warp function is
    `spec.func`. `tool=True` offers it to models under `name`, a string under that name, False not at all.
    `learned`: set by murmind.learned.learned_skill for skills a trained policy runs."""

    def wrap(fn) -> SkillSpec:
        ps = {k: _param(v) for k, v in (params or {}).items()}
        ins = list(inputs or [])
        for k in ps:
            assert _ident(k), f"parameter name {k!r} must be an identifier"
        bound = [x for x in ins if x not in CORE_INPUTS]
        for x in bound:
            assert x.partition(":")[0] in INPUTS, f"unknown input {x!r}; known: {', '.join(sorted(INPUTS))}"
        args = list(inspect.signature(fn).parameters)
        want = 2 + (1 if ps else 0) + len(bound)
        assert len(args) == want, f"skill {name}: expected {want} arguments (i, ctx, [p,] one per input), got {args}"
        ptype = _params_struct(name, ps) if ps else None
        ann = dict(getattr(fn, "__annotations__", {}))
        ann[args[0]], ann[args[1]] = int, SkillContext
        if ps:
            ann[args[2]] = ptype
        types = []
        for a, x in zip(args[2 + (1 if ps else 0):], bound):
            t = INPUTS[x.partition(":")[0]].type
            if t is None:
                t = ann.get(a)
                assert t is not None, f"skill {name}: annotate argument {a!r} with the Warp type of input {x!r}"
                t = eval(t, fn.__globals__) if isinstance(t, str) else t
            ann[a] = t
            types.append(t)
        ann.pop("return", None)
        fn.__annotations__ = ann
        spec = SkillSpec(name, -1, ps, ins, description, name if tool is True else (tool or None), wp.func(fn),
                         meta=dict(meta or {}), learned=learned)
        spec._params_type, spec._input_types = ptype, types
        _add(spec, id)
        return spec

    return wrap


Params = None  # placeholder for annotating the parameter argument; the decorator puts the generated struct there


def _params_struct(name: str, ps: dict[str, Param]):
    cls = type(f"{_camel(name)}Params", (), {"__annotations__": {k: int if p.integer else float for k, p in ps.items()},
                                              "__module__": __name__, "__qualname__": f"{_camel(name)}Params"})
    return wp.struct(cls)


def _camel(name: str) -> str:
    return "".join(w.capitalize() for w in name.replace("-", "_").split("_"))


def _add(spec, id: int | None = None) -> None:
    old = REGISTRY.get(spec.name)
    registry.register("skill", spec.name, spec, replace=True, form=spec.kind, tool=spec.tool, description=spec.description)
    if isinstance(spec, SkillSpec):
        if spec.base is not None:
            spec.id = spec.base.id
        elif id is not None:
            assert id not in _BY_ID or _BY_ID[id].name == spec.name, f"skill id {id} is taken by {_BY_ID[id].name}"
            spec.id = int(id)
        elif isinstance(old, SkillSpec) and old.base is None:
            spec.id = old.id  # redefinition keeps the id, so running agents keep running it
        else:
            spec.id = max([s.id for s in _BY_ID.values()] + [-1]) + 1
        if spec.base is None:
            _BY_ID[spec.id] = spec
    REGISTRY[spec.name] = spec
    _VERSION[0] += 1


def preset(name: str, base: str | SkillSpec, values: dict, description: str = "", tool: str | None | bool = True,
           expose: list[str] | None = None, meta: dict | None = None) -> SkillSpec:
    """Register a named parameter set of an existing skill (e.g. evolved FORAGE traits). Models may set only
    the parameters in `expose`; the others come from `values` or the base skill's defaults."""
    b = get(base).runs
    unknown = set(values) - set(b.params)
    if unknown:
        raise SkillError(f"skill '{b.name}' has no parameter {', '.join(sorted(unknown))}")
    ps = {k: Param(p.low, p.high, values.get(k, p.default), p.kind, p.model and k in (expose or []), p.doc)
          for k, p in b.params.items()}
    spec = SkillSpec(name, b.id, ps, b.inputs, description or b.description, name if tool is True else (tool or None),
                     b.func, base=b, preset={k: float(v) for k, v in values.items()}, meta=dict(meta or {}))
    _add(spec)
    return spec


def composite(name: str, steps: list[Step | dict], params: dict | None = None, description: str = "",
              tool: str | None | bool = True, meta: dict | None = None, loop: dict | None = None) -> Composite:
    """Register a skill made of a sequence of skill calls (declarative; no compilation). Blocks may carry conditions,
    alternatives and repeats (see Step); such a composite is checked by murmind.genes.check_blocks.

    loop: the whole sequence runs again and again as one cycle, {"repeat": "inf" (default) | n | "$param", "until":
    [conditions as a block's until, checked at the start and while it runs], "max_time": simulated seconds, after which
    it stops and wakes the controller}. An unbounded loop needs an until condition or max_time, and MAX_LOOP_TIME
    bounds it in any case. A failed cycle fails the composite (a block's on_fail decides otherwise). "handle": [{"on":
    condition | "fail", "skill", "args"}] (at most MAX_HANDLERS) runs a skill when the condition holds or a block
    fails, and the cycle goes on (murmind.genes)."""
    st = [s if isinstance(s, Step) else Step(**s) for s in steps]
    for s in st:
        assert s.on_timeout in ("wake", "next"), f"on_timeout must be 'wake' or 'next', got {s.on_timeout!r}"
        for k in s.skills():
            get(k)
    ps = {k: _param(v) for k, v in (params or {}).items()}
    lp = loop_dict(loop)
    if any(s.structured for s in st) or lp is not None:
        from murmind.genes import check_blocks, check_loop

        check_blocks(st, ps)
        if lp is not None:
            check_loop(lp, ps)
    _check_nesting(name, st + [Step(k) for k in handler_skills(lp)])
    c = Composite(name, st, ps, description, name if tool is True else (tool or None), dict(meta or {}),
                  loop_short(lp))
    _add(c)
    return c


def _sub(s: Step):
    """The registered skill a step names (looked up when used, so a newer version of it is what runs)."""
    return get(s.skill)


def _check_nesting(name: str, steps: list[Step]) -> None:
    """A composite named `name` with these steps may not reach itself, nor nest deeper than MAX_DEPTH."""
    def walk(st, path):
        for s, k in [(s, k) for s in st for k in s.skills()]:
            if k == name:
                raise SkillError(f"composite '{name}' would reach itself: {' -> '.join(path + [name])}")
            try:
                sub = get(k)
            except SkillError:  # a step of a sub-composite whose skill was removed (unregister with force)
                continue
            if not isinstance(sub, Composite):
                continue
            if sub.name == name or sub.tool == name:
                raise SkillError(f"composite '{name}' would reach itself: {' -> '.join(path + [name])}")
            if len(path) >= MAX_DEPTH:
                raise SkillError(f"composite '{name}' nests more than {MAX_DEPTH} levels: {' -> '.join(path + [sub.name])}")
            walk(sub.steps, path + [sub.name])

    walk(steps, [name])


def dependents(name: str) -> list[str]:
    """Registered composites that run `name` (directly or through other composites), in registration order."""
    s = REGISTRY.get(name)
    keys = {name} | ({s.tool} if s is not None and s.tool else set())
    out, grew = [], True
    while grew:
        grew = False
        for c in REGISTRY.values():
            if isinstance(c, Composite) and c.name not in out and c.name != name \
                    and any(k in keys for k in [k for st in c.steps for k in st.skills()] + handler_skills(c.loop)):
                out.append(c.name)
                keys |= {c.name} | ({c.tool} if c.tool else set())
                grew = True
    return [k for k in REGISTRY if k in out]


@dataclass
class Playbook:
    """Guidance for model controllers: when and how to use the registered skills and messaging. `uses`: the
    skills it refers to. Not a tool; offered to models through their observation."""

    name: str
    description: str
    instructions: str
    uses: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)
    kind = "playbook"


PLAYBOOKS: dict[str, Playbook] = {}  # registration order


def playbook(name: str, description: str, instructions: str, uses: list | None = None, meta: dict | None = None) -> Playbook:
    """Register a playbook (see the module docstring). Its name may not be that of a skill or tool."""
    if name in REGISTRY or any(s.tool == name for s in REGISTRY.values()):
        raise SkillError(f"'{name}' is a skill; a playbook needs another name")
    pb = Playbook(name, description, instructions, list(uses or []), dict(meta or {}))
    PLAYBOOKS[name] = pb
    return pb


def playbooks(names=None) -> list[Playbook]:
    """Registered playbooks, in registration order (optionally only those named)."""
    return [p for p in PLAYBOOKS.values() if names is None or p.name in names]


def unregister(name: str, force: bool = False) -> None:
    """Remove a preset, composite, learned skill or playbook (code skills stay, since agents may run them; remove a learned
    skill only when no agent runs it). A skill that registered
    composites use is not removed (SkillError naming them) unless `force`, which leaves those composites unable to
    run until a skill of that name is registered again."""
    if name in PLAYBOOKS:
        del PLAYBOOKS[name]
        return
    s = REGISTRY.get(name)
    if isinstance(s, SkillSpec) and s.base is None and s.learned is None:
        raise SkillError(f"'{name}' is a code skill and cannot be removed")
    if s is not None and not force:
        dep = dependents(name)
        if dep:
            raise SkillError(f"'{name}' is used by the composite skills {', '.join(dep)}; remove them first")
    REGISTRY.pop(name, None)
    _VERSION[0] += 1
    if isinstance(s, SkillSpec) and s.learned is not None:
        _BY_ID.pop(s.id, None)
        from murmind import learned

        learned.LEARNED.pop(name, None)
    registry.registry.unregister("skill", name)


def get(skill) -> SkillSpec | Composite:
    """Look up a skill by name, model-facing tool name, id, Skill enum value or spec."""
    if isinstance(skill, (SkillSpec, Composite)):
        return skill
    if isinstance(skill, str):
        if skill in REGISTRY:
            return REGISTRY[skill]
        for s in REGISTRY.values():
            if s.tool == skill:
                return s
        raise SkillError(f"unknown skill '{skill}'")
    k = int(skill)
    if k not in _BY_ID:
        raise SkillError(f"unknown skill id {k}")
    return _BY_ID[k]


def name_of(skill_id: int) -> str:
    s = _BY_ID.get(int(skill_id))
    return s.name if s is not None else f"skill_{int(skill_id)}"


def param_width() -> int:
    return max([MIN_PARAMS] + [len(s.params) for s in _BY_ID.values()])


# ---- kernels ---------------------------------------------------------------------------------
_KERNEL = '''
def {kname}(ctx: SkillContext, sid: int, skill: wp.array(dtype=int), alive: wp.array(dtype=int),
            params: wp.array2d(dtype=float), turn_rate: wp.array(dtype=float), v_des: wp.array(dtype=wp.vec3),
            status: wp.array(dtype=int), heading_out: wp.array(dtype=wp.vec3){sig}):
    i = wp.tid()
    if skill[i] != sid:
        return
    h = ctx.heading[i]
    if alive[i] == 0:
        v_des[i] = wp.vec3(0.0, 0.0, 0.0)
        heading_out[i] = h
        return
{load}    out, st = fn(i, ctx{args})
    # Body dynamics: the heading turns toward the commanded direction at a limited rate, and
    # the robot drives along its heading, slowing down while it is still turning. A robot
    # that is told to stop keeps its heading.
    speed = wp.length(out)
    if speed > 1.0e-3:
        want = out / speed
        err = wp.atan2(h[0] * want[1] - h[1] * want[0], wp.dot(h, want))
        step = wp.clamp(err, -turn_rate[i] * ctx.dt, turn_rate[i] * ctx.dt)
        cs = wp.cos(step)
        sn = wp.sin(step)
        h = safe_normalize(wp.vec3(cs * h[0] - sn * h[1], sn * h[0] + cs * h[1], 0.0), h)
        out = h * (speed * wp.max(0.0, wp.cos(err)))
    v_des[i] = out
    status[i] = st
    heading_out[i] = h
'''


@wp.func
def safe_normalize(v: wp.vec3, fallback: wp.vec3):
    n = wp.length(v)
    if n > 1.0e-6:
        return v / n
    return fallback


def kernel(spec: SkillSpec):
    """The skill's kernel, generated from its declaration on first use (Warp caches the binary)."""
    spec = spec.runs
    if spec._kernel is not None:
        return spec._kernel
    bound = [x for x in spec.inputs if x not in CORE_INPUTS]
    ns = {"wp": wp, "SkillContext": SkillContext, "fn": spec.func, "safe_normalize": safe_normalize,
          "P": spec._params_type}
    sig, args, load = "", ", p" if spec.params else "", ""
    for k, x in enumerate(bound):
        ns[f"T{k}"] = spec._input_types[k]
        sig += f", in{k}: T{k}"
        args += f", in{k}"
    if spec.params:
        load = "    p = P()\n" + "".join(f"    p.{k} = {'int(' if p.integer else ''}params[i, {c}]{')' if p.integer else ''}\n"
                                         for c, (k, p) in enumerate(spec.params.items()))
    kname = f"skill_{spec.name}"
    src = _KERNEL.format(kname=kname, sig=sig, load=load, args=args)
    filename = f"<murmind skill {spec.name} {spec.id}>"
    linecache.cache[filename] = (len(src), None, src.splitlines(True), filename)  # Warp reads the source back
    exec(compile(src, filename, "exec"), ns)
    spec._kernel = wp.kernel(ns[kname], enable_backward=False, module="unique")
    return spec._kernel


def bind_inputs(spec: SkillSpec, world) -> list:
    spec = spec.runs
    out = []
    for x, t in zip([x for x in spec.inputs if x not in CORE_INPUTS], spec._input_types):
        v = INPUTS[x.partition(":")[0]].bind(world, x.partition(":")[2])
        if isinstance(v, wp.array) and wp.types.is_array(t) and (v.dtype != t.dtype or v.ndim != t.ndim):
            raise TypeError(f"skill {spec.name}: input {x!r} is a {v.ndim}d array of {v.dtype.__name__}, "
                            f"the function takes {t.ndim}d of {t.dtype.__name__}")
        out.append(v)
    return out


def _sensor(world, arg: str):
    """"sensor:<name>.<key>": an output of a mounted sensor, its "valid" flags, or one of its inputs (e.g.
    range_bearing's "tx" and "tx_on", which a skill writes to broadcast)."""
    name, _, key = arg.partition(".")
    s = world.sensors.get(name)
    if s is None:
        raise KeyError(f"no sensor {name!r} on this world (add it with world.add_sensor)")
    if key == "valid":
        return s.valid
    if key in s.outputs:
        return s.outputs[key]
    if key in getattr(s, "inputs", {}):
        return s.inputs[key]
    raise KeyError(f"sensor {name!r} has no output or input {key!r}; outputs: {', '.join(s.outputs)}")


register_input("sensor", None, _sensor, "a sensor output by name, e.g. sensor:lidar.ranges (annotate its array type)")


# ---- model side: validation and tool schemas -------------------------------------------------
def _resolve(v, ctx) -> float:
    """A bound or default: a number, or an expression of the agent's context such as "0.8*max_speed"."""
    if v is None or isinstance(v, (int, float)):
        return v
    names = {"half_size": getattr(ctx, "half_size", None), "max_speed": getattr(ctx, "max_speed", None)}
    s = v.replace(" ", "")
    sign = -1.0 if s.startswith("-") else 1.0
    s = s.lstrip("-")
    f, _, key = s.rpartition("*")
    if names.get(key) is None:
        raise SkillError(f"cannot resolve '{v}' without {key}")
    return sign * float(f) * names[key] if f else sign * names[key]


def _default(p: Param) -> float:
    return float(p.default) if isinstance(p.default, (int, float)) else 0.0


def _num(args: dict, key: str, default=None, lo=-np.inf, hi=np.inf) -> float:
    v = args.get(key, default)
    if v is None:
        raise SkillError(f"missing argument '{key}'")
    try:
        v = float(v)
    except (TypeError, ValueError):
        raise SkillError(f"argument '{key}' must be a number") from None
    if not np.isfinite(v) or v < lo or v > hi:
        raise SkillError(f"argument '{key}'={v:g} is out of range [{lo:g}, {hi:g}]")
    return v


def _target(args: dict, ctx, key: str) -> int:
    ref = args.get(key)
    if not isinstance(ref, str) or ref not in ctx.refs:
        raise SkillError(f"'{key}' must be one of your neighbor handles, e.g. 'neighbor:0'")
    j = ctx.refs[ref]
    if j not in ctx.visible:
        raise SkillError(f"{ref} is no longer visible")
    return j


def _object(args: dict, ctx, key: str) -> int:
    ref = args.get(key)
    if not isinstance(ref, str) or not ref.startswith("object:") or ref not in ctx.refs:
        raise SkillError(f"'{key}' must be one of the object handles you see, e.g. 'object:0'")
    seen = getattr(ctx, "visible_objects", None)
    if seen is not None and ctx.refs[ref] not in seen:
        raise SkillError(f"{ref} is no longer visible")
    return ctx.refs[ref]


def _overrides(spec, ctx) -> dict:
    """Per-run defaults (Cognition's skill_defaults): a dict by parameter name, or a list in declaration order."""
    d = getattr(ctx, "defaults", None) or {}
    v = d.get(spec.tool, d.get(spec.name))
    if v is None:
        return {}
    return dict(v) if isinstance(v, dict) else dict(zip(spec.params, v))


def tools(names=None) -> list:
    """Skills offered to models, in registration order (optionally only those named)."""
    out = [s for s in REGISTRY.values() if s.tool]
    if names is not None:
        out = [s for s in out if s.tool in names or s.name in names]
    return out


def _with_tool(name: str) -> list:
    """The registered skills whose tool name is `name`, in registration order (an index kept with REGISTRY)."""
    key = (_VERSION[0], tuple(REGISTRY))  # the order too: a restored checkpoint reorders REGISTRY in place
    if _TOOLS[0] != key:
        idx: dict = {}
        for s in REGISTRY.values():
            if s.tool:
                idx.setdefault(s.tool, []).append(s)
        _TOOLS[0], _TOOLS[1] = key, idx
    return _TOOLS[1].get(name, ())


def validate_call(name: str, args: dict | None, ctx, names=None) -> tuple[int, list[float]]:
    """A model's skill call -> (skill id, kernel parameters). ctx carries the agent's view: refs (local handle ->
    agent id as seen when it decided), visible (ids it sees now), max_speed, half_size, defaults."""
    # the first offered skill (tools(names), registration order) whose tool name is `name`
    spec = next((s for s in _with_tool(name) if names is None or s.tool in names or s.name in names), None)
    if spec is None:
        offered = tools(names)
        raise SkillError(f"unknown skill '{name}'; available: {', '.join(s.tool for s in offered)}")
    if isinstance(spec, Composite):
        raise SkillError(f"'{name}' is a composite skill; expand it with expand_calls")
    args = args if isinstance(args, dict) else {}
    over = _overrides(spec, ctx)
    out = []
    for k, p in spec.params.items():
        d = over.get(k, p.default)
        if not p.model:
            out.append(float(_resolve(d, ctx)) if d is not None else 0.0)
        elif p.kind == "neighbor":
            out.append(_target(args, ctx, k))
        elif p.kind == "object":
            out.append(_object(args, ctx, k))
        else:
            v = _num(args, k, _resolve(d, ctx), _resolve(p.low, ctx), _resolve(p.high, ctx))
            if p.kind == "speed":
                v = min(v, ctx.max_speed)  # safety: never faster than the body allows
            elif p.kind == "int":
                v = float(round(v))
            out.append(v)
    return spec.runs.id, out


def with_steps(names: list[str]) -> list[str]:
    """Tool names plus the skills the composite skills among them run, through every level (what a plan made of
    them may run)."""
    out = list(names)

    def leaves(c: Composite, depth: int) -> None:
        for sub in [get(k) for st in c.steps for k in st.skills()]:
            if isinstance(sub, Composite):
                if depth >= MAX_DEPTH:
                    raise SkillError(f"composite '{c.name}' nests more than {MAX_DEPTH} levels")
                leaves(sub, depth + 1)
            elif (sub.tool or sub.name) not in out:
                out.append(sub.tool or sub.name)

    for n in names:
        s = REGISTRY.get(n) or next((x for x in REGISTRY.values() if x.tool == n), None)
        if isinstance(s, Composite):
            leaves(s, 1)
    return out


def _composite_values(s: Composite, args) -> dict:
    """A composite's parameter values from a call's arguments (checked against its ranges; defaults filled in)."""
    args = args if isinstance(args, dict) else {}
    num = lambda x, inf: x if isinstance(x, (int, float)) else inf  # noqa: E731
    return {k: args.get(k, p.default) if p.kind in ("neighbor", "object") else
            _num(args, k, num(p.default, None), num(p.low, -np.inf), num(p.high, np.inf)) for k, p in s.params.items()}


def expand_calls(calls: list, make_call: Callable) -> list:
    """Replace composite calls by the calls of the skills they run, through every level of nesting:
    make_call(skill, args, timeout, on_timeout) builds one call. Arguments "$name" are filled in from the
    composite's parameters at each level.

    A call that comes from a composite nested in another one carries `units`: one (unit, timeout, on_timeout)
    per enclosing composite step, outermost first, where `unit` numbers that step's run within this expansion.
    The timeout of such a step bounds its whole sub-sequence: when it is up, "next" skips the rest of the
    sub-sequence and "wake" wakes the controller (murmind.cognition)."""
    out = []
    unit = [0]

    def expand(s: Composite, args, units: tuple, depth: int) -> None:
        if depth > MAX_DEPTH:
            raise SkillError(f"composite '{s.name}' nests more than {MAX_DEPTH} levels")
        vals = _composite_values(s, args)
        for st in s.steps:
            a = {k: vals[v[1:]] if isinstance(v, str) and v.startswith("$") else v for k, v in st.args.items()}
            sub = get(st.skill)
            if isinstance(sub, Composite):
                unit[0] += 1
                expand(sub, a, units + ((unit[0], st.timeout, st.on_timeout),), depth + 1)
                continue
            c = make_call(sub.tool or sub.name, a, st.timeout, st.on_timeout)
            if units:
                c.units = units
            out.append(c)

    for c in calls:
        s = REGISTRY.get(c.skill) or next((x for x in REGISTRY.values() if x.tool == c.skill), None)
        if not isinstance(s, Composite):
            out.append(c)
            continue
        expand(s, c.args, (), 1)
    return out


def _param_schema(p: Param, ctx) -> dict:
    if p.kind == "neighbor":
        return {"type": "string", "pattern": "^neighbor:[0-9]+$", "description": p.doc or "a neighbor handle"}
    if p.kind == "object":
        return {"type": "string", "pattern": "^object:[0-9]+$", "description": p.doc or "an object handle"}
    d = {"type": "integer" if p.kind == "int" else "number"}
    for key, v in (("minimum", p.low), ("maximum", p.high), ("default", p.default)):
        try:
            v = _resolve(v, ctx)
        except SkillError:
            continue
        if v is not None and np.isfinite(v):
            d[key] = float(v)
    if p.kind == "speed" and getattr(ctx, "max_speed", None) is not None:
        d["maximum"] = min(d.get("maximum", np.inf), float(ctx.max_speed))
    if p.doc:
        d["description"] = p.doc
    return d


@dataclass
class SchemaContext:
    half_size: float | None = None
    max_speed: float | None = None


def skill_schemas(names=None, half_size: float | None = None, max_speed: float | None = None) -> list[dict]:
    """Tool descriptions of the skills offered to models: [{"name", "description", "parameters"}] where
    "parameters" is a JSON schema (for tool calling or constrained decoding). Bounds that depend on the
    agent (arena size, body speed) are filled in when given."""
    ctx = SchemaContext(half_size, max_speed)
    out = []
    for s in tools(names):
        props = {k: _param_schema(p, ctx) for k, p in s.params.items() if p.model}
        req = [k for k, p in s.params.items() if p.model and p.default is None]
        out.append({"name": s.tool, "description": s.description,
                    "parameters": {"type": "object", "properties": props, "required": req, "additionalProperties": False}})
    return out


def call_schema(names=None, half_size: float | None = None, max_speed: float | None = None) -> dict:
    """JSON schema of one skill call {"skill", "args", "timeout"} over the offered skills."""
    return {"anyOf": [{"type": "object", "properties": {"skill": {"const": t["name"]}, "args": t["parameters"],
                                                         "timeout": {"type": "number", "exclusiveMinimum": 0}},
                       "required": ["skill"] + (["args"] if t["parameters"]["required"] else [])}
                      for t in skill_schemas(names, half_size, max_speed)]}


# ---- skill library (presets and composites) ----------------------------------------------------
def _p_dict(p: Param) -> dict:
    return {k: v for k, v in p.__dict__.items() if v not in ("", None) and not (isinstance(v, float) and math.isinf(v))}


def to_dict(name: str) -> dict:
    if name in PLAYBOOKS:
        p = PLAYBOOKS[name]
        return {"kind": "playbook", "name": p.name, "description": p.description, "instructions": p.instructions,
                "uses": list(p.uses), "meta": p.meta}
    s = REGISTRY[name]
    if isinstance(s, Composite):
        d = {"kind": "composite", "name": s.name, "description": s.description, "tool": s.tool, "meta": s.meta,
             "params": {k: _p_dict(p) for k, p in s.params.items()}, "steps": [st.to_dict() for st in s.steps]}
        if s.loop is not None:
            d["loop"] = dict(s.loop)
        return d
    if s.learned is not None:
        return {"kind": "learned", "name": s.name, "description": s.description, "tool": s.tool, "meta": s.meta,
                "params": {k: _p_dict(p) for k, p in s.params.items()}, **s.learned.to_dict()}
    if s.base is None:
        raise SkillError(f"'{name}' is a code skill; share it as Python code")
    return {"kind": "preset", "name": s.name, "base": s.base.name, "values": s.preset, "description": s.description,
            "tool": s.tool, "expose": [k for k, p in s.params.items() if p.model], "meta": s.meta}


def from_dict(d: dict):
    d = dict(d)
    kind = d.pop("kind")
    if kind == "composite":
        d["params"] = {k: Param(**v) for k, v in d.get("params", {}).items()}
        return composite(**d)
    if kind == "playbook":
        return playbook(**d)
    if kind == "learned":
        from murmind import learned

        return learned.from_dict({"kind": kind, **d})
    return preset(**d)


def dependency_order(rows: list, key: Callable = lambda d: d) -> list:
    """Rows (anything `key` maps to a to_dict() dict) reordered so that a composite comes after the presets and
    composites among the rows that its steps name (all rows of that name, in their order, so that the last one is
    still registered last); otherwise the given order is kept."""
    ds = [key(r) for r in rows]
    names: dict[str, list[int]] = {}
    for k, d in enumerate(ds):
        names.setdefault(d["name"], []).append(k)
    for k, d in enumerate(ds):
        if d.get("tool") and d["tool"] != d["name"] and d["tool"] not in names:
            names.setdefault("tool:" + d["tool"], []).append(k)
    out, done, busy = [], set(), set()

    def visit(k: int) -> None:
        if k in done or k in busy:
            return
        busy.add(k)
        d = ds[k]
        if d.get("kind") == "composite":
            for st in d.get("steps", []):
                ref = st["skill"] if isinstance(st, dict) else st.skill
                for j in names.get(ref, names.get("tool:" + ref, [])):
                    if ds[j]["name"] != d["name"]:
                        visit(j)
        busy.discard(k)
        done.add(k)
        out.append(rows[k])

    for k in range(len(rows)):
        visit(k)
    return out


def save_library(path: str, names=None) -> None:
    """Write presets, composites, learned skills (their policy inline) and playbooks (with their meta: provenance,
    scene, evaluation) as JSON lines. A composite is written after the skills it uses."""
    with open(path, "w") as f:
        rows = [to_dict(k) for k, s in REGISTRY.items()
                if (names is None or k in names) and (isinstance(s, Composite) or s.base is not None or s.learned is not None)]
        for d in dependency_order(rows):
            f.write(json.dumps(d) + "\n")
        for k in PLAYBOOKS:
            if names is None or k in names:
                f.write(json.dumps(to_dict(k)) + "\n")


def load_library(path: str) -> list:
    """Register the presets, composites, learned skills and playbooks of a library file (other line kinds, e.g. a skill library's
    rejected or retired entries, are skipped). Composites are registered after the skills of the file they use,
    whatever the order of the lines."""
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return [from_dict(d) for d in dependency_order([d for d in rows if d.get("kind") in ("preset", "composite", "learned", "playbook")])]


from murmind import skills as _builtins  # noqa: E402,F401  (the built-in skills take their ids first)
