"""Conditions of skill blocks: predicates over an agent's own state and surroundings, evaluated for all agents at once.

A predicate is registered like a skill: a Warp function of the agent index, the SkillContext, a struct of
its declared parameters (if any) and one argument per declared input, returning a bool. It reads only
what the agent may sense, so conditions stay local.

    @predicate(name="crowded", params={"k": Param(1, 64, 3, kind="int")},
               description="At least k neighbors are in sensing range.")
    def crowded(i: int, ctx: SkillContext, q: Params):
        return ctx.nbr_count[i] >= q.k

Host predicates read what lives on the host (an inbox, a memory): `host_predicate(name, fn)` with
fn(cognition, ids) -> bool array over those agents.

The blocks of a composite skill name conditions as text: "name" or "name(k=3, r=$radius)", where
"$p" takes the value of the skill's parameter p (per agent, so an allele can change it). A `Conditions`
object keeps one column per distinct condition text (an instance) and evaluates every instance for
every agent in one kernel launch per instance, into an agents x instances table of 0/1
(`Conditions.evaluate`); per-agent parameter values sit in one row per agent of each instance.
"""

from __future__ import annotations

import inspect
import linecache
import re
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import warp as wp

from murmind import registry, skillkit
from murmind.devio import fetch
from murmind.skillkit import CORE_INPUTS, INPUTS, Param, SkillContext, SkillError

MAX_CONDITIONS = 64  # condition instances per Conditions table


@dataclass(eq=False)
class PredicateSpec:
    name: str
    params: dict[str, Param]
    inputs: list[str]
    description: str = ""
    func: Any = None  # the Warp function (device predicates)
    host: Callable | None = None  # fn(cognition, ids) -> bool array (host predicates)
    _params_type: Any = None
    _input_types: list = field(default_factory=list)
    _kernel: Any = None

    @property
    def device(self) -> bool:
        return self.host is None


PREDICATES: dict[str, PredicateSpec] = {}


def predicate(name: str, params: dict | None = None, inputs: list[str] | None = None, description: str = ""):
    """Register a device predicate (see the module text). Returns the PredicateSpec."""

    def wrap(fn) -> PredicateSpec:
        ps = {k: skillkit._param(v) for k, v in (params or {}).items()}
        ins = list(inputs or [])
        bound = [x for x in ins if x not in CORE_INPUTS]
        for x in bound:
            assert x.partition(":")[0] in INPUTS, f"unknown input {x!r}; known: {', '.join(sorted(INPUTS))}"
        args = list(inspect.signature(fn).parameters)
        want = 2 + (1 if ps else 0) + len(bound)
        assert len(args) == want, f"predicate {name}: expected {want} arguments (i, ctx, [q,] one per input), got {args}"
        ptype = skillkit._params_struct(f"pred_{name}", ps) if ps else None
        ann = dict(getattr(fn, "__annotations__", {}))
        ann[args[0]], ann[args[1]] = int, SkillContext
        if ps:
            ann[args[2]] = ptype
        types = []
        for a, x in zip(args[2 + (1 if ps else 0):], bound):
            t = INPUTS[x.partition(":")[0]].type
            if t is None:
                t = ann.get(a)
                assert t is not None, f"predicate {name}: annotate argument {a!r} with the Warp type of input {x!r}"
                t = eval(t, fn.__globals__) if isinstance(t, str) else t
            ann[a] = t
            types.append(t)
        ann.pop("return", None)
        fn.__annotations__ = ann
        spec = PredicateSpec(name, ps, ins, description, wp.func(fn))
        spec._params_type, spec._input_types = ptype, types
        _add(spec)
        return spec

    return wrap


def host_predicate(name: str, fn: Callable, params: dict | None = None, description: str = "") -> PredicateSpec:
    """Register a host predicate: fn(cognition, ids, values) -> bool array over ids, where values is an array
    (len(ids) x parameters) of the instance's parameter values for those agents (in declaration order)."""
    spec = PredicateSpec(name, {k: skillkit._param(v) for k, v in (params or {}).items()}, [], description, host=fn)
    _add(spec)
    return spec


def _add(spec: PredicateSpec) -> None:
    if spec.name in skillkit.REGISTRY:
        raise SkillError(f"'{spec.name}' is the name of a skill")
    PREDICATES[spec.name] = spec
    _PARSED.clear()
    registry.register("predicate", spec.name, spec, replace=True, description=spec.description)


def unregister_predicate(name: str) -> None:
    PREDICATES.pop(name, None)
    _PARSED.clear()


# ---- condition text -------------------------------------------------------------------------------
_COND = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(?:\((.*)\))?\s*$")
OUTCOMES = ("done", "fail", "wake")


@dataclass(frozen=True)
class Cond:
    name: str
    args: tuple  # ((key, value), ...) sorted; a value is a number or "$param"

    def text(self) -> str:
        if not self.args:
            return self.name
        return f"{self.name}({', '.join(f'{k}={_fmt(v)}' for k, v in self.args)})"


def _fmt(v) -> str:
    return v if isinstance(v, str) else f"{v:g}"


_PARSED: dict = {}  # condition text -> Cond, for the predicates registered now (cleared when they change)


def parse_cond(text: str) -> Cond:
    """"name" or "name(k=v, ...)" (v a number or "$param") -> Cond. Checked against the registered predicates."""
    c = _PARSED.get(text) if isinstance(text, str) else None
    if c is None:
        c = _parse_cond(text)
        _PARSED[text] = c
    return c


def _parse_cond(text: str) -> Cond:
    if not isinstance(text, str):
        raise SkillError(f"a condition is a string, got {text!r}")
    m = _COND.match(text)
    if not m:
        raise SkillError(f"cannot read condition {text!r}; write name or name(k=v, ...)")
    name, body = m.group(1), m.group(2)
    spec = PREDICATES.get(name)
    if spec is None:
        raise SkillError(f"unknown condition '{name}'; known: {', '.join(sorted(PREDICATES)) or 'none'}")
    args = {}
    for part in [p for p in (body or "").split(",") if p.strip()]:
        k, eq, v = part.partition("=")
        k, v = k.strip(), v.strip()
        if not eq or k not in spec.params:
            raise SkillError(f"condition '{name}' has no parameter {k!r}; parameters: {', '.join(spec.params) or 'none'}")
        if v.startswith("$"):
            if not v[1:].isidentifier():
                raise SkillError(f"condition '{name}': {v!r} is not a parameter reference")
            args[k] = v
        else:
            try:
                x = float(v)
            except ValueError:
                raise SkillError(f"condition '{name}': {k}={v!r} is not a number") from None
            p = spec.params[k]
            lo = p.low if isinstance(p.low, (int, float)) else -np.inf
            hi = p.high if isinstance(p.high, (int, float)) else np.inf
            if not lo <= x <= hi:
                raise SkillError(f"condition '{name}': {k}={x:g} is outside {lo:g}..{hi:g}")
            args[k] = int(x) if p.integer else x
    return Cond(name, tuple(sorted(args.items())))


def parse_until(text: str) -> tuple[Cond, str]:
    """"cond" or "cond -> done|fail|wake" -> (Cond, outcome); the outcome defaults to done."""
    if not isinstance(text, str):
        raise SkillError(f"an until condition is a string, got {text!r}")
    c, arrow, out = text.partition("->")
    out = out.strip() if arrow else "done"
    if out not in OUTCOMES:
        raise SkillError(f"until outcome must be one of {', '.join(OUTCOMES)}, got {out!r}")
    return parse_cond(c), out


# ---- evaluation -----------------------------------------------------------------------------------
_KERNEL = '''
def {kname}(ctx: SkillContext, alive: wp.array(dtype=int), params: wp.array2d(dtype=float), col: int,
            out: wp.array2d(dtype=wp.uint8){sig}):
    i = wp.tid()
    if alive[i] == 0:
        out[i, col] = wp.uint8(0)
        return
{load}    r = fn(i, ctx{args})
    if r:
        out[i, col] = wp.uint8(1)
    else:
        out[i, col] = wp.uint8(0)
'''


def kernel(spec: PredicateSpec):
    if spec._kernel is not None:
        return spec._kernel
    bound = [x for x in spec.inputs if x not in CORE_INPUTS]
    ns = {"wp": wp, "SkillContext": SkillContext, "fn": spec.func, "P": spec._params_type}
    sig, args, load = "", ", q" if spec.params else "", ""
    for k, x in enumerate(bound):
        ns[f"T{k}"] = spec._input_types[k]
        sig += f", in{k}: T{k}"
        args += f", in{k}"
    if spec.params:
        load = "    q = P()\n" + "".join(f"    q.{k} = {'int(' if p.integer else ''}params[i, {c}]{')' if p.integer else ''}\n"
                                         for c, (k, p) in enumerate(spec.params.items()))
    kname = f"pred_{spec.name}"
    src = _KERNEL.format(kname=kname, sig=sig, load=load, args=args)
    filename = f"<murmind predicate {spec.name}>"
    linecache.cache[filename] = (len(src), None, src.splitlines(True), filename)
    exec(compile(src, filename, "exec"), ns)
    spec._kernel = wp.kernel(ns[kname], enable_backward=False, module="unique")
    return spec._kernel


class Conditions:
    """The condition instances in use on one world and their values for every agent (see the module text).

    An instance is a key (scope, Cond): conditions with "$param" arguments are scoped (e.g. by the gene that uses
    them), since their values differ per agent; literal ones are shared (scope None)."""

    def __init__(self, world, cognition=None):
        self.world, self.cog = world, cognition
        self.cols: dict = {}
        self.keys: list = []  # (scope, Cond) per column
        self.conds: list[Cond] = []
        self.values: list[np.ndarray] = []  # per instance: agents x parameters (host copy)
        self._dev: list = []  # per instance: device copy of values (device predicates)
        self._dirty: set = set()  # instances whose values changed since they were last evaluated
        self._out = None
        self._launches: dict = {}  # instance -> (what its launch depends on, the recorded launch)
        self.table = np.zeros((world.n, 0), bool)

    def column(self, key) -> int:
        """The column of an instance (a Cond, or (scope, Cond)), added on first use with its parameters at their
        literal values or defaults."""
        if isinstance(key, Cond):
            key = (None, key)
        k = self.cols.get(key)
        if k is not None:
            return k
        if len(self.conds) >= MAX_CONDITIONS:
            raise SkillError(f"more than {MAX_CONDITIONS} condition instances in use")
        c = key[1]
        spec = PREDICATES[c.name]
        lit = dict(c.args)
        row = [float(lit[k]) if k in lit and not isinstance(lit[k], str) else float(skillkit._default(p))
               for k, p in spec.params.items()]
        v = np.tile(np.asarray(row or [0.0], np.float32), (self.world.n, 1))
        k = len(self.conds)
        self.cols[key] = k
        self.keys.append(key)
        self.conds.append(c)
        self.values.append(v)
        self._dev.append(None)
        self._dirty.add(k)
        return k

    def set_values(self, key, agent: int, values: dict, cond: Cond | None = None) -> None:
        """Parameter values of an instance for one agent ("$param" arguments resolved by the caller)."""
        k = self.column(key)
        spec = PREDICATES[self.conds[k].name]
        row = self.values[k][agent]
        for j, name in enumerate(spec.params):
            if name in values and row[j] != np.float32(values[name]):
                row[j] = float(values[name])
                self._dirty.add(k)

    def value(self, agent: int, k: int) -> bool:
        """Whether instance k holds for an agent now (instances added or changed since the last evaluation first)."""
        if k >= self.table.shape[1] or k in self._dirty:
            self.evaluate(cols=[c for c in range(len(self.conds)) if c >= self.table.shape[1] or c in self._dirty])
        return bool(self.table[agent, k])

    def evaluate(self, ids: np.ndarray | None = None, cols: list | None = None) -> np.ndarray:
        """agents x instances, 1 where the instance holds: every instance (or these columns), for all agents (host
        predicates for `ids`, default all)."""
        w = self.world
        n, m = w.n, len(self.conds)
        if self.table.shape[1] < m:
            t = np.zeros((n, m), bool)
            t[:, : self.table.shape[1]] = self.table
            self.table = t
        cols = list(range(m)) if cols is None else list(cols)
        if not cols:
            return self.table
        dev = [k for k in cols if PREDICATES[self.conds[k].name].device]
        if dev:
            from murmind.world import _ops_key

            if self._out is None or self._out.shape[1] < m:
                self._out = wp.zeros((n, MAX_CONDITIONS), dtype=wp.uint8, device=w.cfg.device)
            ctx = skillkit.SkillContext()
            c = w.cfg
            ctx.pos, ctx.vel, ctx.heading = w.pos, w.vel, w.heading
            ctx.nbr, ctx.nbr_dist, ctx.nbr_count, ctx.capacity = w.nbr, w.nbr_dist, w.nbr_count, c.neighbor_capacity
            ctx.half_size, ctx.seed, ctx.tick, ctx.dt = c.half_size, 0, w._tick_zero, 1.0 / c.skill_hz
            for k in dev:
                spec = PREDICATES[self.conds[k].name]
                if self._dev[k] is None or k in self._dirty:
                    self._dev[k] = wp.array(self.values[k], dtype=float, device=c.device)
                ins = [INPUTS[x.partition(":")[0]].bind(w, x.partition(":")[2])
                       for x in spec.inputs if x not in CORE_INPUTS]
                args = [ctx, w.alive, self._dev[k], k, self._out, *ins]
                key = (kernel(spec), _ops_key([(None, None, args)]))
                hit = self._launches.get(k)
                if hit is None or hit[0] != key:  # the arguments changed: pack them again
                    hit = (key, wp.launch(key[0], dim=n, inputs=args, device=c.device, record_cmd=True))
                    self._launches[k] = hit
                hit[1].launch()
            out = fetch(self._out)[0]
            self.table[:, dev] = out[:, dev].astype(bool)
        sel = np.arange(n) if ids is None else np.asarray(ids, int)
        for k in cols:
            spec = PREDICATES[self.conds[k].name]
            if spec.host is not None and len(sel):
                self.table[sel, k] = np.asarray(spec.host(self.cog, sel, self.values[k][sel]), bool)
        self._dirty -= set(cols)
        return self.table


# ---- built-in conditions --------------------------------------------------------------------------
@predicate(name="neighbors_at_least", params={"k": Param(0, 1 << 20, 1, kind="int")},
           description="At least k other agents are in sensing range.")
def neighbors_at_least(i: int, ctx: SkillContext, q: Any):
    return ctx.nbr_count[i] >= q.k


def _message_received(cog, ids, values):
    ch = getattr(cog, "channel", None)
    if ch is None:
        return np.zeros(len(ids), bool)
    return np.array([bool(ch.inbox[a]) for a in ids], bool)


host_predicate("message_received", _message_received, description="A message is waiting in the inbox.")
