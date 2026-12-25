"""Skills as genes: a composite is a linear backbone of blocks, each with its own regulation.

A gene is a composite skill (murmind.skillkit.Composite): blocks run left to right. A block is a Step
that may carry, besides (skill, args, timeout, on_timeout):

    when / unless   activators and repressors: conditions (murmind.conditions) that must all hold / none
                    hold for an alternative to run
    alts            further alternatives, tried in order (a fallback inside the block)
    repeat          how many times the block runs at most ("$p": the gene's parameter p; "inf": no count)
    until           conditions that end the block as soon as they hold, at entry or while it runs:
                    "cond" (the block is done), "cond -> fail", "cond -> wake"
    max_time        simulated seconds the block runs in all; then it stops and wakes the controller
    on_fail         a failed block: "fail" (the gene fails), "next" (go on), "wake" (stop and wake the controller)
    inno            innovation number: the block's lineage (kept through edits of its conditions and parameters)

Semantics (a minimal behavior tree whose sequence is the backbone): a block whose until holds ends
with that outcome. Otherwise the first alternative whose when holds and whose unless does not runs;
when it fails, the next admitted alternative runs; when none is admitted the block is skipped (the
backbone goes on, taking no time); when all admitted ones fail, the block fails. A block that
succeeded runs again until `repeat` runs are done or an until condition holds; a run in which no
alternative is admitted ends the repeats. The timeout bounds the whole block. A block whose skill is
another gene runs it as a sub-gene: its success or failure is that alternative's. Nesting is by
reference only.

Loops: a gene may repeat its whole backbone as one cycle (the composite's `loop`: {"repeat": "inf" | n,
"until": [...], "max_time": s}). The cycle starts over after its last block until the count is done or a
loop until condition holds (checked at the start and while any block runs: done, fail or wake as for a
block); a failed cycle fails the gene. A loop with repeat "inf", and a block with repeat "inf", needs an
until condition or max_time, and stops and wakes the controller when its time cap is up: max_time, at most
skillkit.MAX_LOOP_TIME, which is also the cap of an unbounded loop without max_time. Cycles that take no
time end at the interpreter's bound (MAX_ADVANCE).

Handlers: a loop may also carry `handle`, [{"on": c | "fail", "skill", "args"}], in order. A handler on a condition
c runs its skill as soon as c holds while the loop runs (before the loop's and its blocks' until conditions are
looked at), then the block it interrupted starts again. A handler on "fail" runs when a block of the cycle fails
(after its alternatives), then the cycle starts over from its first block. Either way the loop goes on instead of
ending. A handler runs once per occurrence: again only after its condition has stopped holding or a block of the
loop has ended done. When a condition's handler ended done, the occurrence is handled: until conditions on that same
condition (the loop's and its blocks') do not fire while it lasts. When it failed, they fire as before, so a situation
the handler could not change ends the loop as it would without one. While a handler runs, the loop's until conditions
wait; its time cap does not. A skill that cannot run when its turn comes (not offered now) fails its block when a
handler on "fail" is ready or a handler runs (without one it stops the gene as an invalid call).

A composite without any of these fields runs as before (skillkit.expand_calls), unchanged. One that uses
them (directly or through the genes it references) is structured and runs in the block interpreter
(murmind.cognition).

Text form (what a model sees): `line(name)`, e.g.
    fetch(x, y): step_to(x=$x, y=$y) [!seed_in_sight] → (grab [seed_in_sight] | search_step) ×4 [until seed_in_sight]
"""

from __future__ import annotations

import numpy as np

from murmind import skillkit
from murmind.conditions import PREDICATES, parse_cond, parse_until
from murmind.skillkit import ON_FAIL, Composite, SkillError, Step

ALT_KEYS = {"skill", "args", "when", "unless"}
HANDLER_KEYS = {"on", "skill", "args"}


def check_blocks(steps: list[Step], params: dict) -> None:
    """Raise SkillError if the blocks of a structured composite break a rule or a bound."""
    if len(steps) > skillkit.MAX_BLOCKS:
        raise SkillError(f"a gene has at most {skillkit.MAX_BLOCKS} blocks, this one {len(steps)}")
    for n, s in enumerate(steps):
        where = f"block {n}"
        if not isinstance(s.alts, list) or len(s.alts) + 1 > skillkit.MAX_ALTS:
            raise SkillError(f"{where}: at most {skillkit.MAX_ALTS - 1} alternatives besides its own skill")
        for a in s.alts:
            if not isinstance(a, dict) or "skill" not in a or set(a) - ALT_KEYS:
                raise SkillError(f"{where}: an alternative is {{skill, args, when, unless}}, got {a!r}")
            skillkit.get(a["skill"])
            _check_args(a.get("args") or {}, params, where)
        _check_args(s.args, params, where)
        for o in s.options():
            for slot in ("when", "unless"):
                _check_conds(o[slot], params, f"{where} {slot}", parse_cond)
        _check_conds(s.until, params, f"{where} until", lambda t: parse_until(t)[0])
        _check_repeat(s.repeat, params, where)
        _check_max_time(s.max_time, where)
        if s.repeat == skillkit.INF and not s.until and s.max_time is None:
            raise SkillError(f"{where}: a block that repeats without a count needs an until condition or max_time")
        if s.on_fail not in ON_FAIL:
            raise SkillError(f"{where}: on_fail must be one of {', '.join(ON_FAIL)}, got {s.on_fail!r}")
        if s.inno is not None and (not isinstance(s.inno, int) or isinstance(s.inno, bool)):
            raise SkillError(f"{where}: inno must be an integer")


def _check_repeat(r, params: dict, where: str) -> None:
    if r == skillkit.INF:
        return
    if isinstance(r, str):
        if not r.startswith("$") or r[1:] not in params:
            raise SkillError(f"{where}: repeat {r!r} must be a number, \"inf\" or a parameter of the gene ($name)")
    elif not isinstance(r, int) or isinstance(r, bool) or not 1 <= r <= skillkit.MAX_REPEAT:
        raise SkillError(f"{where}: repeat must be an integer in 1..{skillkit.MAX_REPEAT} or \"inf\", got {r!r}")


def _check_max_time(t, where: str) -> None:
    if t is not None and (not isinstance(t, (int, float)) or isinstance(t, bool) or not np.isfinite(t) or t <= 0):
        raise SkillError(f"{where}: max_time must be a positive number of seconds, got {t!r}")


def check_loop(loop: dict, params: dict) -> None:
    """Raise SkillError if a composite's loop ({"repeat", "until", "max_time"}) breaks a rule or a bound: an unbounded
    loop needs an until condition or max_time."""
    lp = skillkit.loop_dict(loop)
    _check_repeat(lp["repeat"], params, "loop")
    _check_conds(lp["until"], params, "loop until", lambda t: parse_until(t)[0])
    _check_max_time(lp["max_time"], "loop")
    if lp["repeat"] == skillkit.INF and not lp["until"] and lp["max_time"] is None:
        raise SkillError("loop: a loop without a count needs an until condition or max_time")
    hs = lp["handle"]
    if len(hs) > skillkit.MAX_HANDLERS:
        raise SkillError(f"loop: at most {skillkit.MAX_HANDLERS} handlers")
    seen = set()
    for h in hs:
        if not isinstance(h, dict) or set(h) - HANDLER_KEYS or "skill" not in h or not isinstance(h.get("on"), str):
            raise SkillError(f"loop: a handler is {{on, skill, args}}, got {h!r}")
        if h["on"] != "fail":
            _check_conds([h["on"]], params, "loop handler", parse_cond)
        if h["on"] in seen:
            raise SkillError(f"loop: two handlers on {h['on']}")
        seen.add(h["on"])
        skillkit.get(h["skill"])
        if looped(h["skill"]):
            raise SkillError(f"loop: a handler runs a skill without a loop, '{h['skill']}' has one")
        _check_args(h.get("args") or {}, params, "loop handler")


def _check_args(args: dict, params: dict, where: str) -> None:
    for k, v in (args or {}).items():
        if isinstance(v, str) and v.startswith("$") and v[1:] not in params:
            raise SkillError(f"{where}: '{v}' is not a parameter of the gene")


def _check_conds(conds, params: dict, where: str, parse) -> None:
    if not isinstance(conds, list):
        raise SkillError(f"{where}: a list of conditions")
    if len(conds) > skillkit.MAX_CONDS:
        raise SkillError(f"{where}: at most {skillkit.MAX_CONDS} conditions")
    for t in conds:
        c = parse(t)
        for _, v in c.args:
            if isinstance(v, str) and v[1:] not in params:
                raise SkillError(f"{where}: '{v}' in condition '{t}' is not a parameter of the gene")


def composite_of(name: str):
    """The registered composite a name or tool name refers to, else None."""
    s = skillkit.REGISTRY.get(name) or next((x for x in skillkit.REGISTRY.values() if getattr(x, "tool", None) == name), None)
    return s if isinstance(s, Composite) else None


def structured(name: str, depth: int = 0) -> bool:
    """Whether a skill is a gene that needs the block interpreter (its blocks, or a gene it references, use
    conditions, alternatives, repeats or on_fail)."""
    c = composite_of(name)
    if c is None or depth > skillkit.MAX_DEPTH:
        return False
    if c.loop is not None:
        return True
    return any(st.structured for st in c.steps) or any(structured(k, depth + 1) for st in c.steps for k in st.skills())


def looped(name: str, depth: int = 0) -> bool:
    """Whether a skill runs a loop: a gene with a `loop`, or a block that repeats without a count (in it or in a gene
    it references)."""
    c = composite_of(name)
    if c is None or depth > skillkit.MAX_DEPTH:
        return False
    if c.loop is not None or any(st.repeat == skillkit.INF for st in c.steps):
        return True
    return any(looped(k, depth + 1) for st in c.steps for k in st.skills())


def conditions_of(name: str, depth: int = 0) -> list[str]:
    """The condition names a gene uses (when, unless, until; with the genes it references), in order, once each."""
    c = composite_of(name)
    out = []
    if c is None or depth > skillkit.MAX_DEPTH:
        return out
    out += [parse_until(u)[0].name for u in (c.loop or {}).get("until") or []]
    out += [parse_cond(h["on"]).name for h in (c.loop or {}).get("handle") or [] if h["on"] != "fail"]
    for st in c.steps:
        for o in st.options():
            out += [parse_cond(t).name for t in o["when"] + o["unless"]]
        out += [parse_until(u)[0].name for u in st.until]
        for k in st.skills():
            out += conditions_of(k, depth + 1)
    return list(dict.fromkeys(out))


# ---- text form ------------------------------------------------------------------------------------
def _num(v) -> str:
    if isinstance(v, str):
        return v
    if isinstance(v, float) and v.is_integer():
        return f"{int(v)}"
    return f"{v:g}" if isinstance(v, (int, float)) else str(v)


def _call(skill: str, args: dict) -> str:
    if not args:
        return skill
    return f"{skill}({', '.join(f'{k}={_num(v)}' for k, v in args.items())})"


def _gates(when, unless) -> str:
    g = [parse_cond(t).text() for t in when] + ["!" + parse_cond(t).text() for t in unless]
    return f" [{', '.join(g)}]" if g else ""


def block_text(st: Step) -> str:
    """One block in the text form."""
    alts = [_call(o["skill"], o["args"]) + _gates(o["when"], o["unless"]) for o in st.options()]
    out = alts[0] if len(alts) == 1 else f"({' | '.join(alts)})"
    if st.repeat != 1:
        out += f" ×{_rep(st.repeat)}"
    tail = _until_text(st.until)
    if st.timeout:
        tail.append(f"≤{_num(st.timeout)}s" + (" then wake" if st.on_timeout == "wake" else ""))
    if st.max_time is not None:
        tail.append(f"at most {_num(st.max_time)}s in all then wake")
    if st.on_fail != "fail":
        tail.append(f"on fail {st.on_fail}")
    if tail:
        out += f" [{'; '.join(tail)}]"
    return out


def _rep(r) -> str:
    return "∞" if r == skillkit.INF else _num(r)


def _until_text(until) -> list[str]:
    out = []
    for u in until:
        c, o = parse_until(u)
        out.append(f"until {c.text()}" + (f" -> {o}" if o != "done" else ""))
    return out


def loop_text(loop: dict) -> str:
    """The loop part of a gene's text: ` ×∞ [until c; on c2: spread; at most 120s then wake]`."""
    lp = skillkit.loop_dict(loop)
    tail = _until_text(lp["until"])
    tail += [f"on {'fail' if h['on'] == 'fail' else parse_cond(h['on']).text()}: {_call(h['skill'], h.get('args') or {})}"
             for h in lp["handle"]]
    if lp["max_time"] is not None:
        tail.append(f"at most {_num(lp['max_time'])}s then wake")
    return f" ×{_rep(lp['repeat'])}" + (f" [{'; '.join(tail)}]" if tail else "")


def line(name: str) -> str:
    """A gene in one line: `name(params): block → block → ...`; a looped gene: `name(params): loop(block → ...) ×∞
    [until c; at most 120s then wake]`."""
    c = composite_of(name)
    if c is None:
        raise SkillError(f"'{name}' is not a composite skill")
    body = " → ".join(block_text(st) for st in c.steps)
    if c.loop is not None:
        body = f"loop({body}){loop_text(c.loop)}"
    return f"{c.tool or c.name}({', '.join(c.params)}): " + body


def vocabulary(names=None) -> list[str]:
    """Registered conditions (all, or these names), one line each: name(params): description."""
    out = []
    for p in PREDICATES.values():
        if names is not None and p.name not in names:
            continue
        ps = ", ".join(p.params)
        out.append(f"{p.name}{f'({ps})' if ps else ''}: {p.description}")
    return out


# ---- the block interpreter ------------------------------------------------------------------------
MAX_ADVANCE = 64  # interpreter steps in one advance of one agent (beyond it: stop and wake)
FORCE = False  # run every plan in the interpreter (tests: plain composites must run there as they do in plans)
# Runners made from now on keep a record of every loop end and every handler run in `Runner.ends` (records only; a
# reader takes the list away, e.g. murmind.skilllearn.handlers.LoopEnds)
RECORD_ENDS = False

_ABORTED = None


def aborted_kind():
    """The event kind SKILL_ABORTED (defined on first use, between SKILL_FAILED and SKILL_DONE)."""
    global _ABORTED
    if _ABORTED is None:
        from murmind.agents import event_kind

        _ABORTED = event_kind("SKILL_ABORTED", 2.6, "a gene stopped: an until condition or a failure asked to wake")
    return _ABORTED


class _Root:
    """The calls of one decision as a gene: one block per call (literal arguments, the call's timeout)."""

    def __init__(self, calls):
        self.name, self.tool, self.params, self.loop = None, None, {}, None
        self.steps = [Step(c.skill, dict(c.args or {}), c.timeout, "wake") for c in calls]


class Frame:
    """One gene running on one agent: where it is and the values of its parameters."""

    __slots__ = ("gene", "vals", "i", "k", "runs", "deadline", "scope", "cap", "lcap", "it", "h", "fired", "held")

    def __init__(self, gene, vals: dict):
        self.gene, self.vals = gene, vals
        self.i, self.k, self.runs, self.deadline = 0, -1, 0, np.inf
        self.cap, self.lcap, self.it = np.inf, np.inf, 0  # time caps of the block's and the gene's loop, cycles done
        # the loop's handler running (-1: none); handlers that ran for the current occurrence, and conditions handled
        # (bits, by handler)
        self.h, self.fired, self.held = -1, 0, 0
        self.scope = gene.name

    def block(self) -> Step:
        return self.gene.steps[self.i]

    def due(self) -> float:
        """The earliest time at which something of this frame is up (block timeout, block or gene loop cap)."""
        return min(self.deadline, self.cap, self.lcap)

    def state(self) -> dict:
        d = {"gene": self.gene.name, "steps": None if self.gene.name else [s.to_dict() for s in self.gene.steps],
             "vals": self.vals, "i": self.i, "k": self.k, "runs": self.runs,
             "deadline": None if not np.isfinite(self.deadline) else float(self.deadline)}
        if np.isfinite(self.cap) or np.isfinite(self.lcap) or self.it:
            d.update(cap=None if not np.isfinite(self.cap) else float(self.cap),
                     lcap=None if not np.isfinite(self.lcap) else float(self.lcap), it=self.it)
        if self.h >= 0 or self.fired or self.held:
            d.update(h=self.h, fired=self.fired, held=self.held)
        return d

    def handlers(self) -> list:
        return (self.gene.loop or {}).get("handle") or []


class Runner:
    """Runs structured genes for the agents of a Cognition (see the module text): one frame stack per agent, advanced
    when its skill ends, an until condition holds or a block's time is up."""

    def __init__(self, cog):
        from murmind.conditions import Conditions

        self.cog = cog
        n = cog.world.n
        self.stack: dict[int, list[Frame]] = {}
        self.leaf: dict[int, tuple] = {}  # agent -> (call, gene name, block index) of the skill it runs
        self.cond = Conditions(cog.world, cog)
        self.watch = np.zeros((n, 0), bool)
        self.until_at = np.full(n, np.inf)  # earliest block deadline per agent
        self.stats = {"started": 0, "done": 0, "failed": 0, "aborted": 0, "skipped": 0, "leaves": 0}
        # with RECORD_ENDS: one entry per end of an outermost loop ({t, agent, loop, block, cause: until | failed |
        # time_cap | done | cut | other, on: the condition or the failed skill}) and per handler run (cause handled)
        self.record = RECORD_ENDS
        self.ends: list[dict] = []
        self._why: dict[int, tuple] = {}  # agent -> (cause, on) of what last happened that may end a loop
        self._cond = None  # the until condition _until found last
        self._wait: set[int] = set()  # agents whose loop handlers wait for their condition to stop holding

    # ---- conditions ---------------------------------------------------------------------------------
    def _col(self, f: Frame, text: str, a: int):
        c = parse_cond(text)
        scoped = any(isinstance(v, str) for _, v in c.args)
        key = (f.scope, c) if scoped else (None, c)
        k = self.cond.column(key)
        if scoped:
            self.cond.set_values(key, a, {kk: f.vals[v[1:]] for kk, v in c.args if isinstance(v, str)})
        return k

    def _holds(self, f: Frame, text: str, a: int) -> bool:
        return self.cond.value(a, self._col(f, text, a))

    def _until(self, f: Frame, a: int, conds=None) -> str | None:
        held = self._handled_conds(a) if a in self._wait else ()
        for u in f.block().until if conds is None else conds:
            if held and u.partition("->")[0].strip() in held:
                continue
            if self._holds(f, u.partition("->")[0].strip(), a):
                self._cond = u.partition("->")[0].strip()
                return parse_until(u)[1]
        return None

    def _loop_until(self, f: Frame, a: int) -> str | None:
        """The outcome of the gene's loop until condition that holds, if any."""
        lp = f.gene.loop
        return self._until(f, a, lp.get("until") or []) if lp else None

    def _rewatch(self, a: int) -> None:
        cols, dl = [], np.inf
        for f in self.stack.get(a, []):
            if f.h < 0:  # while a handler runs, the loop's and the interrupted block's until conditions wait
                for u in list((f.gene.loop or {}).get("until") or []) + list(f.block().until):
                    cols.append(self._col(f, u.partition("->")[0].strip(), a))
                for j, h in enumerate(f.handlers()):
                    if h["on"] != "fail" and not f.fired >> j & 1:
                        cols.append(self._col(f, h["on"], a))
            dl = min(dl, f.due())
        if self.watch.shape[1] < len(self.cond.conds):
            w = np.zeros((self.watch.shape[0], len(self.cond.conds)), bool)
            w[:, : self.watch.shape[1]] = self.watch
            self.watch = w
        self.watch[a] = False
        self.watch[a, cols] = True
        self.until_at[a] = dl
        self.cog.deadline[a] = dl  # for the records (a skill whose block's time is up ends as "timeout")

    # ---- starting and stopping ----------------------------------------------------------------------
    def start(self, a: int, calls, refs: dict) -> None:
        """Run a decision's calls (some of them structured genes) on agent a."""
        self.forget([a])
        self._why.pop(a, None)
        self.stack[a] = [Frame(_Root(calls), {})]
        self.stats["started"] += 1
        self._n = 0
        self._enter(a, self.stack[a][-1])
        self._settle(a)

    def forget(self, ids, cut: bool = True) -> None:
        for a in np.atleast_1d(np.asarray(ids, int)).tolist():
            st = self.stack.pop(a, None)
            if cut and self.record and st:  # a new decision (or the agent's end) cuts a running loop
                self._log_end(a, st, "cut", None)
            self.leaf.pop(a, None)
            if a < self.watch.shape[0]:
                self.watch[a] = False
            if np.isfinite(self.until_at[a]):
                self.cog.deadline[a] = np.inf
            self.until_at[a] = np.inf

    def _settle(self, a: int) -> None:
        if a in self.stack:
            self._rewatch(a)

    def _stop(self, a: int, kind, info: dict, cause: tuple | None = None) -> None:
        if self.record and self.stack.get(a):
            c = cause or self._why.get(a) or ("other", info.get("reason"))
            self._log_end(a, self.stack[a], *c)
        self._why.pop(a, None)
        self.forget([a], cut=False)
        self.cog._raise(np.array([a]), kind, info)

    # ---- records of loop ends -----------------------------------------------------------------------------
    @staticmethod
    def _outer_loop(stack) -> int | None:
        return next((d for d, f in enumerate(stack) if f.gene.loop is not None), None)

    def _log_end(self, a: int, stack, cause: str, on, **extra) -> None:
        """A loop ended (the outermost on the stack, if any) or a handler ran: one entry of `ends`."""
        d = self._outer_loop(stack)
        if d is None:
            return
        f = stack[d]
        self.ends.append({"t": round(float(self.cog.world.time), 3), "agent": int(a), "loop": f.gene.name,
                          "block": int(f.i), "cause": cause, **({"on": on} if on is not None else {}), **extra})

    # ---- handlers -------------------------------------------------------------------------------------------
    def _pick(self, f: Frame, a: int, fail: bool = False) -> int | None:
        """The first handler of f's loop that may run now: on a failure (fail) or on a condition that holds."""
        if f.h >= 0:
            return None
        for j, h in enumerate(f.handlers()):
            if f.fired >> j & 1 or fail != (h["on"] == "fail"):
                continue
            if fail or self._holds(f, h["on"], a):
                return j
        return None

    def _handle(self, a: int, f: Frame, j: int) -> None:
        """Run handler j of f's loop; the loop goes on when it ends (_result)."""
        h = f.handlers()[j]
        f.h, f.fired = j, f.fired | (1 << j)
        f.deadline = f.cap = np.inf
        if h["on"] != "fail":
            self._wait.add(a)
        self.stats["handled"] = self.stats.get("handled", 0) + 1
        if self.record:
            self._log_end(a, [f], "handled", h["on"], skill=h["skill"])
        self._run(a, f, {"skill": h["skill"], "args": h.get("args") or {}})

    def _handled_conds(self, a: int) -> set:
        """The conditions whose current occurrence a handler of a's loops has handled."""
        return {h["on"] for f in self.stack.get(a, []) if f.held for j, h in enumerate(f.handlers()) if f.held >> j & 1}

    def _occurrences(self, a: int) -> None:
        """Handlers whose condition stopped holding may run again (and their condition is no longer handled)."""
        left = False
        for f in self.stack.get(a, []):
            for j, h in enumerate(f.handlers()):
                bit = 1 << j
                if h["on"] != "fail" and (f.fired | f.held) & bit:
                    if f.h != j and not self._holds(f, h["on"], a):
                        f.fired &= ~bit
                        f.held &= ~bit
                    else:
                        left = True
        if not left:
            self._wait.discard(a)
        self._rewatch(a)

    def _handled(self, a: int, f: Frame, outcome: str) -> None:
        """f's handler ended (done or failed): a condition's handler starts the interrupted block again, a failure's
        handler starts the cycle over."""
        h = f.handlers()[f.h]
        if h["on"] != "fail":  # done: this occurrence of the condition is handled; failed: it is not
            f.held = f.held | (1 << f.h) if outcome == "done" else f.held & ~(1 << f.h)
        f.h = -1
        self._why.pop(a, None)
        if not self._guard(a):
            return
        if h["on"] == "fail":
            f.i = 0
            out = self._loop_until(f, a)
            if out is not None:
                return self._end_loop(a, f, out)
        self._enter(a, f)

    # ---- the semantics ----------------------------------------------------------------------------------
    def _guard(self, a: int) -> bool:
        self._n += 1
        if self._n > MAX_ADVANCE:
            self.stats["aborted"] += 1
            self._stop(a, aborted_kind(), {"reason": "bound", "steps": MAX_ADVANCE}, ("other", "bound"))
            return False
        return True

    def _enter(self, a: int, f: Frame) -> None:
        """Enter f's current block (first run): set its deadline, then check until and try the alternatives."""
        st = f.block()
        f.runs, f.k = 0, -1
        f.deadline = self.cog.world.time + st.timeout if st.timeout else np.inf
        if st.max_time is not None or st.repeat == skillkit.INF:
            f.cap = self.cog.world.time + skillkit.loop_cap(st.max_time, st.repeat == skillkit.INF)
        self._round(a, f)

    def _begin(self, a: int, f: Frame) -> None:
        """Start a gene's frame: a looped gene gets its time cap and checks its loop until first."""
        lp = f.gene.loop
        if lp is not None:
            f.lcap = self.cog.world.time + skillkit.loop_cap(lp.get("max_time"), lp.get("repeat", skillkit.INF) == skillkit.INF)
            self.stats["loops"] = self.stats.get("loops", 0) + 1
            j = self._pick(f, a) if f.handlers() else None
            if j is not None:
                return self._handle(a, f, j)
            out = self._loop_until(f, a)
            if out is not None:
                return self._end_loop(a, f, out)
        self._enter(a, f)

    def _end_loop(self, a: int, f: Frame, outcome: str, reason: str = "until") -> None:
        """f's gene loop ends (f is the top frame): done or fail end the gene, wake stops and wakes the controller."""
        why = ("time_cap", None) if reason == "max_time" else ("done", None) if reason == "count" else ("until", self._cond)
        if outcome == "wake":
            self.stats["aborted"] += 1
            return self._stop(a, aborted_kind(), {"reason": reason, "skill": f.gene.name, "cycles": f.it}, why)
        self._why[a] = why
        self._end_frame(a, "fail" if outcome == "fail" else "done")

    def _round(self, a: int, f: Frame) -> None:
        if not self._guard(a):
            return
        j = self._pick(f, a) if f.handlers() else None
        if j is not None:
            return self._handle(a, f, j)
        out = self._until(f, a)
        if out is not None:
            return self._end_block(a, f, out, until=True)
        self._try(a, f, 0)

    def _admitted(self, f: Frame, o: dict, a: int) -> bool:
        return all(self._holds(f, t, a) for t in o["when"]) and not any(self._holds(f, t, a) for t in o["unless"])

    def _try(self, a: int, f: Frame, k0: int) -> None:
        opts = f.block().options()
        for k in range(k0, len(opts)):
            if self._admitted(f, opts[k], a):
                f.k = k
                return self._run(a, f, opts[k])
        if k0 > 0:  # admitted alternatives failed, no other is admitted
            return self._end_block(a, f, "fail")
        # nothing admitted in this run: skipped (first run) or the repeats end
        if f.runs == 0:
            self.stats["skipped"] += 1
        self._end_block(a, f, "done")

    def _resolve_args(self, f: Frame, args: dict) -> dict:
        return {k: f.vals[v[1:]] if isinstance(v, str) and v.startswith("$") else v for k, v in (args or {}).items()}

    def _run(self, a: int, f: Frame, o: dict) -> None:
        args = self._resolve_args(f, o["args"])
        sub = composite_of(o["skill"])
        if sub is not None:
            if len(self.stack[a]) > skillkit.MAX_DEPTH + 1:
                return self._stop(a, aborted_kind(), {"reason": "depth"}, ("other", "depth"))
            al = self.cog.alleles(a, sub.name) if self.cog.alleles is not None else None
            try:
                vals = skillkit._composite_values(sub, {**(al or {}), **args})
            except SkillError as e:
                return self._invalid(a, str(e))
            g = Frame(sub, vals)
            self.stack[a].append(g)
            return self._begin(a, g)
        from murmind.cognition import _Step

        s = skillkit.get(o["skill"])
        call = _Step(s.tool or s.name, args, None, "wake")
        call.block = f.i
        refs = self.refs_of(a)
        try:
            checked = self.cog._validate(a, call, refs)
        except SkillError as e:  # the skill cannot run now (e.g. not offered)
            self._why[a] = ("failed", call.skill)
            if any(x.h >= 0 for x in self.stack[a]) or any(self._pick(x, a, fail=True) is not None
                                                           for x in self.stack[a] if x.handlers()):
                return self._result(a, f, "fail")  # a handler runs, or one is ready for a failure: the block fails
            return self._invalid(a, str(e), self._why[a])
        self.leaf[a] = (call, f.gene.name, f.i)
        self.stats["leaves"] += 1
        self.cog._apply_call(a, call, refs, checked)

    def refs_of(self, a: int) -> dict:
        return self.cog.refs.get(a, {})

    def _invalid(self, a: int, err: str, cause: tuple = ("other", "invalid")) -> None:
        from murmind.agents import EventKind

        self.cog.errors[a] = err
        self._stop(a, EventKind.INVALID, {}, cause)

    def _end_block(self, a: int, f: Frame, outcome: str, until: bool = False) -> None:
        """f's current block ended: done (or skipped), fail or wake."""
        st = f.block()
        f.deadline = f.cap = np.inf
        if until:
            self._why[a] = ("until", self._cond)
        if outcome == "wake":
            self.stats["aborted"] += 1
            return self._stop(a, aborted_kind(), {"reason": "until", "skill": f.gene.name, "block": f.i})
        if outcome == "fail":
            j = self._pick(f, a, fail=True) if st.on_fail != "next" and f.handlers() else None
            if j is not None:
                return self._handle(a, f, j)
            if st.on_fail == "next":
                outcome = "done"
            elif st.on_fail == "wake":
                self.stats["aborted"] += 1
                return self._stop(a, aborted_kind(), {"reason": "failed", "skill": f.gene.name, "block": f.i})
            else:
                return self._end_frame(a, "fail")
        if f.k >= 0:  # the block ran (not skipped, not ended at entry) and ended done: the handlers may run again
            f.fired = 0
        f.i += 1
        if f.i >= len(f.gene.steps):
            lp = f.gene.loop
            if lp is None:
                return self._end_frame(a, "done")
            f.it += 1  # one cycle done: the next one starts, unless the count is done or a loop until holds
            self.stats["loop_cycles"] = self.stats.get("loop_cycles", 0) + 1
            r = lp.get("repeat", skillkit.INF)
            n = np.inf if r == skillkit.INF else int(f.vals[r[1:]]) if isinstance(r, str) else int(r)
            if f.it >= n:
                return self._end_loop(a, f, "done", "count")
            if not self._guard(a):
                return
            f.i = 0
            j = self._pick(f, a) if f.handlers() else None
            if j is not None:
                return self._handle(a, f, j)
            out = self._loop_until(f, a)
            if out is not None:
                return self._end_loop(a, f, out)
        self._enter(a, f)

    def _end_frame(self, a: int, outcome: str) -> None:
        from murmind.agents import EventKind

        stack = self.stack[a]
        g = stack.pop()
        if self.record and g.gene.loop is not None and self._outer_loop(stack) is None:
            self._log_end(a, [g], *(self._why.pop(a, None) or (("done" if outcome == "done" else "failed"), None)))
        if not stack:
            self.stats["done" if outcome == "done" else "failed"] += 1
            return self._stop(a, EventKind.SKILL_DONE if outcome == "done" else EventKind.SKILL_FAILED, {})
        self._result(a, stack[-1], outcome)

    def _result(self, a: int, f: Frame, outcome: str) -> None:
        """The running alternative of f's current block ended (a skill or a sub-gene)."""
        if f.h >= 0:
            return self._handled(a, f, outcome)
        if outcome == "fail":
            if not self._guard(a):
                return
            return self._try(a, f, f.k + 1)
        f.runs += 1
        r = f.block().repeat
        n = np.inf if r == skillkit.INF else int(f.vals[r[1:]]) if isinstance(r, str) else int(r)
        if f.runs >= n:
            return self._end_block(a, f, "done")
        self._round(a, f)

    # ---- once per check -----------------------------------------------------------------------------------
    def on_check(self, done: np.ndarray, failed: np.ndarray, now: float) -> tuple[np.ndarray, np.ndarray]:
        """Advance the agents running genes; returns the done and failed agents that are not theirs."""
        if not self.stack:
            return done, failed
        mine = np.zeros(self.cog.world.n, bool)
        mine[list(self.stack)] = True
        if self.cond.conds:
            self.cond.evaluate(np.array(list(self.stack), int))
        for a in sorted(self._wait):
            if a in self.stack:
                self._occurrences(a)
            else:
                self._wait.discard(a)
        for kind, ids in (("done", done[mine[done]]), ("fail", failed[mine[failed]])):
            for a in ids.tolist():
                if a in self.stack:
                    self._n = 0
                    lf = self.leaf.pop(a, None)
                    if kind == "fail" and lf is not None:
                        self._why[a] = ("failed", lf[0].skill)
                    self._result(a, self.stack[a][-1], kind)
                    self._settle(a)
        act = np.array(sorted(self.stack), int)
        if len(act):
            late = act[now >= self.until_at[act]]
            for a in late.tolist():
                self._timeout(a, now)
            act = np.array(sorted(self.stack), int)
        if len(act) and self.watch.shape[1] and self.cond.conds:
            t = self.cond.table
            hit = act[(t[act][:, : self.watch.shape[1]] & self.watch[act][:, : t.shape[1]]).any(1)]
            for a in hit.tolist():
                self._hit(a)
        return done[~mine[done]], failed[~mine[failed]]

    def _timeout(self, a: int, now: float) -> None:
        from murmind.agents import EventKind

        stack = self.stack[a]
        d = next(d for d, f in enumerate(stack) if now >= f.due())  # the outermost frame whose time is up
        f = stack[d]
        if now >= f.lcap or now >= f.cap:  # a loop's time cap: it stops and wakes the controller
            gene = now >= f.lcap
            del stack[d + 1:]
            self.leaf.pop(a, None)
            self.stats["loop_capped"] = self.stats.get("loop_capped", 0) + 1
            if gene:
                return self._end_loop(a, f, "wake", "max_time")
            self.stats["aborted"] += 1
            return self._stop(a, aborted_kind(), {"reason": "max_time", "skill": f.gene.name, "block": f.i},
                              ("time_cap", None))
        if f.block().on_timeout == "next":
            del stack[d + 1:]
            self.leaf.pop(a, None)
            self._n = 0
            self._end_block(a, f, "done")
        else:  # wake the controller; the block runs on (as a plan does) unless a new decision replaces it
            f.deadline = np.inf
            self.cog._raise(np.array([a]), EventKind.TIMEOUT)
        self._settle(a)

    def _hit(self, a: int) -> None:
        stack = self.stack.get(a)
        if not stack:
            return
        for d, f in enumerate(stack):  # the outermost loop handler, loop or block whose condition holds
            if f.h >= 0:  # a handler of this loop runs: its conditions wait
                continue
            j = self._pick(f, a) if f.handlers() else None
            if j is not None:
                del stack[d + 1:]
                self.leaf.pop(a, None)
                self._n = 0
                self._handle(a, f, j)
                self._settle(a)
                return
            out = self._loop_until(f, a)
            if out is not None:
                del stack[d + 1:]
                self.leaf.pop(a, None)
                self._n = 0
                self._end_loop(a, f, out)
                self._settle(a)
                return
            out = self._until(f, a)
            if out is not None:
                del stack[d + 1:]
                self.leaf.pop(a, None)
                self._n = 0
                self._end_block(a, f, out, until=True)
                self._settle(a)
                return

    # ---- checkpoints ----------------------------------------------------------------------------------
    def save_state(self) -> dict:  # not state_dict: the Cognition's checkpoint saves it (murmind.checkpoint)
        return {"stack": {a: [f.state() for f in st] for a, st in self.stack.items()},
                "leaf": {a: [v[0].skill, v[0].args, v[1], v[2]] for a, v in self.leaf.items()},
                "conds": [[s, c.name, [list(x) for x in c.args]] for s, c in self.cond.keys],
                "values": [v.tolist() for v in self.cond.values], "stats": dict(self.stats)}

    def load_state(self, d: dict) -> None:
        from murmind.cognition import _Step
        from murmind.conditions import Cond

        self.stack, self.leaf = {}, {}
        for s, name, args in d["conds"]:
            k = self.cond.column((s, Cond(name, tuple(tuple(x) for x in args))))
            self.cond.values[k][:] = np.asarray(d["values"][k], np.float32)
            self.cond._dirty.add(k)
        for a, frames in d["stack"].items():
            st = []
            for fd in frames:
                g = composite_of(fd["gene"]) if fd["gene"] else _Root([])
                if not fd["gene"]:
                    g.steps = [Step(**x) for x in fd["steps"]]
                f = Frame(g, dict(fd["vals"]))
                f.i, f.k, f.runs = fd["i"], fd["k"], fd["runs"]
                f.deadline = np.inf if fd["deadline"] is None else fd["deadline"]
                f.cap = np.inf if fd.get("cap") is None else fd["cap"]
                f.lcap = np.inf if fd.get("lcap") is None else fd["lcap"]
                f.it = int(fd.get("it", 0))
                f.h, f.fired, f.held = int(fd.get("h", -1)), int(fd.get("fired", 0)), int(fd.get("held", 0))
                st.append(f)
            self.stack[int(a)] = st
        for a, (skill, args, gene, blk) in d["leaf"].items():
            c = _Step(skill, args, None, "wake")
            c.block = blk
            self.leaf[int(a)] = (c, gene, blk)
        self.stats = dict(d["stats"])
        self._wait = {a for a, st in self.stack.items() if any(f.fired or f.held for f in st)}
        for a in self.stack:
            self._rewatch(a)
