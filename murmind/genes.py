"""Skills as genes: a composite is a linear backbone of blocks, each with its own regulation.

A gene is a composite skill (murmind.skillkit.Composite): blocks run left to right. A block is a Step
that may carry, besides (skill, args, timeout, on_timeout):

    when / unless   activators and repressors: conditions (murmind.conditions) that must all hold / none
                    hold for an alternative to run
    alts            further alternatives, tried in order (a fallback inside the block)
    repeat          how many times the block runs at most ("$p": the gene's parameter p)
    until           conditions that end the block as soon as they hold, at entry or while it runs:
                    "cond" (the block is done), "cond -> fail", "cond -> wake"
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
        r = s.repeat
        if isinstance(r, str):
            if not r.startswith("$") or r[1:] not in params:
                raise SkillError(f"{where}: repeat {r!r} must be a number or a parameter of the gene ($name)")
        elif not isinstance(r, int) or isinstance(r, bool) or not 1 <= r <= skillkit.MAX_REPEAT:
            raise SkillError(f"{where}: repeat must be an integer in 1..{skillkit.MAX_REPEAT}, got {r!r}")
        if s.on_fail not in ON_FAIL:
            raise SkillError(f"{where}: on_fail must be one of {', '.join(ON_FAIL)}, got {s.on_fail!r}")
        if s.inno is not None and (not isinstance(s.inno, int) or isinstance(s.inno, bool)):
            raise SkillError(f"{where}: inno must be an integer")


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
    return any(st.structured for st in c.steps) or any(structured(k, depth + 1) for st in c.steps for k in st.skills())


def conditions_of(name: str, depth: int = 0) -> list[str]:
    """The condition names a gene uses (when, unless, until; with the genes it references), in order, once each."""
    c = composite_of(name)
    out = []
    if c is None or depth > skillkit.MAX_DEPTH:
        return out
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
        out += f" ×{_num(st.repeat)}"
    tail = []
    for u in st.until:
        c, o = parse_until(u)
        tail.append(f"until {c.text()}" + (f" -> {o}" if o != "done" else ""))
    if st.timeout:
        tail.append(f"≤{_num(st.timeout)}s" + (" then wake" if st.on_timeout == "wake" else ""))
    if st.on_fail != "fail":
        tail.append(f"on fail {st.on_fail}")
    if tail:
        out += f" [{'; '.join(tail)}]"
    return out


def line(name: str) -> str:
    """A gene in one line: `name(params): block → block → ...`."""
    c = composite_of(name)
    if c is None:
        raise SkillError(f"'{name}' is not a composite skill")
    return f"{c.tool or c.name}({', '.join(c.params)}): " + " → ".join(block_text(st) for st in c.steps)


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
        self.name, self.tool, self.params = None, None, {}
        self.steps = [Step(c.skill, dict(c.args or {}), c.timeout, "wake") for c in calls]


class Frame:
    """One gene running on one agent: where it is and the values of its parameters."""

    __slots__ = ("gene", "vals", "i", "k", "runs", "deadline", "scope")

    def __init__(self, gene, vals: dict):
        self.gene, self.vals = gene, vals
        self.i, self.k, self.runs, self.deadline = 0, -1, 0, np.inf
        self.scope = gene.name

    def block(self) -> Step:
        return self.gene.steps[self.i]

    def state(self) -> dict:
        return {"gene": self.gene.name, "steps": None if self.gene.name else [s.to_dict() for s in self.gene.steps],
                "vals": self.vals, "i": self.i, "k": self.k, "runs": self.runs,
                "deadline": None if not np.isfinite(self.deadline) else float(self.deadline)}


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

    def _until(self, f: Frame, a: int) -> str | None:
        for u in f.block().until:
            if self._holds(f, u.partition("->")[0].strip(), a):
                return parse_until(u)[1]
        return None

    def _rewatch(self, a: int) -> None:
        cols, dl = [], np.inf
        for f in self.stack.get(a, []):
            for u in f.block().until:
                cols.append(self._col(f, u.partition("->")[0].strip(), a))
            dl = min(dl, f.deadline)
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
        self.stack[a] = [Frame(_Root(calls), {})]
        self.stats["started"] += 1
        self._n = 0
        self._enter(a, self.stack[a][-1])
        self._settle(a)

    def forget(self, ids) -> None:
        for a in np.atleast_1d(np.asarray(ids, int)).tolist():
            self.stack.pop(a, None)
            self.leaf.pop(a, None)
            if a < self.watch.shape[0]:
                self.watch[a] = False
            if np.isfinite(self.until_at[a]):
                self.cog.deadline[a] = np.inf
            self.until_at[a] = np.inf

    def _settle(self, a: int) -> None:
        if a in self.stack:
            self._rewatch(a)

    def _stop(self, a: int, kind, info: dict) -> None:
        self.forget([a])
        self.cog._raise(np.array([a]), kind, info)

    # ---- the semantics ----------------------------------------------------------------------------------
    def _guard(self, a: int) -> bool:
        self._n += 1
        if self._n > MAX_ADVANCE:
            self.stats["aborted"] += 1
            self._stop(a, aborted_kind(), {"reason": "bound", "steps": MAX_ADVANCE})
            return False
        return True

    def _enter(self, a: int, f: Frame) -> None:
        """Enter f's current block (first run): set its deadline, then check until and try the alternatives."""
        st = f.block()
        f.runs, f.k = 0, -1
        f.deadline = self.cog.world.time + st.timeout if st.timeout else np.inf
        self._round(a, f)

    def _round(self, a: int, f: Frame) -> None:
        if not self._guard(a):
            return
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
                return self._stop(a, aborted_kind(), {"reason": "depth"})
            al = self.cog.alleles(a, sub.name) if self.cog.alleles is not None else None
            try:
                vals = skillkit._composite_values(sub, {**(al or {}), **args})
            except SkillError as e:
                return self._invalid(a, str(e))
            g = Frame(sub, vals)
            self.stack[a].append(g)
            return self._enter(a, g)
        from murmind.cognition import _Step

        s = skillkit.get(o["skill"])
        call = _Step(s.tool or s.name, args, None, "wake")
        call.block = f.i
        try:
            self.cog._validate(a, call, self.refs_of(a))
        except SkillError as e:
            return self._invalid(a, str(e))
        self.leaf[a] = (call, f.gene.name, f.i)
        self.stats["leaves"] += 1
        self.cog._apply_call(a, call, self.refs_of(a))

    def refs_of(self, a: int) -> dict:
        return self.cog.refs.get(a, {})

    def _invalid(self, a: int, err: str) -> None:
        from murmind.agents import EventKind

        self.cog.errors[a] = err
        self._stop(a, EventKind.INVALID, {})

    def _end_block(self, a: int, f: Frame, outcome: str, until: bool = False) -> None:
        """f's current block ended: done (or skipped), fail or wake."""
        st = f.block()
        f.deadline = np.inf
        if outcome == "wake":
            self.stats["aborted"] += 1
            return self._stop(a, aborted_kind(), {"reason": "until", "skill": f.gene.name, "block": f.i})
        if outcome == "fail":
            if st.on_fail == "next":
                outcome = "done"
            elif st.on_fail == "wake":
                self.stats["aborted"] += 1
                return self._stop(a, aborted_kind(), {"reason": "failed", "skill": f.gene.name, "block": f.i})
            else:
                return self._end_frame(a, "fail")
        f.i += 1
        if f.i >= len(f.gene.steps):
            return self._end_frame(a, "done")
        self._enter(a, f)

    def _end_frame(self, a: int, outcome: str) -> None:
        from murmind.agents import EventKind

        stack = self.stack[a]
        stack.pop()
        if not stack:
            self.stats["done" if outcome == "done" else "failed"] += 1
            return self._stop(a, EventKind.SKILL_DONE if outcome == "done" else EventKind.SKILL_FAILED, {})
        self._result(a, stack[-1], outcome)

    def _result(self, a: int, f: Frame, outcome: str) -> None:
        """The running alternative of f's current block ended (a skill or a sub-gene)."""
        if outcome == "fail":
            if not self._guard(a):
                return
            return self._try(a, f, f.k + 1)
        f.runs += 1
        r = f.block().repeat
        n = int(f.vals[r[1:]]) if isinstance(r, str) else int(r)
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
        for kind, ids in (("done", done[mine[done]]), ("fail", failed[mine[failed]])):
            for a in ids.tolist():
                if a in self.stack:
                    self._n = 0
                    self.leaf.pop(a, None)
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
        d = next(d for d, f in enumerate(stack) if now >= f.deadline)  # the outermost block whose time is up
        f = stack[d]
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
        for d, f in enumerate(stack):  # the outermost block whose until holds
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
                st.append(f)
            self.stack[int(a)] = st
        for a, (skill, args, gene, blk) in d["leaf"].items():
            c = _Step(skill, args, None, "wake")
            c.block = blk
            self.leaf[int(a)] = (c, gene, blk)
        self.stats = dict(d["stats"])
        for a in self.stack:
            self._rewatch(a)
