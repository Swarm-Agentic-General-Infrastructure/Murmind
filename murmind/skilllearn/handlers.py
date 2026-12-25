"""Handling a situation inside a loop instead of ending it: loop ends by cause, and handlers mined from them.

A looped skill (murmind.genes) ends before its time cap when a condition ends it (a loop's or a block's until) or a
block fails, and every such end asks the model. A handler (the loop's `handle`, edit add_handler) runs a skill when
the condition holds or a block fails, and the loop goes on. This module finds which ends to handle and with what:

    LoopEnds(libs)    reads the interpreter's record of loop ends (murmind.genes.RECORD_ENDS, Runner.ends) once per
                      window or generation (`observe(ends, rows)`). Per agent it counts the ends of each loop by cause
                      ("until" with its condition, "failed" with the skill that failed, "time_cap", "done", "cut": a
                      new decision or the agent's end) and handler runs ("handled"), and pairs every end by a
                      condition or a failure with the skill the model chose right after (the agent's next decision).
                      The tallies of the last `memory` windows make the lineage's own record, inherited at births
                      like evidence. `record(alive)` gives the window's counts for the records.
    Handle            an operator (like Summarize for call sequences): with probability `p`, the agent's most frequent
                      (loop, cause) pair of its lineage becomes a handler of that loop, on the condition, or on "fail"
                      for a failure. The handler runs the skill the model chose most often after that end, the first
                      such choice the phase allows (murmind.skilllearn.phases); else, with `fallback`, a skill drawn from
                      the allowed ones. At most `max_handlers` per loop.

    libs = SkillLibraries(n, base, operators=[..., Handle(p=0.2)])
    ends = LoopEnds(libs)                    # also sets genes.RECORD_ENDS
    ... every window: ends.observe(take_ends(cog), log_rows, alive); row["loop_ends"] = ends.record(alive)
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from murmind import genes, registry, skillkit
from murmind.skilllearn.edits import (EditError, Edit, _rules, adopt_definition, apply_edit, definition, genes_of,
                                      next_inno, replace_in_library)

ABORT = ("until", "failed", "other")  # ends before the time cap that ask the model
HANDLEABLE = ("until", "failed")
GROUPS = {"until": "abort", "failed": "abort", "other": "abort", "time_cap": "time_cap", "done": "done", "cut": "cut",
          "handled": "handled"}


def take_ends(cog) -> list[dict]:
    """The interpreter's loop-end entries since the last call (empty without a running interpreter)."""
    run = getattr(cog, "genes", None)
    if run is None or not getattr(run, "ends", None):
        return []
    out, run.ends = run.ends, []
    return out


def _key(e: dict) -> str:
    return f"{e['loop']}|{e['cause']}|{e.get('on') or ''}"


def split_key(k: str) -> tuple[str, str, str]:
    loop, cause, on = k.split("|", 2)
    return loop, cause, on


class LoopEnds:
    """Loop ends by cause and the model's choice after each (see the module text). memory: windows of a lineage's
    tallies kept (default the libraries' memory). top: causes listed in a record."""

    def __init__(self, libs, memory: int | None = None, top: int = 8):
        self.libs, self.top = libs, int(top)
        self.memory = int(libs.memory if memory is None else memory)
        self.lineage: list[list[dict]] = [[] for _ in range(libs.n)]  # per agent: tallies {key: [ends, {choice: n}]}
        self.waiting: dict[int, str] = {}  # agent -> key of its last end that waits for the next decision
        self.counts: Counter = Counter()  # this window: ends by group, and handler runs
        self.causes: Counter = Counter()  # this window: ends and handler runs by cause and condition or skill
        libs.loop_ends = self
        genes.RECORD_ENDS = True  # interpreters made from now on record loop ends

    def observe(self, ends, rows, alive=None) -> None:
        """One window's loop ends (Runner.ends entries) and decision rows (DecisionLog rows)."""
        now: dict[int, dict] = {}
        evs = [(float(e["t"]), 0, k, e) for k, e in enumerate(ends)]
        evs += [(float(r["t"]), 1, k, r) for k, r in enumerate(rows) if r.get("type") is None
                and r.get("agent") is not None and r.get("t") is not None and r.get("error") is None
                and r.get("decision") is not None]
        for _, kind, _, x in sorted(evs, key=lambda v: (v[0], v[1], v[2])):
            a = int(x["agent"])
            if kind == 0:
                c = x["cause"]
                self.counts[GROUPS.get(c, "abort")] += 1
                self.causes[c + (f":{x['on']}" if x.get("on") else "") + (f"->{x['skill']}" if c == "handled" else "")] += 1
                if c in HANDLEABLE:
                    k = _key(x)
                    t = now.setdefault(a, {}).setdefault(k, [0, {}])
                    t[0] += 1
                    self.waiting[a] = k
                elif c != "handled":
                    self.waiting.pop(a, None)
                continue
            k = self.waiting.pop(a, None)
            calls = (x.get("decision") or {}).get("skill_calls") or []
            if k is None or not calls:
                continue
            t = now.setdefault(a, {}).setdefault(k, [0, {}])
            s = calls[0]["skill"]
            t[1][s] = t[1].get(s, 0) + 1
        for a in range(self.libs.n):
            if alive is not None and not alive[a] and a not in now:
                continue
            self.lineage[a] = (self.lineage[a] + [now.get(a, {})])[-self.memory:] if self.memory > 0 else []

    def tally(self, agent: int) -> dict[str, tuple[int, Counter]]:
        """The lineage's ends of each (loop, cause, condition or skill) and the model's choices after them."""
        out: dict[str, list] = {}
        for t in self.lineage[agent]:
            for k, (n, ch) in t.items():
                e = out.setdefault(k, [0, Counter()])
                e[0] += n
                e[1].update(ch)
        return {k: (v[0], v[1]) for k, v in out.items()}

    def inherit(self, children, parents) -> None:
        for c, p in zip(np.asarray(children, int).tolist(), np.asarray(parents, int).tolist()):
            self.lineage[c] = [{k: [v[0], dict(v[1])] for k, v in t.items()} for t in self.lineage[p]]
            self.waiting.pop(c, None)

    def record(self, alive=None) -> dict:
        """This window's loop ends by group (abort, time_cap, done, cut) and handler runs (handled), the most frequent
        causes, and the handlers: added by the operators since the last record, and held by the living agents' libraries
        (skills with handlers, handlers in them). Resets the window's counts."""
        libs = self.libs
        added = sum(1 for e in libs.events if e.get("added") and (e.get("op") == Handle.name or (
            (e.get("edit") or {}).get("op") == "add_handler")))
        held = {s for a, lib in enumerate(libs.libs) if alive is None or alive[a] for s in lib}
        hs = [len(((getattr(skillkit.REGISTRY.get(s), "loop", None)) or {}).get("handle") or []) for s in held]
        out = {**{g: self.counts.get(g, 0) for g in ("abort", "time_cap", "handled", "done", "cut")},
               "causes": dict(sorted(self.causes.items(), key=lambda x: (-x[1], x[0]))[: self.top]),
               "handlers": {"added": added, "skills": sum(1 for h in hs if h), "kept": sum(hs)}}
        self.counts, self.causes = Counter(), Counter()
        return out

    def state_dict(self) -> dict:
        return {"lineage": self.lineage, "waiting": {str(a): k for a, k in self.waiting.items()},
                "counts": dict(self.counts), "causes": dict(self.causes)}

    def load_state_dict(self, d: dict) -> None:
        self.lineage = [[{k: [v[0], dict(v[1])] for k, v in t.items()} for t in lin] for lin in d["lineage"]]
        self.waiting = {int(a): k for a, k in d.get("waiting", {}).items()}
        self.counts, self.causes = Counter(d.get("counts", {})), Counter(d.get("causes", {}))


def _needs_args(name: str) -> bool:
    """Whether a skill has a parameter a caller must give (no default)."""
    s = skillkit.REGISTRY.get(name)
    return any(getattr(q, "model", True) and q.default is None for q in (getattr(s, "params", None) or {}).values())


class Handle:
    """With probability `p`, a loop of the agent's library gets a handler for the end its lineage saw most often (at
    least `min_ends` times in the LoopEnds tally, libs.loop_ends): on the condition that ended it, or on "fail" for a
    failed block. The handler's skill is the one the model chose most often right after such an end, if the phase
    allows it and it runs without a loop or required arguments; else, with `fallback`, a random allowed skill
    (`skills`: fn(libs, agent) -> names, default the agent's offered skills). At most `max_handlers` per loop."""

    name = "handle"

    def __init__(self, p: float = 0.1, max_handlers: int = 2, min_ends: int = 2, skills=None, fallback: bool = True,
                 allowed=None):
        self.p, self.max_handlers, self.min_ends = float(p), int(max_handlers), int(min_ends)
        self.skills, self.fallback = skills, fallback
        self.allowed = None if allowed is None else set(allowed)

    def _usable(self, s: str, loop: str) -> bool:
        return s != loop and s in skillkit.REGISTRY and not genes.looped(s) and not _needs_args(s)

    def __call__(self, libs, agent: int, rng) -> list[dict]:
        if rng.random() >= self.p:
            return []
        le = getattr(libs, "loop_ends", None)
        if le is None:
            return []
        own = set(genes_of(libs, agent))
        cands = []
        for k, (n, ch) in le.tally(agent).items():
            loop, cause, on = split_key(k)
            if loop in own and cause in HANDLEABLE and n >= self.min_ends:
                cands.append((-n, k, loop, cause, on, ch))
        rules = _rules(self, libs)
        for neg, k, loop, cause, on, ch in sorted(cands, key=lambda c: (c[0], c[1])):
            defn = definition(loop, libs)
            if defn.get("loop") is None:
                continue
            have = skillkit.loop_dict(defn["loop"])["handle"]
            trig = "fail" if cause == "failed" else on
            if len(have) >= min(self.max_handlers, skillkit.MAX_HANDLERS) or any(h["on"] == trig for h in have):
                continue
            mined = [s for s, _ in sorted(ch.items(), key=lambda x: (-x[1], x[0])) if self._usable(s, loop)]
            opts = [(s, True) for s in mined]
            if self.fallback:
                pool = [s for s in Edit(skills=self.skills, allowed=self.allowed)._skills(libs, agent)
                        if self._usable(s, loop) and s not in mined]
                opts += [(pool[j], False) for j in rng.permutation(len(pool)).tolist()]
            for s, was_mined in opts:
                e = {"op": "add_handler", "on": trig, "skill": s}
                if rules is not None and not rules.permits(defn, e):
                    continue
                try:
                    child = apply_edit(defn, e, lambda: next_inno(libs))
                except EditError:
                    continue
                name = adopt_definition(libs, agent, child, loop, self.name)
                if name is not None and replace_in_library(libs, agent, loop, name):
                    return [{"op": self.name, "agent": agent, "added": name, "from": loop, "edit": e,
                             "cause": f"{cause}:{on}" if on else cause, "ends": -neg, "mined": was_mined}]
                break  # the loop with this handler does not enter: try the next end
        return []


registry.register("operator", "handle", Handle, description=(Handle.__doc__ or "").strip().split("\n")[0])
