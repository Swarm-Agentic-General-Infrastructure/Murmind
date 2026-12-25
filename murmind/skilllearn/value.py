"""The observed value of learned skills: calls and hits per lineage, forgetting by value, transfer by value.

A hit is a decision that a user-supplied outcome signal calls good, e.g. the agent delivered within
60 s after it (murmind.dataset.Later). Every learned skill in a library has an origin: the agent and
the operator that added it to a library. Copies of a skill inherited at births and received over
the local channel keep the origin of the copy they came from, so the tally of an origin counts the
decisions of every agent that holds a copy of it (`shared=False`: each copy starts with a copy of
the tally and counts on its own).

An origin also counts its reference: by default the first base skill the learned skill runs (its
first primitive; for a preset the skill it presets), called by the same holders. A learned skill
with at least `min_calls` calls whose hit rate is below that of its reference (also with at least
`min_calls` calls), or below a fixed rate, is judged worse and can be forgotten.

    value = SkillValue(libs, min_calls=5, decay=0.9)        # libs.value = value
    later = Later(window=60.0)                               # the outcome signal (murmind.dataset)
    ... every window of a run ...
    later.add(new_deliveries, horizon=world.time)
    value.update(log.rows, later)                            # decisions wait until their outcome is known
    value.forget(alive=alive)                                # learned skills judged worse leave the libraries

Forgetting at births instead: `ValueForget()` among the libraries' operators. Transfer by value:
with a SkillValue attached, skill messages carry the sender's tally (`value`); `Periodic(pick="value")`
sends the skill with the best hit rate that is not judged worse, and the `ValueAtLeast` acceptance
rule takes only skills whose carried rate reaches their reference or a fixed rate.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from murmind import registry, skillkit


def first_skill(name: str) -> str:
    """The first base skill a learned skill runs: the first leaf of a composite, the base of a preset."""
    from murmind.skilllearn.libraries import leaf_skills

    leaves = leaf_skills(name)
    leaf = leaves[0] if leaves else name
    sk = skillkit.REGISTRY.get(leaf) or next((x for x in skillkit.REGISTRY.values() if getattr(x, "tool", None) == leaf), None)
    if isinstance(sk, skillkit.SkillSpec) and sk.base is not None:
        return sk.base.tool or sk.base.name
    return leaf


def _calls(row: dict) -> list[str]:
    """The distinct skills a valid decision row called, in order."""
    if row.get("type") is not None or row.get("error") is not None or row.get("agent") is None:
        return []
    calls = (row.get("decision") or {}).get("skill_calls") or []
    out = []
    for c in calls:
        s = c.get("skill")
        if s is not None and s not in out:
            out.append(s)
    return out


class SkillValue:
    """Calls and hits of the learned skills of SkillLibraries, per origin (see the module text).

    reference: None (the skill's first base skill, `first_skill`), a callable skill -> name of the reference skill or
    a fixed rate, or a fixed rate for every skill. min_calls: calls (after decay) a rate needs before it counts.
    decay: tallies are multiplied by it at every update. margin: worse means below the reference by more than this.
    shared: copies share their origin's tally (False: each copy counts on its own from a copy of it).
    clock: fn() -> the current time (e.g. lambda: world.time), to note when a newborn takes a slot.
    against: whose calls of the reference skill count for an origin's reference rate: "holders" (the agents that hold
    the origin, default), "others" (the agents that do not hold the skill: a holder's later decisions, shaped by the
    skill itself, do not set its bar) or "all" (every agent).

    A slot that a newborn takes over holds another individual with other skills: decision rows of an earlier
    occupant (an older `born`, or none, after a birth of the slot; the decision records' `born` field, or the time
    `clock` gave at the birth) are not counted for the newborn's skills.
    Time per call: the simulated seconds from a decision that called a skill to the agent's next decision are its
    span; `of` reports seconds_per_call. measure: how a skill is judged against its reference, "rate" (hits per
    call, the default), "per_time" (hits per call divided by the mean span) or "per_second" (successes per simulated
    second it covered: the outcome's events from each call to the agent's next decision, over the time from the call to
    that decision; the outcome needs `count(row, until)`, e.g. murmind.dataset.Later, and a span counts once its
    events are known). call_cost: a deliberation cost lambda per model call (score = hits - lambda * calls, per call
    or per second; 0, the default, changes nothing).
    """

    def __init__(self, libs, reference: Callable[[str], str | float] | float | None = None, min_calls: float = 5.0,
                 decay: float = 1.0, margin: float = 0.0, shared: bool = True, clock: Callable[[], float] | None = None,
                 measure: str = "rate", call_cost: float = 0.0, against: str = "holders"):
        if measure not in ("rate", "per_time", "per_second"):
            raise ValueError(f"measure: rate, per_time or per_second, not {measure!r}")
        if against not in ("holders", "others", "all"):
            raise ValueError('SkillValue.against must be "holders", "others" or "all"')
        self.measure, self.call_cost = measure, float(call_cost)
        self.last: dict[int, list] = {}  # agent -> [time of its last decision, its origins (own), (ref)]
        self.libs = libs
        self.reference = reference
        self.against = against
        self.min_calls, self.decay, self.margin, self.shared = float(min_calls), float(decay), float(margin), shared
        self.tally: dict[int, dict] = {}  # origin -> {"skill", "ref", "calls", "hits", "ref_calls", "ref_hits", ...}
        self.origin: list[dict[str, int]] = [{} for _ in range(libs.n)]  # agent -> skill -> origin
        self.pending: list[list] = []  # [decision row, [[origin, "own" | "ref"], ...]] waiting for their outcome
        self.spans: list[list] = []  # per_second: [decision row, end time, origins] whose events are not known yet
        self.next_id = 0
        self.forgotten = 0
        self.clock = clock
        self.born: dict[int, float] = {}  # slot -> birth time of its latest occupant, for slots that have had a birth
        first: dict[str, int] = {}
        for a, lib in enumerate(libs.libs):  # skills held before: one origin per skill
            for s in lib:
                if s not in first:
                    first[s] = self._new(s, a, "initial")
                self.origin[a][s] = first[s]
        libs.value = self

    # ---- origins --------------------------------------------------------------------------------------
    def _ref(self, skill: str):
        r = self.reference
        if r is None:
            try:
                return first_skill(skill)
            except Exception:  # noqa: BLE001  not a registered skill
                return None
        if callable(r):
            return r(skill)
        return float(r)

    def _new(self, skill: str, agent: int, how: str, copy: dict | None = None) -> int:
        o = self.next_id
        self.next_id += 1
        if copy is not None:
            self.tally[o] = {**copy, "agent": int(agent), "how": how, "parent": copy.get("id")}
        else:
            self.tally[o] = {"skill": skill, "ref": self._ref(skill), "calls": 0.0, "hits": 0.0, "ref_calls": 0.0,
                             "ref_hits": 0.0, "agent": int(agent), "generation": self.libs.generation, "how": how,
                             "time": 0.0, "spans": 0.0, "ref_time": 0.0, "ref_spans": 0.0}
        self.tally[o]["id"] = o
        return o

    def entered(self, agent: int, skill: str) -> None:
        """A skill joined an agent's library (SkillLibraries.add): a new origin."""
        self.origin[agent][skill] = self._new(skill, agent, "added")

    def left(self, agent: int, skill: str) -> None:
        self.origin[agent].pop(skill, None)

    def inherit(self, children, parents) -> None:
        """Children take their parents' origins (shared) or copies of their tallies."""
        got = [dict(self.origin[p]) for p in np.asarray(parents, int).tolist()]
        if self.clock is not None:
            t = float(self.clock())
            for c in np.asarray(children, int).tolist():
                self.born[c] = t
        for c, o in zip(np.asarray(children, int).tolist(), got):
            self.origin[c] = o if self.shared else {s: self._new(s, c, "inherited", self.tally[k]) for s, k in o.items()}

    def received(self, agent: int, skill: str, sender: int, message: dict | None = None) -> None:
        """A skill accepted from a neighbor: the receiver's copy takes the origin of the sender's copy."""
        o = (message or {}).get("value", {}).get("origin")
        if o is None or o not in self.tally:
            o = self.origin[sender].get(skill)
        if o is None or o not in self.tally or self.tally[o]["skill"] != skill:
            return
        self.origin[agent][skill] = o if self.shared else self._new(skill, agent, "received", self.tally[o])

    # ---- counting -------------------------------------------------------------------------------------
    def update(self, rows, outcome: Callable[[dict], bool | None]) -> int:
        """Take new decision rows (DecisionLog rows) and count the ones whose outcome is known: `outcome(row)` is True
        (a hit), False, or None (not known yet: asked again at the next update). Tallies decay first. Returns the
        number of decisions counted. An outcome with `observe(rows)` (murmind.dataset.Later) sees the rows first."""
        rows = list(rows)
        if hasattr(outcome, "observe"):
            outcome.observe(rows)
        for r in rows:
            if r.get("born") is not None and r.get("agent") is not None:
                a = int(r["agent"])
                self.born[a] = max(self.born.get(a, -np.inf), float(r["born"]))
        live = None  # origins some library holds (against "others" / "all")
        for r in rows:
            if r.get("type") is None and r.get("agent") is not None and r.get("t") is not None:
                self._span(int(r["agent"]), float(r["t"]), r, outcome)
            names = _calls(r)
            if not names:
                continue
            a = int(r["agent"])
            if a in self.born and (r.get("born") if r.get("born") is not None else -np.inf) < self.born[a] - 0.01:
                continue  # an earlier occupant of the slot
            org = self.origin[a]
            hits = [[org[s], "own"] for s in names if s in org]
            if self.against == "holders":
                hits += [[o, "ref"] for s in names for o in org.values() if self.tally[o]["ref"] == s]
            else:
                if live is None:
                    live = {o for og in self.origin for o in og.values()}
                mine = set(self.libs.libs[a])
                hits += [[o, "ref"] for s in names for o in live if self.tally[o]["ref"] == s
                         and (self.against == "all" or self.tally[o]["skill"] not in mine)]
            if hits:
                self.pending.append([r, hits])
                if r.get("t") is not None:
                    self.last[a] = [float(r["t"]), r.get("born"), hits] + ([r] if self.measure == "per_second" else [])
        if self.decay != 1.0:
            for t in self.tally.values():
                for k in ("calls", "hits", "ref_calls", "ref_hits", "time", "spans", "ref_time", "ref_spans", "succ",
                          "ref_succ", "succ_time", "ref_succ_time"):
                    if k in t:
                        t[k] *= self.decay
        if self.spans:
            self._count_spans(outcome)
        keep, n = [], 0
        for r, hits in self.pending:
            y = outcome(r)
            if y is None:
                keep.append([r, hits])
                continue
            n += 1
            for o, how in hits:
                t = self.tally.get(o)
                if t is None:
                    continue
                k = "calls" if how == "own" else "ref_calls"
                t[k] += 1.0
                t["hits" if how == "own" else "ref_hits"] += float(bool(y))
        self.pending = keep
        self._collect()
        return n

    def _span(self, a: int, t: float, row: dict, outcome=None) -> None:
        """A decision of agent a at time t ends the span of its previous decision's skills."""
        prev = self.last.pop(a, None)
        if prev is None or prev[1] != row.get("born") or t < prev[0]:
            return
        for o, how in prev[2]:
            tl = self.tally.get(o)
            if tl is not None:
                k = "" if how == "own" else "ref_"
                tl[k + "time"] = tl.get(k + "time", 0.0) + (t - prev[0])
                tl[k + "spans"] = tl.get(k + "spans", 0.0) + 1.0
        if self.measure == "per_second" and len(prev) > 3:
            self.spans.append([prev[3], t, [list(h) for h in prev[2]]])

    def _count_spans(self, outcome) -> None:
        """per_second: the successes of every span whose events are known (outcome.count), into its origins' tallies."""
        count = getattr(outcome, "count", None)
        if count is None:
            raise ValueError("SkillValue(measure='per_second') needs an outcome with count(row, until), e.g. "
                             "murmind.dataset.Later")
        keep = []
        for r, t1, hits in self.spans:
            n = count(r, t1)
            if n is None:
                keep.append([r, t1, hits])
                continue
            for o, how in hits:
                tl = self.tally.get(o)
                if tl is not None:
                    k = "" if how == "own" else "ref_"
                    tl[k + "succ"] = tl.get(k + "succ", 0.0) + float(n)
                    tl[k + "succ_time"] = tl.get(k + "succ_time", 0.0) + (t1 - float(r["t"]))
        self.spans = keep

    def _collect(self) -> None:
        """Drop the tallies of origins no library holds and no pending decision counts for."""
        live = {o for org in self.origin for o in org.values()} | {o for _, h in self.pending for o, _ in h} \
            | {o for _, _, h in self.spans for o, _ in h}
        for o in [o for o in self.tally if o not in live]:
            del self.tally[o]

    # ---- judging --------------------------------------------------------------------------------------
    def of(self, agent: int, skill: str) -> dict | None:
        """The tally of an agent's copy of a skill: calls, hits, rate, reference (its rate or the fixed rate) and
        origin; rate and reference are None while they have fewer than min_calls calls."""
        o = self.origin[agent].get(skill)
        t = self.tally.get(o) if o is not None else None
        if t is None:
            return None
        spc = t["time"] / t["spans"] if t.get("spans") else None
        ref_spc = t["ref_time"] / t["ref_spans"] if t.get("ref_spans") else None
        if self.measure == "per_second":
            rate = self._per_second(t, "")
            ref = float(t["ref"]) if isinstance(t["ref"], (int, float)) else self._per_second(t, "ref_")
        else:
            rate = self._score(t["hits"], t["calls"], spc)
            if isinstance(t["ref"], (int, float)):
                ref = float(t["ref"])
            else:
                ref = self._score(t["ref_hits"], t["ref_calls"], ref_spc)
        out = {"calls": round(t["calls"], 4), "hits": round(t["hits"], 4), "rate": rate, "reference": ref, "origin": o,
               "seconds_per_call": None if spc is None else round(spc, 4)}
        if self.measure == "per_second":
            out["successes"] = round(t.get("succ", 0.0), 4)
        return out

    def _per_second(self, t: dict, k: str):
        """per_second: successes per simulated second of the counted spans (minus call_cost per call per second)."""
        n, s = t.get(k + "spans", 0.0), t.get(k + "succ_time", 0.0)
        if not (n >= self.min_calls and n > 0) or s <= 0:
            return None
        v = t.get(k + "succ", 0.0) / s
        return v - self.call_cost * n / s if self.call_cost else v

    def _score(self, hits: float, calls: float, spc: float | None):
        """The value of a tally: hits per call (minus call_cost), or per simulated second (measure per_time)."""
        if not (calls >= self.min_calls and calls > 0):
            return None
        v = hits / calls - self.call_cost if self.call_cost else hits / calls
        if self.measure == "per_time":
            return None if not spc else v / spc
        return v

    def worse(self, agent: int, skill: str) -> bool:
        v = self.of(agent, skill)
        return v is not None and v["rate"] is not None and v["reference"] is not None \
            and v["rate"] < v["reference"] - self.margin

    def forget(self, agents=None, alive=None) -> list[dict]:
        """Remove the learned skills judged worse from these agents' libraries (default: all, the living ones with
        `alive`); the events also go into the libraries' record (operator "value_forget")."""
        out = self._forget(agents, alive)
        self.libs.events += out
        return out

    def _forget(self, agents=None, alive=None) -> list[dict]:
        ids = range(self.libs.n) if agents is None else np.asarray(agents, int).tolist()
        out = []
        for a in ids:
            if alive is not None and not alive[a]:
                continue
            for s in [s for s in self.libs.libs[a] if self.worse(a, s) and not self.libs.protected(s)]:
                v = self.of(a, s)
                self.libs.remove(a, s)
                out.append({"op": "value_forget", "agent": int(a), "removed": s, "rate": round(v["rate"], 4),
                            "reference": round(v["reference"], 4)})
        self.forgotten += len(out)
        if out:
            self._collect()
        return out

    def table(self) -> list[dict]:
        """One row per origin: skill, reference, calls, hits, holders."""
        holders: dict[int, int] = {}
        for org in self.origin:
            for o in org.values():
                holders[o] = holders.get(o, 0) + 1
        return [{**t, "holders": holders.get(o, 0)} for o, t in self.tally.items()]

    # ---- carried across runs -------------------------------------------------------------------------
    COUNTS = ("calls", "hits", "ref_calls", "ref_hits", "time", "spans", "ref_time", "ref_spans", "succ", "ref_succ",
              "succ_time", "ref_succ_time")

    def carried(self) -> dict:
        """The tallies of the skills the libraries hold, per skill name (the counts of its origins summed), for a
        later run to start from (seed)."""
        out: dict[str, dict] = {}
        for o in sorted({o for org in self.origin for o in org.values()}):
            t = self.tally.get(o)
            if t is None:
                continue
            d = out.setdefault(t["skill"], {})
            for k in self.COUNTS:
                if k in t:
                    d[k] = d.get(k, 0.0) + float(t[k])
        return out

    def seed(self, values: dict) -> None:
        """Start the tallies of the skills held now from carried counts ({skill: {calls, hits, ...}}, e.g. an
        earlier run's carried(), decayed); each origin of a skill gets them once."""
        for t in self.tally.values():
            for k, v in (values.get(t["skill"]) or {}).items():
                if k in self.COUNTS:
                    t[k] = t.get(k, 0.0) + float(v)

    # ---- checkpoints ----------------------------------------------------------------------------------
    def state_dict(self) -> dict:
        return {"tally": {str(o): dict(t) for o, t in self.tally.items()}, "origin": [dict(o) for o in self.origin],
                "pending": [[r, [list(h) for h in hs]] for r, hs in self.pending], "next_id": self.next_id,
                "forgotten": self.forgotten, "born": {str(a): t for a, t in self.born.items()},
                "last": {str(a): v for a, v in self.last.items()}, **({"spans": self.spans} if self.spans else {})}

    def load_state_dict(self, d: dict) -> None:
        self.tally = {int(o): dict(t) for o, t in d["tally"].items()}
        self.origin = [{s: int(o) for s, o in org.items()} for org in d["origin"]]
        self.pending = [[r, [[int(o), h] for o, h in hs]] for r, hs in d["pending"]]
        self.next_id, self.forgotten = int(d["next_id"]), int(d["forgotten"])
        self.born = {int(a): float(t) for a, t in d.get("born", {}).items()}
        self.last = {int(a): [v[0], v[1], [[int(o), h] for o, h in v[2]]] + list(v[3:]) for a, v in d.get("last", {}).items()}
        self.spans = [[r, float(t1), [[int(o), h] for o, h in hs]] for r, t1, hs in d.get("spans", [])]


class ValueForget:
    """Drop the learned skills of an agent's library that the libraries' SkillValue judges worse than their reference."""

    name = "value_forget"

    def __call__(self, libs, agent: int, rng: np.random.Generator) -> list[dict]:
        v = getattr(libs, "value", None)
        if v is None:
            return []
        return v._forget([agent])


class ValueAtLeast:
    """Accept a skill whose message carries a hit rate (SkillValue) that reaches `min_rate`, or by default its
    reference; `unproven`: also accept skills with too few calls to have a rate."""

    name = "value"

    def __init__(self, min_rate: float | None = None, unproven: bool = False):
        self.min_rate = None if min_rate is None else float(min_rate)
        self.unproven = unproven

    def __call__(self, tr, agent: int, message: dict, rng: np.random.Generator) -> bool:
        v = message.get("value")
        if not v or v.get("rate") is None:
            return self.unproven
        bar = self.min_rate if self.min_rate is not None else v.get("reference")
        return bar is not None and v["rate"] >= bar

    def describe(self) -> dict:
        return {"accept": "value", "min_rate": self.min_rate, "unproven": self.unproven}


registry.register("operator", "value_forget", ValueForget, description=ValueForget.__doc__.strip().split("\n")[0])
registry.register("transfer_accept", "value", ValueAtLeast, description=ValueAtLeast.__doc__.strip().split("\n")[0])
