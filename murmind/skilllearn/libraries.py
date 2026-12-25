"""Skill libraries that evolve inside a run: every agent carries its own library, and its offspring inherit it.

An agent's library is the list of learned skills (presets, composites, nested composites, playbooks)
it is offered besides the base skills; it is a heritable per-agent property, like the traits of
murmind.evolution. Selection acts on the libraries through the agents that carry them: an agent
that does well has more offspring, and they start with its library. Nothing is evaluated apart
from the run itself.

    libs = SkillLibraries(n, base=["explore", "search", "pick_up", "bring_home", "go_to_site"])
    cog = Cognition(world, controllers, offer=libs.offer)     # base skills, then the agent's own
    ... run a generation (an episode, or a window of a longer run) with a DecisionLog ...
    libs.observe(log.rows)                                    # each lineage's own decisions and outcomes
    libs.record(metric={...})                                 # frequencies, spread, extinction, the task metric
    libs.next_generation(scores)                              # select parents, inherit, vary

Two ways to select, both in murmind.evolution's terms:

- local, inside one continuing world: `libs.attach(lifecycle)` makes every birth of a Lifecycle
  (energy-based local reproduction) copy the parent's library to the child and apply the variation
  operators to the child's copy;
- generation by generation (the alternative murmind.evolution describes): `next_generation(scores)`
  picks a parent for every slot with a selection rule (default `Tournament`) from the agents' own
  scores, e.g. their own deliveries, and the next episode starts with the inherited libraries.

Variation operators run on a child's library, each with its own probability; each is replaceable
and any callable `op(libs, agent, rng) -> [event dicts]` can be added:

    Summarize  a summarizer (SequenceMiner, PresetMiner, LLMSummarizer, chain(...)) on the lineage's
               own recent evidence; the proposals are validated (validate) and the first new one joins
    Chain      a composite of two skills the lineage already has, in an order it used them (nested
               composites: SequenceMiner treats a composite call as one unit)
    Forget     drops learned skills the lineage has not called for `after` generations
    ValueForget  drops learned skills whose observed hit rate is below that of their reference
               (murmind.skilllearn.value.SkillValue)
    Edit, Mutate, Crossover, Extract, Revise  edit the blocks of genes, their alleles, recombine them with a mate's,
               share common parts, or let a model revise a gene that does worse than its reference
               (murmind.skilllearn.edits)

Proposals are registered once, globally (skillkit's registry is global), and are offered only to
the agents whose library holds them. A proposal with the same definition as a registered skill
joins the library under the existing name. Libraries hold at most `max_skills` learned skills (the
one unused longest goes first). Skills no library holds any more, and that no held composite runs,
are unregistered (`prune`).

Records: `record()` writes one JSON line per generation (library frequencies across the population,
skills that spread, shrank, appeared or died out, operator counts, the parents of every slot, the task
metric and the libraries' diversity, murmind.skilllearn.diversity); every skill that enters the pool (again, after it died out) is written to `tree_path`
with what it was built from (steps or base skill), the generation, the operator and the agent: the skill tree.

Skills also pass between living agents through local messages (murmind.skilllearn.transfer.SkillTransfer):
an accepted skill joins the receiver's library, and the transfer is recorded (`transferred`): a
`transfers` entry in each record() line and an "event": "transfer" line in the skill tree, with
time, sender, receiver and skill. Spread by communication and by inheritance can then be told apart.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Callable

import numpy as np

from murmind import registry, skillkit
from murmind.skilllearn.evidence import Evidence, default_success, from_rows
from murmind.skilllearn.proposals import SkillProposal, validate
from murmind.skilllearn.summarizers import PresetMiner, SequenceMiner, _units, chain


# ---- selection --------------------------------------------------------------------------------------
class Tournament:
    """Each slot's parent is the best of `k` agents drawn at random (scores tied: the first drawn). call_cost: a
    deliberation cost per model call subtracted from the scores; lexicographic: among the drawn agents within this
    share of the best score, the one with the fewest model calls wins (both need `calls`, per agent)."""

    def __init__(self, k: int = 3, call_cost: float = 0.0, lexicographic: float | None = None):
        self.k, self.call_cost, self.lexicographic = k, float(call_cost), lexicographic

    def __call__(self, scores: np.ndarray, rng: np.random.Generator, alive: np.ndarray | None = None,
                 calls=None) -> np.ndarray:
        from murmind.evolution import best_of, deliberation

        pool = np.flatnonzero(alive) if alive is not None else np.arange(len(scores))
        draw = pool[rng.integers(len(pool), size=(len(scores), self.k))]
        if calls is None or (not self.call_cost and self.lexicographic is None):
            return draw[np.arange(len(scores)), np.argmax(scores[draw], 1)]
        return best_of(draw, deliberation(scores, calls, self.call_cost), calls, self.lexicographic)

    def describe(self) -> dict:
        return {"rule": "tournament", "k": self.k, **({"call_cost": self.call_cost} if self.call_cost else {}),
                **({"lexicographic": self.lexicographic} if self.lexicographic is not None else {})}


class Truncation:
    """Parents drawn uniformly from the best `share` of the agents."""

    def __init__(self, share: float = 0.5):
        self.share = share

    def __call__(self, scores: np.ndarray, rng: np.random.Generator, alive: np.ndarray | None = None) -> np.ndarray:
        pool = np.flatnonzero(alive) if alive is not None else np.arange(len(scores))
        best = pool[np.argsort(-scores[pool], kind="stable")][: max(1, int(round(self.share * len(pool))))]
        return best[rng.integers(len(best), size=len(scores))]

    def describe(self) -> dict:
        return {"rule": "truncation", "share": self.share}


# ---- variation operators ----------------------------------------------------------------------------
def leaf_skills(name: str, depth: int = 0) -> list[str]:
    """The skills (not composites) a tool runs, in order, through every level of composites."""
    sk = skillkit.REGISTRY.get(name) or next((x for x in skillkit.REGISTRY.values() if x.tool == name), None)
    if not isinstance(sk, skillkit.Composite):
        return [name]
    if depth >= skillkit.MAX_DEPTH:
        return []
    return [x for st in sk.steps for k in st.skills() for x in leaf_skills(k, depth + 1)]


def short_namer(max_len: int = 48):
    """SequenceMiner namer: "a_then_b" while it fits in max_len characters, else the skills it runs at the bottom
    level ("go_to_site_search_pick_up_bring_home"), else the first of them and the number of steps. The description
    names the steps and, for nested composites, the skills they run."""

    def namer(seq, steps, params, info):
        flat = [x for s in seq for x in leaf_skills(s)]
        flat = [x for k, x in enumerate(flat) if k == 0 or x != flat[k - 1]]
        name = "_then_".join(seq)
        if len(name) > max_len:
            name = "_".join(flat)
        if len(name) > max_len:
            name = f"{flat[0]}_{len(flat)}_steps"
        desc = "Run " + ", then ".join(seq) + "."
        if len(flat) > len(seq):
            desc += " Runs " + ", ".join(flat) + "."
        return name, desc

    return namer


def preset_namer(max_len: int = 48):
    """PresetMiner namer: the base skill and the values that differ from its defaults ("search_mu3_step0p3")."""
    from murmind.skilllearn.summarizers import describe_values

    def namer(spec, values, scene, info):
        diff = [(k, v) for k, v in values.items() if spec.params[k].model and spec.params[k].kind != "speed"
                and not (isinstance(spec.params[k].default, (int, float)) and abs(v - spec.params[k].default) < 1e-6)]
        tag = "_".join(f"{k}{v:g}".replace(".", "p").replace("-", "m") for k, v in diff)
        name = f"{spec.name}_{tag}" if tag else f"{spec.name}_preset"
        if len(name) > max_len:
            name = name[:max_len].rstrip("_")
        shown = {k: v for k, v in values.items() if spec.params[k].model and spec.params[k].kind != "speed"}
        return name, f"{spec.description} Preset: {describe_values(spec, shown)}."

    return namer


class Summarize:
    """With probability `p`, summarize the lineage's own recent evidence and add the first new proposal(s).
    min_steps / max_steps: lengths of the call sequences the default summarizer mines (2 and 3).
    needs: categories (murmind.skilllearn.phases) of which a new skill must use at least one (None: any), e.g.
    ["environment", "social"] in a group phase, where new skills of core content alone are left to the individuals.
    p_loop: with this probability a call first looks for a segment of calls the lineage ran at least `loop_repeats`
    times back to back (LoopMiner, segments of 1 to max_steps units) and makes it a looped skill: the segment as one
    cycle, repeated until one of `loop_until` holds (conditions of categories the phase does not allow are left out)
    or `loop_time` simulated seconds are up (default skillkit.MAX_LOOP_TIME); without such a segment it summarizes as
    usual. 0, the default, never (no random draw)."""

    name = "summarize"

    def __init__(self, summarizer: Callable[[Evidence], list] | None = None, p: float = 0.1, per_call: int = 1,
                 name: str | None = None, min_steps: int = 2, max_steps: int = 3, needs: list | None = None,
                 p_loop: float = 0.0, loop_repeats: int = 2, loop_until: list | None = None,
                 loop_time: float | None = None):
        if not 2 <= min_steps <= max_steps:
            raise ValueError("Summarize: 2 <= min_steps <= max_steps")
        if loop_repeats < 2:
            raise ValueError("Summarize: loop_repeats >= 2")
        self.p_loop, self.loop_repeats, self.loop_until, self.loop_time = float(p_loop), int(loop_repeats), \
            list(loop_until or []), loop_time
        self.loop_lengths = tuple(range(1, max_steps + 1))
        self.summarizer = summarizer or chain(
            SequenceMiner(lengths=tuple(range(min_steps, max_steps + 1)), min_support=3, min_success=0.5, top=3, namer=short_namer()),
            PresetMiner(min_calls=3, namer=preset_namer()))
        self.p, self.per_call = p, per_call
        self.needs = None if needs is None else set(needs)
        self.name = name or self.name
        self.calls = 0

    def state_dict(self) -> dict:
        return {"calls": self.calls}

    def load_state_dict(self, d: dict) -> None:
        self.calls = int(d["calls"])

    def __call__(self, libs: "SkillLibraries", agent: int, rng: np.random.Generator) -> list[dict]:
        if rng.random() >= self.p:
            return []
        ev = libs.evidence(agent)
        if ev is None or not ev.traces:
            return []
        self.calls += 1
        if self.p_loop > 0 and rng.random() < self.p_loop:
            out = self._loop(libs, agent, ev)
            if out:
                return out
        try:
            props = self.summarizer(ev)
        except ValueError:  # e.g. a model answer without proposals
            return [{"op": self.name, "agent": agent, "error": "no proposals"}]
        out = []
        for p in props:
            if self.needs is not None and not _uses(p.kind, p.definition, self.needs):
                continue
            name = libs.adopt(p, agent, self.name)
            if name is not None and libs.add(agent, name):
                out.append({"op": self.name, "agent": agent, "added": name})
                if len(out) >= self.per_call:
                    break
        return out


    def _loop(self, libs: "SkillLibraries", agent: int, ev) -> list[dict]:
        """A looped skill from a segment the lineage repeated back to back (see p_loop), added to the library."""
        from murmind.skilllearn.summarizers import LoopMiner

        until = list(self.loop_until)
        rules = getattr(libs, "rules", None)
        cap = skillkit.MAX_LOOP_TIME
        if rules is not None:
            from murmind.skilllearn.phases import condition_category

            until = [c for c in until if rules.may(condition_category(c))]
            if rules.max_loop_time is not None:
                cap = min(cap, rules.max_loop_time)
        t = min(self.loop_time, cap) if self.loop_time is not None else cap
        miner = LoopMiner(lengths=self.loop_lengths, min_repeats=self.loop_repeats, until=tuple(until[: skillkit.MAX_CONDS]),
                          max_time=t, top=3, namer=short_namer())
        for p in miner(ev):
            if self.needs is not None and not _uses(p.kind, p.definition, self.needs):
                continue
            name = libs.adopt(p, agent, self.name)
            if name is not None and libs.add(agent, name):
                return [{"op": self.name, "agent": agent, "added": name, "loop": True}]
        return []


class Chain:
    """With probability `p`, a composite of two skills the lineage has, in an order it used them: a transition
    A -> B drawn from its recent traces in proportion to how often it occurred (a composite call is one unit),
    built like SequenceMiner builds composites. `learned_only`: one of A, B must be a learned skill. needs: as for
    Summarize, categories of which A or B must use at least one (None: any)."""

    name = "chain"

    def __init__(self, p: float = 0.1, learned_only: bool = False, max_len: int = 48, max_length: int | None = None,
                 length: str = "primitives", needs: list | None = None):
        """max_length: the most the two chained skills may add up to, counted as `length` (blocks: one per skill;
        primitives: every level expanded, repeats included); max_len: of the new name."""
        self.p, self.learned_only = p, learned_only
        self.max_length, self.length = max_length, length
        self.needs = None if needs is None else set(needs)
        # arguments stay parameters of the composite (rtol < 0): the chain fixes the order, the caller the values
        self.miner = SequenceMiner(lengths=(2,), min_support=1, min_success=0.0, rtol=-1.0, namer=short_namer(max_len))

    def __call__(self, libs: "SkillLibraries", agent: int, rng: np.random.Generator) -> list[dict]:
        if rng.random() >= self.p:
            return []
        ev = libs.evidence(agent)
        if ev is None:
            return []
        have = set(libs.offer(agent))
        own = set(libs.libs[agent])
        occ: dict[tuple, list] = {}
        for tr in ev.traces:
            runs = []
            for s in _units(tr.steps):
                if runs and runs[-1][-1].skill == s.skill:
                    runs[-1].append(s)
                else:
                    runs.append([s])
            for i in range(len(runs) - 1):
                pair = (runs[i][0].skill, runs[i + 1][0].skill)
                if pair[0] in have and pair[1] in have and (not self.learned_only or own & set(pair)):
                    occ.setdefault(pair, []).append(runs[i: i + 2])
        pairs = [k for k in occ if _depth(k) < skillkit.MAX_DEPTH]
        if self.needs is not None:
            pairs = [k for k in pairs if _uses("composite", {"steps": [{"skill": s} for s in k]}, self.needs)]
        if self.max_length is not None:
            from murmind.skilllearn.phases import length_of

            pairs = [k for k in pairs if length_of({"steps": [{"skill": s} for s in k]}, self.length) <= self.max_length]
        if not pairs:
            return []
        w = np.array([len(occ[k]) for k in pairs], float)
        pick = pairs[int(rng.choice(len(pairs), p=w / w.sum()))]
        good = occ[pick]
        ok = sum(1 for o in good if not any(s.success is False for r in o for s in r))
        p = self.miner._composite(pick, good, ok / len(good), len(good), ev)
        name = libs.adopt(p, agent, self.name)
        if name is not None and libs.add(agent, name):
            return [{"op": self.name, "agent": agent, "added": name}]
        return []


def _uses(kind: str, d: dict, needs: set) -> bool:
    """Whether a proposal's definition uses content of one of these categories."""
    from murmind.skilllearn.phases import categories_of, definition_of

    return bool(categories_of(definition_of(kind, d)) & needs)


def _depth(names) -> int:
    """Nesting depth of a composite made of these skills."""
    def d(n, seen=()):
        s = skillkit.REGISTRY.get(n) or next((x for x in skillkit.REGISTRY.values() if x.tool == n), None)
        if not isinstance(s, skillkit.Composite) or n in seen:
            return 0
        return 1 + max((d(k, seen + (n,)) for st in s.steps for k in st.skills()), default=0)

    return 1 + max(d(n) for n in names)


class Forget:
    """Drop the learned skills the lineage has not called for `after` generations."""

    name = "forget"

    def __init__(self, after: int = 3):
        self.after = after

    def __call__(self, libs: "SkillLibraries", agent: int, rng: np.random.Generator) -> list[dict]:
        out = []
        for s in [s for s in libs.libs[agent] if libs.idle[agent].get(s, 0) >= self.after and not libs.protected(s)]:
            libs.remove(agent, s)
            out.append({"op": self.name, "agent": agent, "removed": s})
        return out


def default_operators() -> list:
    return [Forget(after=3), Summarize(p=0.1), Chain(p=0.1)]


# ---- the libraries ----------------------------------------------------------------------------------
_DUP = re.compile(r"duplicate of (?:composite )?'([A-Za-z_][A-Za-z0-9_]*)'")


def _key(p: SkillProposal) -> str:
    d = dict(p.definition)
    if p.kind == "playbook":
        d = {"instructions": d.get("instructions", "")}
    elif p.kind == "composite" and any(isinstance(s, dict) and "inno" in s for s in d.get("steps") or []):
        d["steps"] = [{k: v for k, v in s.items() if k != "inno"} for s in d["steps"]]  # lineage is not content
    return json.dumps([p.kind, d], sort_keys=True, default=str)


class SkillLibraries:
    """One skill library per agent slot (n slots), inherited at births and varied by operators.

    base: tool (and playbook) names every agent is offered; initial: learned skills every library starts with.
    max_skills: most learned skills per library. memory: generations of a lineage's own evidence kept for the
    operators. near / bounds: passed to validate. log_path / tree_path: JSON lines of record() and of the pool.
    diversity: record() adds "diversity" (murmind.skilllearn.diversity.diversity: genotypes, block distance, use
    entropy, division of labour). limits: bounds of new composites, {max_blocks, max_alts, max_conds, max_repeat,
    max_depth, min_length, max_length, length: blocks | primitives} (murmind.skilllearn.phases.limits).
    """

    def __init__(self, n: int, base: list[str], operators: list | None = None, max_skills: int = 8, memory: int = 2,
                 seed: int = 0, initial: list[str] | None = None, near: float = 0.05, bounds: dict | None = None,
                 log_path: str | None = None, tree_path: str | None = None, max_name: int = 64,
                 success: Callable[[dict], bool | None] = default_success, prune: bool = True,
                 diversity: bool = True, limits: dict | None = None):
        self.n, self.base = n, list(base)
        self.diversity = diversity  # record() measures the libraries' diversity (murmind.skilllearn.diversity)
        self.operators = default_operators() if operators is None else list(operators)
        self.max_skills, self.memory, self.near, self.bounds = max_skills, memory, near, bounds
        self.max_name, self.success, self.auto_prune = max_name, success, prune
        self.rng = np.random.default_rng(seed)
        self.libs: list[list[str]] = [list(initial or []) for _ in range(n)]
        # alleles: per agent, the values of a held gene's parameters that differ from the gene's defaults
        self.alleles: list[dict[str, dict]] = [{} for _ in range(n)]
        self.inno = 0  # next innovation number of an edited gene's new block (murmind.skilllearn.edits)
        self.edits = 0  # edited genes named so far
        self.idle: list[dict] = [dict.fromkeys(lib, 0) for lib in self.libs]
        self.lineage: list[list[Evidence]] = [[] for _ in range(n)]  # recent generations of the lineage's own evidence
        self.pool: dict[str, dict] = {}  # learned skills registered by these libraries: name -> record
        self._keys: dict[str, str] = {}  # definition -> name
        self.generation = 0
        self.events: list[dict] = []  # operator events since the last record()
        self.parents: np.ndarray | None = None
        self._freq_before: Counter = Counter()
        self._born: list[str] = []
        self._pruned: list[str] = []
        self.transfers: list | None = None  # transfer events since the last record() (a SkillTransfer sets it to [])
        self.value = None  # a murmind.skilllearn.value.SkillValue sets itself here
        self.loop_ends = None  # a murmind.skilllearn.handlers.LoopEnds sets itself here
        # diversity maintenance (murmind.skilllearn.maintain), all off by default
        self.mutation_scale: np.ndarray | None = None  # per-agent factor of mutation rates (SelfAdapt)
        self.protect = 0  # records (generations or windows) a new skill is kept from forgetting and eviction
        self.windows = 0  # record() calls so far
        self._born_at: dict[str, int] = {}  # skill -> windows at its birth (while protect > 0)
        self.species: np.ndarray | None = None  # species per agent at the last SharedFitness selection
        self.archive = None  # a maintain.Archive keeps its elites' skills registered
        self.rules = None  # a phase's rules (murmind.skilllearn.phases.PhaseRules): forbidden and allowed categories
        if limits:  # bounds of new composites (max_blocks, max_alts, max_conds, max_repeat, max_depth, min_length,
            from murmind.skilllearn.phases import limits as _limits  # max_length, length)

            self.rules = _limits(**limits)
        self._log = open(log_path, "w") if log_path else None
        self._tree = open(tree_path, "w") if tree_path else None
        for name in initial or []:
            self.pool.setdefault(name, {"name": name, "generation": 0, "operator": "initial"})

    # ---- offered skills -------------------------------------------------------------------------------
    def offer(self, agent: int, obs=None, event=None) -> list[str]:
        """For Cognition(offer=...): the base skills, then the agent's own, in registration order (stable prefixes)."""
        own = self.libs[agent]
        if not own:
            return list(self.base)
        order = {k: i for i, k in enumerate(skillkit.REGISTRY)}
        nb = len(order)
        pb = {k: nb + i for i, k in enumerate(skillkit.PLAYBOOKS)}
        return self.base + sorted((s for s in own if s not in self.base), key=lambda s: order.get(s, pb.get(s, 1 << 30)))

    def own(self, agent: int) -> list[str]:
        return list(self.libs[agent])

    def add(self, agent: int, name: str) -> bool:
        """Put a registered learned skill into an agent's library (False if it is there or a base skill)."""
        lib = self.libs[agent]
        if name in lib or name in self.base:
            return False
        if self.rules is not None and self.rules.forbidden:
            from murmind.skilllearn.phases import skill_categories

            if skill_categories(name) & self.rules.forbidden:
                return False
        if len(lib) >= self.max_skills:  # the one unused longest goes (the oldest among ties), protected ones last
            idle = self.idle[agent]
            worst = lib[max(range(len(lib)), key=lambda k: (not self.protected(lib[k]), idle.get(lib[k], 0), -k))]
            self.remove(agent, worst)
            self.events.append({"op": "evict", "agent": agent, "removed": worst})
        lib.append(name)
        self.idle[agent][name] = 0
        if self.value is not None:
            self.value.entered(agent, name)
        return True

    def allele(self, agent: int, name: str) -> dict:
        """The agent's values of a gene's parameters (those it sets; the others are the gene's defaults)."""
        return dict(self.alleles[agent].get(name) or {})

    def set_allele(self, agent: int, name: str, values: dict) -> dict:
        """Set an agent's values of parameters of a gene it holds, clipped to their ranges (integers rounded); values
        equal to the defaults are dropped. Returns the allele."""
        c = skillkit.get(name)
        if not isinstance(c, skillkit.Composite):
            raise skillkit.SkillError(f"'{name}' is not a composite: only a gene's parameters have alleles")
        if name not in self.libs[agent]:
            raise skillkit.SkillError(f"agent {agent} does not hold '{name}'")
        out = dict(self.alleles[agent].get(name) or {})
        for k, v in values.items():
            p = c.params.get(k)
            if p is None or p.kind in ("neighbor", "object"):
                raise skillkit.SkillError(f"gene '{name}' has no numeric parameter '{k}'")
            lo = p.low if isinstance(p.low, (int, float)) else -np.inf
            hi = p.high if isinstance(p.high, (int, float)) else np.inf
            v = float(np.clip(float(v), lo, hi))
            if p.integer:
                v = int(round(v))
            if isinstance(p.default, (int, float)) and abs(v - p.default) < 1e-9:
                out.pop(k, None)
            else:
                out[k] = v
        if out:
            self.alleles[agent][name] = out
        else:
            self.alleles[agent].pop(name, None)
        return dict(out)

    def protected(self, name: str) -> bool:
        """A skill younger than `protect` records (a new structure gets time before it can be judged)."""
        return self.protect > 0 and self.windows - self._born_at.get(name, -self.protect) < self.protect

    def remove(self, agent: int, name: str) -> None:
        self.alleles[agent].pop(name, None)
        if name in self.libs[agent]:
            self.libs[agent].remove(name)
        self.idle[agent].pop(name, None)
        if self.value is not None:
            self.value.left(agent, name)

    # ---- evidence -------------------------------------------------------------------------------------
    def observe(self, rows, scene: dict | None = None, alive=None) -> None:
        """Take one generation's decision records (DecisionLog rows): each agent's own decisions and outcomes become
        part of its lineage's evidence, and the learned skills it called count as used."""
        rows = list(rows)
        meta = [r for r in rows if r.get("type") in ("meta", "model")]
        by: dict[int, list] = {}
        for r in rows:
            if r.get("type") in (None, "outcome") and "agent" in r:
                by.setdefault(int(r["agent"]), []).append(r)
        for a in range(self.n):
            if alive is not None and not alive[a]:
                continue
            ev = from_rows(meta + by.get(a, []), f"generation{self.generation}/agent{a}", scene, self.success)
            used = {k for k, u in ev.usage.items() if u.calls}
            for s in self.libs[a]:
                self.idle[a][s] = 0 if s in used else self.idle[a].get(s, 0) + 1
            self.lineage[a] = (self.lineage[a] + [ev])[-self.memory:] if self.memory > 0 else []

    def evidence(self, agent: int) -> Evidence | None:
        """The lineage's own recent evidence, merged."""
        ev = None
        for e in self.lineage[agent]:
            ev = e if ev is None else ev.merge(e)
        return ev

    # ---- the pool of learned skills -------------------------------------------------------------------
    def adopt(self, p: SkillProposal, agent: int = -1, operator: str = "") -> str | None:
        """Register a proposal once, globally, and return its name; a proposal whose definition is that of a skill
        in the pool returns that skill's name; an invalid one returns None."""
        if self.rules is not None:
            bad = self.rules.refuses(p.kind, p.definition) if self.rules.forbidden else []
            errs = ([f"this phase forbids {', '.join(bad)} content"] if bad else []) + \
                [f"over this phase's bounds: {e}" for e in self.rules.over_caps(p.kind, p.definition)]
            if errs:
                self.events.append({"op": operator, "agent": agent, "rejected": p.name, "errors": errs[:2]})
                return None
        k = _key(p)
        if k in self._keys and self._keys[k] in self.pool:
            return self._keys[k]
        base_name = p.name if skillkit._ident(p.name) and len(p.name) <= self.max_name else f"{p.kind}_{len(self.pool) + 1}"
        p.name = base_name
        for attempt in range(2, 50):
            chk = validate(p, self.near, self.bounds)
            if chk.ok:
                break
            if all("already registered" in e or "is the name of a skill" in e for e in chk.errors):
                p.name = f"{base_name}_{attempt}"
                continue
            hit = next((m for e in chk.errors if (m := _DUP.search(e))), None)
            dup = hit.group(1) if hit else None
            if dup in skillkit.REGISTRY and dup not in self.base \
                    and getattr(skillkit.REGISTRY[dup], "tool", None):
                if dup not in self.pool:  # registered before (e.g. by an earlier run in this process): joins the pool
                    r = skillkit.to_dict(dup)
                    d = {"steps": r["steps"], "params": r["params"]} if r["kind"] == "composite" else \
                        {"base": r["base"], "values": r["values"]}
                    if r.get("loop") is not None:
                        d["loop"] = r["loop"]
                    self._enter(dup, r["kind"], operator, agent, d, r["description"], False)
                self._keys[k] = dup
                return dup
            self.events.append({"op": operator, "agent": agent, "rejected": p.name, "errors": chk.errors[:2]})
            return None
        else:
            return None
        try:
            p.register(meta={"generation": self.generation, "operator": operator, "agent": agent})
        except skillkit.SkillError as e:
            self.events.append({"op": operator, "agent": agent, "rejected": p.name, "errors": [str(e)]})
            return None
        self._enter(p.name, p.kind, operator, agent, p.definition, p.description, True)
        self._keys[k] = p.name
        return p.name

    def _enter(self, name: str, kind: str, operator: str, agent: int, d: dict, description: str, registered: bool) -> None:
        built = [s["skill"] for s in d.get("steps", [])] if kind == "composite" else \
            [d["base"]] if kind == "preset" else list(d.get("uses", []))
        rec = {"name": name, "kind": kind, "generation": self.generation, "operator": operator, "agent": int(agent),
               "from": built, "description": description, "definition": d}
        if not registered:
            rec["registered_before"] = True
        self.pool[name] = rec
        self._born.append(name)
        if self.protect > 0:
            self._born_at[name] = self.windows
        if self._tree:
            self._tree.write(json.dumps(rec, default=str) + "\n")
            self._tree.flush()

    def held(self) -> set:
        """Learned skills some library holds, and every learned skill those run (through every level)."""
        out = set()
        stack = [s for lib in self.libs for s in lib] + (sorted(self.archive.held()) if self.archive is not None else [])
        while stack:
            s = stack.pop()
            if s in out:
                continue
            out.add(s)
            c = skillkit.REGISTRY.get(s)
            if isinstance(c, skillkit.Composite):
                stack += [k for st in c.steps for k in st.skills() if k in self.pool]
                stack += [k for k in skillkit.handler_skills(c.loop) if k in self.pool]
        return out

    def prune(self) -> list[str]:
        """Unregister pool skills that no library holds, directly or inside a held composite (newest first)."""
        keep = self.held()
        gone = []
        for name in reversed(list(self.pool)):
            if name in keep or self.pool[name].get("operator") == "initial":
                continue
            try:
                skillkit.unregister(name)
            except skillkit.SkillError:
                continue
            gone.append(name)
            del self.pool[name]
        self._keys = {k: v for k, v in self._keys.items() if v in self.pool}
        self._pruned += gone
        return gone

    # ---- generations ------------------------------------------------------------------------------------
    def inherit(self, children, parents) -> None:
        """Children start with copies of their parents' libraries, idle counts and lineage evidence."""
        children, parents = np.asarray(children, int), np.asarray(parents, int)
        libs = [list(self.libs[p]) for p in parents]
        idle = [dict(self.idle[p]) for p in parents]
        lin = [list(self.lineage[p]) for p in parents]
        al = [{g: dict(v) for g, v in self.alleles[p].items()} for p in parents]
        for c, lib, i, e, x in zip(children.tolist(), libs, idle, lin, al):
            self.libs[c], self.idle[c], self.lineage[c], self.alleles[c] = lib, i, e, x
        if self.mutation_scale is not None:
            self.mutation_scale[children] = self.mutation_scale[parents]
        if self.value is not None:
            self.value.inherit(children, parents)
        if self.loop_ends is not None:
            self.loop_ends.inherit(children, parents)

    def vary(self, agents) -> None:
        """Apply the operators, in order, to each agent's library."""
        for a in np.asarray(agents, int).tolist():
            for op in self.operators:
                self.events += op(self, a, self.rng)

    def next_generation(self, scores, select: Callable | None = None, alive=None, calls=None) -> np.ndarray:
        """Generation by generation: a parent for every slot by `select(scores, rng, alive)` (default Tournament(3);
        with `calls`, each agent's model calls, passed on as calls=), then inherit and vary. Returns the parents."""
        scores = np.asarray(scores, float)
        sel = select or Tournament()
        live = None if alive is None else np.asarray(alive, bool)
        import inspect

        try:
            takes = "calls" in inspect.signature(sel).parameters
        except (TypeError, ValueError):
            takes = False
        parents = sel(scores, self.rng, live, calls=np.asarray(calls)) if calls is not None and takes else \
            sel(scores, self.rng, live)
        self.generation += 1
        self.inherit(np.arange(self.n), parents)
        self.vary(np.arange(self.n))
        self.parents = parents
        if self.auto_prune:
            self.prune()
        return parents

    def attach(self, lifecycle, vary: bool = True) -> None:
        """Local selection inside one world: each birth of a murmind.evolution.Lifecycle copies the parent's library
        to the child (and varies the child's copy)."""
        def on_birth(children, parents):
            self.inherit(children, parents)
            if vary:
                self.vary(children)

        lifecycle.on_birth.append(on_birth)

    # ---- records ----------------------------------------------------------------------------------------
    def frequencies(self, alive=None) -> Counter:
        return Counter(s for a, lib in enumerate(self.libs) if alive is None or alive[a] for s in lib)

    def record(self, alive=None, **extra) -> dict:
        """One JSON line about the population's libraries (and whatever is passed, e.g. metric=..., decisions=...):
        frequencies, skills that spread or shrank since the last record, new ones, ones that died out, operator
        counts, and the parents chosen at the last next_generation. Call it once per generation, before breeding."""
        freq = self.frequencies(alive)
        before = self._freq_before
        sizes = [len(lib) for a, lib in enumerate(self.libs) if alive is None or alive[a]]
        ops: dict = {}
        for e in self.events:
            c = ops.setdefault(e.get("op") or "?", {})
            for k in ("added", "removed", "rejected", "error", "model_calls"):
                if k in e:
                    c[k] = c.get(k, 0) + 1
        row = {"generation": self.generation, **extra,
               "library": {"mean_size": round(float(np.mean(sizes)), 3) if sizes else 0.0,
                           "max_size": max(sizes, default=0), "distinct": len(freq),
                           "frequency": dict(sorted(freq.items(), key=lambda x: (-x[1], x[0])))},
               "spread": {k: v - before.get(k, 0) for k, v in freq.items() if v > before.get(k, 0)},
               "shrank": {k: v - before[k] for k, v in before.items() if freq.get(k, 0) < v and freq.get(k, 0) > 0},
               "extinct": sorted(k for k in before if k not in freq),
               "new": list(self._born), "unregistered": list(self._pruned), "operators": ops, "pool": len(self.pool)}
        if self.transfers is not None:
            row["transfers"] = self._transfer_summary()
        if self.parents is not None:
            row["parents"] = self.parents.tolist()
        if self.diversity:
            from murmind.skilllearn.diversity import diversity

            row["diversity"] = diversity(self, alive)
        if self.species is not None or self.mutation_scale is not None or self.archive is not None:
            from murmind.skilllearn.maintain import maintenance_record

            row["maintenance"] = maintenance_record(self, alive)
        self.windows += 1
        if self._log:
            self._log.write(json.dumps(row, default=float) + "\n")
            self._log.flush()
        self._freq_before = freq
        self._born, self._pruned, self.events = [], [], []
        if self.transfers is not None:
            self.transfers = []
        return row

    def transferred(self, rec: dict, tree: bool = False) -> None:
        """A transfer event (murmind.skilllearn.transfer): kept for the next record(); with tree, also a line of the
        skill tree ("event": "transfer")."""
        rec = {**rec, "generation": self.generation}
        if self.transfers is None:
            self.transfers = []
        self.transfers.append(rec)
        if tree and self._tree:
            self._tree.write(json.dumps({**rec, "event": "transfer", "name": rec.get("skill")}, default=str) + "\n")
            self._tree.flush()

    def _transfer_summary(self) -> dict:
        """Counts of transfer events since the last record(): sent (`by`: per trigger), not sent, and received skills by
        outcome (accepted, refused, had, invalid, dead); `skills`: accepted transfers per skill."""
        c = Counter(e["event"] for e in self.transfers)
        acc = Counter(e["skill"] for e in self.transfers if e["event"] == "accepted")
        via = Counter(e.get("via") for e in self.transfers if e["event"] == "sent")
        return {"sent": c.get("sent", 0), "by": dict(sorted(via.items())), "not_sent": c.get("not_sent", 0),
                **{k: c.get(k, 0) for k in ("accepted", "refused", "had", "invalid", "dead")},
                "skills": dict(sorted(acc.items(), key=lambda x: (-x[1], x[0])))}

    # ---- checkpoints (murmind.checkpoint) ------------------------------------------------------------
    def state_dict(self) -> dict:
        """The libraries, idle counts, lineage evidence (each Evidence once, however many lineages share it), the pool,
        the generation, the record bookkeeping, the random generator and the operators' own state. The learned skills
        themselves are in the skill registry, which a world checkpoint saves."""
        table, index = [], {}
        lineage = []
        for evs in self.lineage:
            row = []
            for e in evs:
                if id(e) not in index:
                    index[id(e)] = len(table)
                    table.append(e.to_dict())
                row.append(index[id(e)])
            lineage.append(row)
        return {"n": self.n, "libs": self.libs, "idle": self.idle, "evidence": table, "lineage": lineage,
                "pool": self.pool, "keys": self._keys, "generation": self.generation, "events": self.events,
                "parents": self.parents, "freq_before": dict(self._freq_before), "born": self._born,
                "pruned": self._pruned, "rng": self.rng.bit_generator.state,
                "operators": [op.state_dict() if hasattr(op, "state_dict") else None for op in self.operators],
                **({"transfers": self.transfers} if self.transfers is not None else {}),
                **({"alleles": self.alleles} if any(self.alleles) else {}),
                **({"genes": {"inno": self.inno, "edits": self.edits}} if self.inno or self.edits else {}),
                **({"value": self.value.state_dict()} if self.value is not None else {}),
                **({"loop_ends": self.loop_ends.state_dict()} if self.loop_ends is not None else {}),
                **({"maintain": self._maintain_state()} if self._maintained() else {}),
                **({"rules": {"allowed": None if self.rules.allowed is None else sorted(self.rules.allowed),
                              "forbidden": sorted(self.rules.forbidden), "keep": self.rules.keep,
                              "frozen": self.rules.frozen,
                              "length": self.rules.length,
                              **{k: getattr(self.rules, k) for k in self.rules.CAPS if getattr(self.rules, k) is not None}}}
                if self.rules is not None else {})}

    def _maintained(self) -> bool:
        return self.mutation_scale is not None or self.protect > 0 or self.species is not None or self.archive is not None

    def _maintain_state(self) -> dict:
        return {"mutation_scale": None if self.mutation_scale is None else self.mutation_scale.tolist(),
                "protect": self.protect, "windows": self.windows, "born_at": dict(self._born_at),
                "species": None if self.species is None else self.species.tolist(),
                "archive": None if self.archive is None else self.archive.state_dict()}

    def load_state_dict(self, d: dict) -> None:
        if int(d["n"]) != self.n:
            raise ValueError(f"the saved libraries have {d['n']} slots, these {self.n}")
        table = [Evidence.from_dict(e) for e in d["evidence"]]
        self.libs = [list(lib) for lib in d["libs"]]
        self.alleles = [{g: dict(v) for g, v in a.items()} for a in d["alleles"]] if "alleles" in d else \
            [{} for _ in range(self.n)]
        g = d.get("genes") or {}
        self.inno, self.edits = int(g.get("inno", 0)), int(g.get("edits", 0))
        self.idle = [dict(i) for i in d["idle"]]
        self.lineage = [[table[k] for k in row] for row in d["lineage"]]
        self.pool = {k: dict(v) for k, v in d["pool"].items()}
        self._keys = dict(d["keys"])
        self.generation = int(d["generation"])
        self.events = list(d["events"])
        self.parents = None if d["parents"] is None else np.asarray(d["parents"])
        self._freq_before = Counter(d["freq_before"])
        self._born, self._pruned = list(d["born"]), list(d["pruned"])
        self.rng.bit_generator.state = d["rng"]
        if "transfers" in d:
            self.transfers = list(d["transfers"])
        for op, s in zip(self.operators, d["operators"]):
            if s is not None and hasattr(op, "load_state_dict"):
                op.load_state_dict(s)
        if "value" in d and self.value is not None:
            self.value.load_state_dict(d["value"])
        if "loop_ends" in d and self.loop_ends is not None:
            self.loop_ends.load_state_dict(d["loop_ends"])
        if "rules" in d:
            from murmind.skilllearn.phases import PhaseRules

            self.rules = PhaseRules(**d["rules"])
        m = d.get("maintain")
        if m is not None:
            self.mutation_scale = None if m["mutation_scale"] is None else np.asarray(m["mutation_scale"], float)
            self.protect, self.windows, self._born_at = int(m["protect"]), int(m["windows"]), dict(m["born_at"])
            self.species = None if m["species"] is None else np.asarray(m["species"], int)
            if m["archive"] is not None and self.archive is not None:
                self.archive.load_state_dict(m["archive"])

    def close(self) -> None:
        for f in (self._log, self._tree):
            if f:
                f.close()
        self._log = self._tree = None


for _k, _o in (("operator", Summarize), ("operator", Chain), ("operator", Forget), ("selection", Tournament),
               ("selection", Truncation)):
    registry.register(_k, _o.__name__.lower(), _o, description=(_o.__doc__ or "").strip().split("\n")[0])
