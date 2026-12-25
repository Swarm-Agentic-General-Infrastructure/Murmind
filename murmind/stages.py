"""Staged training: individuals first, then groups that grow by newcomers joining one at a time.

A stage file names a scenario (with `libraries` and model-controlled agents) and a list of stages:

    scenario: foraging.yaml            # relative to the stage file
    set: {...}                         # overrides of the scenario for every stage
    group: robots                      # the agent group whose size the stages set (default the first)
    seed: 0
    stages:
      - name: individual
        agents: 20                     # the individual pool: trained side by side, isolated
        isolated: true                 # forbidden [social], allowed [core, environment] unless given
        set: {...}                     # this stage's overrides (e.g. no neighbors, no channel, no transfer)
        operators: [...]               # libraries.operators for this stage
        evolve: vary                   # between rounds: vary (each library by the operators) | select | none
        until: {plateau: {key: delivered, rounds: 3, tol: 0.02}, at_least: {call_interval_s: 10}}
        max_rounds: 20
        finetune: {call: "module:fn", ...}
      - name: group_5
        agents: 5
        allowed: [environment, social] # what edits may add or remove; core blocks stay
        join: {from: individual, sample: diverse, start: 2, every_s: 30, place: {shape: disc, radius: 2}, mutate: 0.0}
        until: [{plateau: {...}, at_least: {kept_social: 1, call_interval_s: individual}, at_most: {bad_share: 0.1}}]
        max_blocks: 16                 # bounds of new composites (also max_alts, max_conds, max_repeat, max_depth,
                                       # min_length, max_length, length); never below an earlier stage's
        max_loop_time: 120             # simulated seconds a loop runs at most in this stage (skillkit.MAX_LOOP_TIME)
        selection: {type: tournament, k: 2, lexicographic: 0.1}   # with evolve: select
      - name: group_20
        agents: 20
        join: {every_s: 10}            # from the individual pool by default; sample: copy takes the previous stage's

Every stage runs rounds (episodes of the scenario) with the agents' libraries carried from round to round,
until one group of its `until` conditions holds (or max_rounds, max_wall_s, max_sim_s). A round row holds the
scenario's final numbers, the libraries' record (diversity, ...) and call_interval_s, kept_social, bad_share.
Members of a group stage are the previous group stage's members (`inherit`, default the previous stage unless it
is isolated) and newcomers sampled from the `join.from` stage (default the first isolated stage, the individual
pool): they carry only their own libraries. `join.start` newcomers are there from the start (default 2 when no
one is carried over), the others are spawned every `every_s` simulated seconds (as `spawn` actions of the group;
later rounds start with everyone).

Each stage writes to <out>/<k>_<name>/: generations.jsonl (one line per round), skills.jsonl (the skills its
members hold) and stage.json (rounds, end, members with libraries and alleles, finetune result). A finetune
hook fn(stage=..., libs=..., out=..., rounds=..., members=..., **options) may return {"set": {...}}: overrides
for the later stages (e.g. the adapter the agents' model uses).

A runner runs a stage's rounds in place of the scenario: `runner: {call: "file.py:fn", ...}` at the top of the file
or in a stage (a stage's options update the file's; `args` lists are joined), with `duration` (simulated seconds per
round) in every stage. fn(stage, round, members, present, joins, rules, seed, out, device, pool, **options) runs the
first `present` members from the start and one more at each join time, and returns {"row": {...}, "members":
[{library, alleles, score}, ...]}; it adds the records of new skills to `pool` and registers them
(examples/skill_evolution/continuous.py:stage_round runs the continuing foraging world with them).

A bound given as a stage name (call_interval_s: individual) is that stage's last value. Each stage also reports its
trade-off: calls_per_min, call_interval_s (simulated seconds per model call, T_call), realtime_factor, bad_share,
score, effective_genotypes, and its loops: loop_call_share (decisions whose skill runs a loop) and loop_cycles
(cycles per loop started). A runner stage's value of skills is the runner's (continuous.py: --value shared
--value-per time in the stage's runner args).

    murmind stages <file> --out runs/staged [--set key=value ...] [--device cpu]
    murmind stages <file> --grid-file sweep.yaml --out runs/sweep            # one row per run and stage
"""

from __future__ import annotations

import copy
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from murmind import registry, skillkit

DEFAULT_ISOLATED = {"forbidden": ["social"], "allowed": ["core", "environment"]}


class StageError(ValueError):
    pass


def _as_list(v):
    return [] if v is None else (v if isinstance(v, list) else [v])


def _value(row: dict, key: str):
    """A dotted key of a round row (e.g. delivered, diversity.effective_genotypes)."""
    v = row
    for p in key.split("."):
        if not isinstance(v, dict) or p not in v:
            return None
        v = v[p]
    return v


def plateau(values: list, rounds: int, tol: float = 0.0) -> bool:
    """The best of the last `rounds` values is not above the best before them by more than tol (relative)."""
    vals = [v for v in values if v is not None]
    if len(vals) <= rounds:
        return False
    before, last = max(vals[:-rounds]), max(vals[-rounds:])
    return last <= before + tol * abs(before)


def group_holds(group: dict, rows: list[dict], ref=None) -> bool:
    """Whether one group of end conditions holds after these rounds (at_least, at_most, plateau; all given ones).
    A bound given as a stage name is that stage's last value of the same key (`ref(stage, key)`)."""
    row = rows[-1]

    def bound(k, v):
        return ref(v, k) if isinstance(v, str) and ref is not None else v

    for k, v in (group.get("at_least") or {}).items():
        x, b = _value(row, k), bound(k, v)
        if x is None or b is None or x < b:
            return False
    for k, v in (group.get("at_most") or {}).items():
        x, b = _value(row, k), bound(k, v)
        if x is None or b is None or x > b:
            return False
    p = group.get("plateau")
    if p is not None and not plateau([_value(r, p["key"]) for r in rows], int(p.get("rounds", 3)), float(p.get("tol", 0.0))):
        return False
    return True


# ---- sampling newcomers -------------------------------------------------------------------------------
def sample_members(pool: list[dict], k: int, how: str, rng: np.random.Generator) -> list[dict]:
    """k members of a pool: diverse (farthest-point by block distance of their libraries, starting from the best
    score), random, or best (highest scores). Past the pool's size, it starts over."""
    if not pool or k <= 0:
        return []
    if how == "random":
        order = rng.permutation(len(pool)).tolist()
    elif how == "best":
        order = sorted(range(len(pool)), key=lambda i: -pool[i].get("score", 0.0))
    elif how == "diverse":
        from murmind.skilllearn.diversity import Fingerprints, _jaccard

        fps = Fingerprints(None)
        bags = [Counter(b for s in m["library"] if s in skillkit.REGISTRY for b in [fps.skill(s)] + fps.blocks(s))
                for m in pool]
        first = max(range(len(pool)), key=lambda i: (pool[i].get("score", 0.0), -i))
        order, dist = [first], np.array([_jaccard(bags[first], b) for b in bags])
        while len(order) < len(pool):
            dist[order] = -1.0
            j = int(np.argmax(dist))
            order.append(j)
            dist = np.minimum(dist, [_jaccard(bags[j], b) for b in bags])
    else:
        raise StageError(f"join.sample: diverse, random, best or copy, not {how!r}")
    return [copy.deepcopy(pool[order[i % len(order)]]) for i in range(k)]


# ---- the runner ---------------------------------------------------------------------------------------
class Stages:
    """The stages of a stage file (see the module text); run() runs them in order."""

    def __init__(self, path: str | Path | dict, overrides: dict | None = None, out: str | Path | None = None,
                 device: str = "cuda:0", verbose: bool = False, base_dir: str | Path | None = None):
        from murmind import scenario

        if isinstance(path, dict):
            self.spec, self.base = copy.deepcopy(path), Path(base_dir or ".").resolve()
        else:
            self.spec, self.base = scenario.read(path), Path(path).resolve().parent
        for k, v in (overrides or {}).items():
            scenario.set_key(self.spec, k, v)
        if not self.spec.get("stages"):
            raise StageError("a stage file needs `stages`")
        if "scenario" not in self.spec and not (self.spec.get("runner") or all(s.get("runner") for s in self.spec["stages"])):
            raise StageError("a stage file needs `scenario` (a file or a scenario dict) or a `runner`")
        self.out = Path(out) if out is not None else None
        self.device, self.verbose = device, verbose
        self.seed = int(self.spec.get("seed", 0))
        self.rng = np.random.default_rng([self.seed, 104729])
        self.later: dict = {}  # overrides from finetune hooks, for the stages after them
        self.done: dict[str, dict] = {}  # stage name -> its record (members, rounds, rules)
        self.backends: dict = {}
        self.pool: dict = {}  # every pool record of the learned skills so far
        names = [s.get("name") or f"stage{i}" for i, s in enumerate(self.spec["stages"])]
        if len(set(names)) != len(names):
            raise StageError("stage names must differ")
        for i, s in enumerate(self.spec["stages"]):
            s.setdefault("name", names[i])
            j = s.get("join") or {}
            if j.get("from") is not None and j["from"] not in names[:i]:
                raise StageError(f"stage {s['name']}: join.from {j['from']!r} is not an earlier stage")
            for key in ("inherit", "from"):
                if s.get(key) is not None and s[key] not in names[:i]:
                    raise StageError(f"stage {s['name']}: {key} {s[key]!r} is not an earlier stage")
            if not isinstance(s.get("agents"), int) or s["agents"] < 1:
                raise StageError(f"stage {s['name']}: agents must be a positive integer")
            if not s.get("isolated") and j.get("sample", "diverse") != "copy" and j.get("from") is None \
                    and not any(x.get("isolated") for x in self.spec["stages"][:i]) and s.get("inherit") is None and i > 0:
                raise StageError(f"stage {s['name']}: no isolated stage before it to take newcomers from (join.from)")
        # a group phase leaves its members' skills room to grow: its bounds are not below an earlier stage's
        for key in ("max_blocks", "max_length", "max_alts", "max_conds", "max_repeat", "max_depth"):
            top = None
            for s in self.spec["stages"]:
                v = s.get(key)
                if v is None:
                    continue
                if top is not None and v < top:
                    raise StageError(f"stage {s['name']}: {key} {v} is below an earlier stage's ({top}); later "
                                     "stages keep at least the room the earlier ones had")
                top = v if top is None else max(top, v)

    # ---- scenario of a stage ----------------------------------------------------------------------
    def _scenario(self, st: dict, alive: int, joins: list[float]):
        from murmind import scenario

        src = self.spec["scenario"]
        raw = scenario.read(self.base / src) if isinstance(src, str) else copy.deepcopy(src)
        where = (self.base / src).resolve().parent if isinstance(src, str) else self.base
        ov = {**(self.spec.get("set") or {}), **self.later, **(st.get("set") or {})}
        for k, v in ov.items():
            scenario.set_key(raw, k, v)
        raw.pop("generations", None)
        groups = raw["agents"]
        gname = self.spec.get("group")
        gi = 0 if gname is None else next((i for i, g in enumerate(groups) if g.get("name") == gname), None)
        if gi is None:
            raise StageError(f"group {gname!r} is not in the scenario")
        g = groups[gi]
        g["count"], g["alive"] = int(st["agents"]), int(alive)
        if st.get("operators") is not None:
            raw.setdefault("libraries", {})["operators"] = st["operators"]
        if joins:
            gname = g.setdefault("name", f"group{gi}")
            place = (st.get("join") or {}).get("place")
            sched = list(raw.get("schedule") or [])
            for t in joins:
                a = {"at": float(t), "do": "spawn", "group": gname, "count": 1}
                if place:
                    a["placement"] = place
                sched.append(a)
            raw["schedule"] = sorted(sched, key=lambda a: float(a["at"]))
        return scenario.Scenario(raw, where, None), gi

    # ---- one stage ----------------------------------------------------------------------------------
    def _rules(self, st: dict):
        from murmind.skilllearn.phases import PhaseRules

        iso = st.get("isolated", False)
        allowed = st.get("allowed", DEFAULT_ISOLATED["allowed"] if iso else None)
        forbidden = st.get("forbidden", DEFAULT_ISOLATED["forbidden"] if iso else [])
        caps = {k: st[k] for k in PhaseRules.CAPS + ("length", "max_loop_time") if st.get(k) is not None}
        if allowed is None and not forbidden and not caps:
            return None
        return PhaseRules(allowed=allowed, forbidden=set(forbidden), keep=st.get("keep", True), **caps)

    def run_stage(self, k: int) -> dict:
        """Stage k (see the module text); a stage's max_loop_time holds while it runs."""
        mlt = self.spec["stages"][k].get("max_loop_time")
        prev = skillkit.set_limits(max_loop_time=mlt) if mlt is not None else None
        try:
            return self._run_stage(k)
        finally:
            if prev is not None:
                skillkit.set_limits(**prev)

    def _members(self, k: int, st: dict) -> tuple[list[dict], int]:
        """The members of stage k at its start (carried ones first, then newcomers), and how many are there at t=0."""
        stages = self.spec["stages"]
        if st.get("isolated"):
            src = st.get("from")
            if src is None:
                return [{"library": [], "alleles": {}, "origin": f"{st['name']}:{i}"} for i in range(st["agents"])], \
                    st["agents"]
            return sample_members(self.done[src]["members"], st["agents"], st.get("sample", "diverse"), self.rng), \
                st["agents"]
        prev = stages[k - 1] if k > 0 else None
        inherit = st.get("inherit", prev["name"] if prev is not None and not prev.get("isolated") else None)
        carried = [copy.deepcopy(m) for m in self.done[inherit]["members"]][: st["agents"]] if inherit else []
        j = st.get("join") or {}
        how = j.get("sample", "diverse")
        if how == "copy":
            src = j.get("from") or (prev["name"] if prev is not None else None)
            newcomers = sample_members(self.done[src]["members"] if src else [], st["agents"] - len(carried), "random",
                                       self.rng)
        else:
            src = j.get("from") or next((s["name"] for s in stages[:k] if s.get("isolated")), None)
            if src is None:
                raise StageError(f"stage {st['name']}: no isolated stage before it to take newcomers from (join.from)")
            newcomers = sample_members(self.done[src]["members"], st["agents"] - len(carried), how, self.rng)
            mut = float(j.get("mutate", 0.0))
            if mut > 0:
                newcomers = [self._mutate(m, mut, self.done[src]["rules"]) for m in newcomers]
        for m in newcomers:
            m["joined"] = st["name"]
            m.pop("score", None)
        start = j.get("start", 2 if not carried else 0)
        return carried + newcomers, len(carried) + min(int(start), len(newcomers))

    def _mutate(self, m: dict, p: float, rules) -> dict:
        """A newcomer's library varied a little (Edit and Mutate, each with probability p), under its source's rules."""
        from murmind.skilllearn import SkillLibraries
        from murmind.skilllearn.edits import Edit, Mutate

        libs = SkillLibraries(1, [], operators=[Edit(p=p), Mutate(p=p)], seed=int(self.rng.integers(1 << 31)),
                              diversity=False, max_skills=max(8, len(m["library"])))
        libs.pool.update(copy.deepcopy(self.pool))
        libs.libs[0] = [s for s in m["library"] if s in skillkit.REGISTRY]
        libs.alleles[0] = copy.deepcopy(m.get("alleles") or {})
        libs.rules = rules
        libs.vary([0])
        for name, rec in libs.pool.items():
            self.pool.setdefault(name, rec)
        return {**m, "library": list(libs.libs[0]), "alleles": copy.deepcopy(libs.alleles[0])}

    def _register(self, members: list[dict]) -> None:
        """Register the skills the members hold that are not registered (any more), from the pool's records,
        dependencies first: a skill pruned in a later stage stays usable by the pool's newcomers."""
        def visit(s, depth=0):
            if s in skillkit.REGISTRY or s not in self.pool or depth > skillkit.MAX_DEPTH + 1:
                return
            r = self.pool[s]
            d = r.get("definition") or {}
            deps = [o["skill"] for st in d.get("steps", []) for o in [st] + list(st.get("alts") or [])] \
                if r.get("kind") == "composite" else [d.get("base")] if r.get("kind") == "preset" else list(d.get("uses", []))
            for x in deps:
                if isinstance(x, str):
                    visit(x, depth + 1)
            try:
                skillkit.from_dict({"kind": r["kind"], "name": s, "description": r.get("description", ""), **d})
            except skillkit.SkillError:
                pass

        for m in members:
            for s in m.get("library") or []:
                visit(s)

    def _closure(self, names) -> list[str]:
        """These pool skills and the pool skills they run, dependencies first."""
        seen, order = set(), []

        def visit(s, depth=0):
            if s in seen or s not in self.pool or depth > skillkit.MAX_DEPTH + 1:
                return
            seen.add(s)
            r = self.pool[s]
            d = r.get("definition") or {}
            deps = [o["skill"] for st in d.get("steps", []) for o in [st] + list(st.get("alts") or [])] \
                if r.get("kind") == "composite" else [d.get("base")] if r.get("kind") == "preset" else list(d.get("uses", []))
            for x in deps:
                if isinstance(x, str):
                    visit(x, depth + 1)
            order.append(s)

        for s in sorted(names):
            visit(s)
        return order

    def _runner(self, st: dict):
        """The stage's round runner (the file's `runner`, updated by the stage's; `args` lists are joined), or None."""
        a, b = self.spec.get("runner"), st.get("runner")
        if not a and not b:
            return None
        opts = {**(a or {}), **(b or {})}
        opts["args"] = list((a or {}).get("args") or []) + list((b or {}).get("args") or [])
        return _call(opts, self.base), {kk: v for kk, v in opts.items() if kk != "call"}

    def _run_stage(self, k: int) -> dict:
        if self._runner(self.spec["stages"][k]) is not None:
            return self.run_stage_with(k)
        from murmind import bench
        from murmind.scenario import ScenarioTask, _score, make_libraries
        from murmind.skilllearn.phases import start_phase

        st = self.spec["stages"][k]
        name = st["name"]
        o = (self.out / f"{k}_{name}") if self.out is not None else None
        self._register([m for r in self.done.values() for m in r["members"]])
        members, present = self._members(k, st)
        every = float((st.get("join") or {}).get("every_s", 0.0))
        queue = len(members) - present
        sc, gi = self._scenario(st, present, [])
        first = sum(int(g.count) for g in sc.spec.agents[:gi])
        n = sum(int(g.count) for g in sc.spec.agents)
        libs = make_libraries(sc, n, o)
        libs.pool.update(copy.deepcopy(self.pool))
        slots = list(range(first, first + st["agents"]))
        for slot, m in zip(slots, members):
            libs.libs[slot] = [s for s in m["library"] if s in skillkit.REGISTRY]
            libs.alleles[slot] = {g: dict(v) for g, v in (m.get("alleles") or {}).items() if g in libs.libs[slot]}
            libs.idle[slot] = dict.fromkeys(libs.libs[slot], 0)
        rules = self._rules(st)
        start_phase(libs, rules)
        evolve = st.get("evolve", "vary")
        sel = None
        if evolve == "select":
            S = sc.spec.libraries.selection
            if st.get("selection") is not None:
                so = dict(st["selection"])
                sel = registry.get("selection", so.pop("type", "tournament"))(**so)
            else:
                sel = registry.get("selection", S.type)(**S.options) if S is not None else \
                    registry.get("selection", "tournament")()
        shared = {"libraries": libs, "backends": self.backends, "seed": self.seed}
        rows, t0, sim, end = [], time.perf_counter(), 0.0, None
        groups = _as_list(st.get("until"))
        for rnd in range(int(st.get("max_rounds", 10))):
            joins = [every * (i + 1) for i in range(queue) if every * (i + 1) < sc.spec.duration] if every > 0 else []
            if every <= 0:
                queue = 0  # no interval: everyone is there from the start
            sc, _ = self._scenario(st, len(members) - queue, joins)
            shared["generation"] = rnd
            task = ScenarioTask(sc, (), out=(o / f"r{rnd:03d}") if o is not None and st.get("keep_rounds") else None,
                                shared=shared)
            tr = time.perf_counter()
            r = bench.run(task, {}, seed=self.seed * 100000 + k * 1000 + rnd, device=self.device,
                          sample_every=sc.spec.metrics.every)
            queue -= len(joins)
            run = task.last_run
            alive = run.world.alive.numpy()[:n] > 0
            scores = np.asarray(_score(sc, run), float)
            stats = dict(run.cognition.stats) if run.cognition is not None else {}
            if run.decision_log is not None and run.decision_log.rows is not None:
                libs.observe(run.decision_log.rows)
            sim += sc.spec.duration
            live = np.asarray(slots)[alive[slots]]
            row = libs.record(alive=alive, metric=r["result"], stage=name, round=rnd, decisions=stats.get("decisions"),
                              score={"mean": round(float(scores[live].mean()), 4) if len(live) else 0.0},
                              wall_s=round(time.perf_counter() - tr, 2),
                              **self._measures(libs, alive, run, sc, slots, time.perf_counter() - tr))
            rows.append({**r["result"], **{kk: v for kk, v in row.items() if kk != "metric"}})
            if self.verbose:
                print(json.dumps({"stage": name, "round": rnd, **r["result"], "call_interval_s": row["call_interval_s"],
                                  "kept_social": row["kept_social"], "bad_share": row["bad_share"]}), flush=True)
            for i, m in enumerate(members):
                m["score"] = 0.5 * m.get("score", 0.0) + float(scores[slots[i]])
            if rnd + 1 >= int(st.get("min_rounds", 1)) and not queue and \
                    any(group_holds(g, rows, self._ref) for g in groups):
                end = "until"
            elif st.get("max_wall_s") is not None and time.perf_counter() - t0 >= st["max_wall_s"]:
                end = "max_wall_s"
            elif st.get("max_sim_s") is not None and sim >= st["max_sim_s"]:
                end = "max_sim_s"
            if end is not None:
                break
            if evolve == "vary":
                libs.vary(live)
            elif evolve == "select":
                libs.next_generation(scores, sel, alive, calls=None if run.cognition is None else run.cognition.calls[:n])
        end = end or "max_rounds"
        for i, m in enumerate(members):
            m["library"] = list(libs.libs[slots[i]])
            m["alleles"] = copy.deepcopy(libs.alleles[slots[i]])
            m.setdefault("origin", f"{name}:{i}")
        self.pool.update(libs.pool)
        rec = {"stage": name, "index": k, "agents": st["agents"], "rounds": len(rows), "end": end,
               "wall_s": round(time.perf_counter() - t0, 2), "sim_s": sim, "members": members, "rules": rules,
               "last": rows[-1] if rows else None, **self._totals(rows, sim, time.perf_counter() - t0)}
        ft = st.get("finetune")
        if ft is not None:
            fn = _call(ft, self.base)
            res = fn(stage=name, libs=libs, out=o, rounds=rows, members=members,
                     **{kk: v for kk, v in ft.items() if kk != "call"}) or {}
            rec["finetune"] = dict(res)
            self.later.update(res.get("set") or {})
        self.done[name] = rec
        if o is not None:
            o.mkdir(parents=True, exist_ok=True)
            held = {s for m in members for s in m["library"]} | libs.held()
            skillkit.save_library(str(o / "skills.jsonl"), sorted(s for s in held if s in skillkit.REGISTRY))
            out = {kk: v for kk, v in rec.items() if kk != "rules"}
            out["rules"] = None if rules is None else {"allowed": None if rules.allowed is None else sorted(rules.allowed),
                                                       "forbidden": sorted(rules.forbidden), "keep": rules.keep}
            (o / "stage.json").write_text(json.dumps(out, indent=1, default=_jsonable))
        libs.close()
        return rec

    def run_stage_with(self, k: int) -> dict:
        """A stage whose rounds a runner runs (see the module text): fn(stage, round, members, present, joins, rules,
        seed, out, device, pool, **options) -> {"row": {...}, "members": [{library, alleles, score}, ...]} for the
        members that took part (the first `present` from the start, then one per join time)."""
        st = self.spec["stages"][k]
        name = st["name"]
        fn, opts = self._runner(st)
        o = (self.out / f"{k}_{name}") if self.out is not None else None
        self._register([m for r in self.done.values() for m in r["members"]])
        members, present = self._members(k, st)
        if st.get("duration") is None:
            raise StageError(f"stage {name}: a stage run by a runner needs `duration` (simulated seconds per round)")
        dur = float(st["duration"])
        every = float((st.get("join") or {}).get("every_s", 0.0))
        queue = len(members) - present
        rules = self._rules(st)
        rows, t0, sim, end = [], time.perf_counter(), 0.0, None
        groups = _as_list(st.get("until"))
        for rnd in range(int(st.get("max_rounds", 10))):
            if every <= 0:
                queue = 0  # no interval: everyone is there from the start
            joins = [every * (i + 1) for i in range(queue) if every * (i + 1) < dur] if every > 0 else []
            here = len(members) - queue
            took = members[: here + len(joins)]
            res = fn(stage={**st, "duration": dur}, round=rnd, members=took, present=here, joins=joins, rules=rules,
                     seed=self.seed * 100000 + k * 1000 + rnd, out=(o / f"r{rnd:03d}") if o is not None else None,
                     device=self.device, pool=self.pool, **opts)
            queue -= len(joins)
            for m, got in zip(took, res["members"]):
                m["library"] = list(got.get("library") or [])
                m["alleles"] = copy.deepcopy(got.get("alleles") or {})
                m["score"] = 0.5 * m.get("score", 0.0) + float(got.get("score", 0.0))
            sim += dur
            row = {"stage": name, "round": rnd, "members": len(took), **res["row"]}
            rows.append(row)
            if o is not None:
                o.mkdir(parents=True, exist_ok=True)
                with open(o / "generations.jsonl", "a") as f:
                    f.write(json.dumps(row, default=_jsonable) + "\n")
            if self.verbose:
                print(json.dumps({kk: row.get(kk) for kk in ("stage", "round", "members", "per_robot_per_min",
                                                             "call_interval_s", "kept_social", "bad_share")}), flush=True)
            if rnd + 1 >= int(st.get("min_rounds", 1)) and not queue and \
                    any(group_holds(g, rows, self._ref) for g in groups):
                end = "until"
            elif st.get("max_wall_s") is not None and time.perf_counter() - t0 >= st["max_wall_s"]:
                end = "max_wall_s"
            elif st.get("max_sim_s") is not None and sim >= st["max_sim_s"]:
                end = "max_sim_s"
            if end is not None:
                break
        end = end or "max_rounds"
        for i, m in enumerate(members):
            m.setdefault("origin", f"{name}:{i}")
        rec = {"stage": name, "index": k, "agents": st["agents"], "rounds": len(rows), "end": end,
               "wall_s": round(time.perf_counter() - t0, 2), "sim_s": sim, "members": members, "rules": rules,
               "last": rows[-1] if rows else None, **self._totals(rows, sim, time.perf_counter() - t0)}
        self.done[name] = rec
        if o is not None:
            o.mkdir(parents=True, exist_ok=True)
            with open(o / "skills.jsonl", "w") as f:  # the skills the members hold and those they run, dependencies first
                for s in self._closure({s for m in members for s in m["library"]}):
                    f.write(json.dumps(self.pool[s], default=_jsonable) + "\n")
            out = {kk: v for kk, v in rec.items() if kk != "rules"}
            out["rules"] = None if rules is None else {"allowed": None if rules.allowed is None else sorted(rules.allowed),
                                                       "forbidden": sorted(rules.forbidden), "keep": rules.keep}
            (o / "stage.json").write_text(json.dumps(out, indent=1, default=_jsonable))
        return rec

    def _ref(self, stage: str, key: str):
        last = (self.done.get(stage) or {}).get("last")
        if last is None:
            raise StageError(f"an end condition refers to stage {stage!r}, which has not run")
        return _value(last, key)

    @staticmethod
    def _measures(libs, alive, run, sc, slots, wall) -> dict:
        """The trade-off numbers of a round (murmind.scenario.tradeoff over the members: calls_per_min,
        call_interval_s, realtime_factor), kept_social (genes with social content held by the living members) and
        bad_share (living members holding a gene judged worse than its reference; 0 without a SkillValue)."""
        from murmind.scenario import tradeoff
        from murmind.skilllearn.phases import skill_categories

        ids = [a for a in slots if alive[a]]
        mask = np.zeros(len(alive), bool)
        mask[ids] = True
        calls = run.cognition.calls[: len(alive)] if run.cognition is not None else None
        out = tradeoff(sc.spec.duration, wall, calls, mask)
        held = {s for a in ids for s in libs.libs[a]}
        val = libs.value
        bad = sum(1 for a in ids if val is not None and any(val.worse(a, s) for s in libs.libs[a]))
        return {**out, "kept_social": sum(1 for s in held if "social" in skill_categories(s)),
                "bad_share": round(bad / len(ids), 4) if ids else 0.0, **Stages._loops(run, ids)}

    @staticmethod
    def _loops(run, ids) -> dict:
        """loop_call_share: the members' decisions whose first skill runs a loop (murmind.genes.looped), of those that
        called a skill; loop_cycles: cycles per loop started in the round."""
        from murmind.genes import looped

        rows = getattr(getattr(run, "decision_log", None), "rows", None) or []
        mine = set(ids)
        first = [c[0]["skill"] for r in rows if r.get("type") is None and r.get("agent") in mine
                 and (c := (r.get("decision") or {}).get("skill_calls"))]
        st = run.cognition.genes.stats if run.cognition is not None and run.cognition.genes is not None else {}
        n = st.get("loops", 0)
        return {"loop_call_share": round(sum(map(looped, first)) / len(first), 4) if first else 0.0,
                "loop_cycles": round(st.get("loop_cycles", 0) / n, 3) if n else None}

    @staticmethod
    def _totals(rows: list, sim: float, wall: float) -> dict:
        """A stage's trade-off: mean calls per robot per simulated minute and simulated seconds per call over its
        rounds, simulated seconds per wall second, and the last round's score and diversity."""
        def mean(k):
            v = [r[k] for r in rows if r.get(k) is not None]
            return round(float(np.mean(v)), 4) if v else None

        last = rows[-1] if rows else {}
        return {"calls_per_min": mean("calls_per_min"), "call_interval_s": mean("call_interval_s"),
                "loop_call_share": mean("loop_call_share"), "loop_cycles": mean("loop_cycles"),
                "realtime_factor": round(sim / wall, 3) if wall > 0 else None, "bad_share": last.get("bad_share"),
                "score": (last.get("score") or {}).get("mean"),
                "effective_genotypes": (last.get("diversity") or {}).get("effective_genotypes")}

    def run(self) -> dict:
        t0 = time.perf_counter()
        try:
            for k in range(len(self.spec["stages"])):
                self.run_stage(k)
        finally:
            from murmind.scenario import _close_backends

            _close_backends(self.backends)
        summary = {"stages": [{kk: v for kk, v in r.items() if kk not in ("members", "rules")}
                              for r in self.done.values()], "wall_s": round(time.perf_counter() - t0, 2)}
        if self.out is not None:
            self.out.mkdir(parents=True, exist_ok=True)
            (self.out / "stages.json").write_text(json.dumps(summary, indent=1, default=_jsonable))
        return summary


def _jsonable(o):
    if isinstance(o, (np.integer, np.floating)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, set):
        return sorted(o)
    return str(o)


def _call(spec: dict, base: Path):
    from murmind.scenario import _import

    target = spec.get("call")
    if not isinstance(target, str) or ":" not in target:
        raise StageError("finetune: give call: 'module:fn' (or 'file.py:fn')")
    return _import(target, "finetune.call", base)


def main(argv=None) -> int:
    import argparse
    import sys

    from murmind.cli import _pairs

    ap = argparse.ArgumentParser(prog="murmind stages", description="staged training: individuals, then growing groups")
    ap.add_argument("file")
    ap.add_argument("--set", nargs="*", default=[], metavar="K=V", help="overrides of the stage file (dotted keys)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--grid", nargs="*", default=[], metavar="K=V1,V2", help="sweep: stage-file keys to vary")
    ap.add_argument("--grid-file", default=None, help="sweep file: {grid: {...}, set: {...}, seeds: S}")
    ap.add_argument("--seeds", type=int, default=None, help="sweep: seeds 0..S-1 (default 1)")
    a = ap.parse_args(argv)
    try:
        from murmind.cli import grid_file

        fgrid, fset, fseeds = grid_file(a.grid_file)
        grid, base = {**fgrid, **_pairs(a.grid, True)}, {**fset, **_pairs(a.set, False)}
        if not grid and a.seeds is None and fseeds is None:
            s = Stages(a.file, base, a.out, a.device, verbose=not a.quiet).run()
            print(json.dumps(s["stages"], default=_jsonable))
            return 0
        sweep(a.file, grid, base, a.seeds or fseeds or 1, a.out, a.device, not a.quiet)
    except (StageError, ValueError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


def sweep(path, grid: dict, base: dict, seeds: int, out, device: str, verbose: bool = False) -> list[dict]:
    """Every grid point and seed of a stage file: one row per stage (its trade-off numbers), written to
    <out>/sweep.jsonl; each run's outputs in <out>/<k>/."""
    from murmind.bench import grid_points

    rows = []
    for k, gp in enumerate(grid_points(grid)):
        for seed in range(seeds):
            o = Path(out) / f"{k:03d}_s{seed}" if out is not None else None
            r = Stages(path, {**base, **gp, "seed": seed}, o, device, verbose=False).run()
            for st in r["stages"]:
                row = {"grid": gp, "seed": seed, **{x: st.get(x) for x in
                       ("stage", "rounds", "end", "score", "calls_per_min", "call_interval_s", "realtime_factor",
                        "bad_share", "effective_genotypes", "loop_call_share", "loop_cycles")}}
                rows.append(row)
                if verbose:
                    print(json.dumps(row), flush=True)
            if out is not None:
                Path(out).mkdir(parents=True, exist_ok=True)
                with open(Path(out) / "sweep.jsonl", "a") as f:
                    for row in rows[-len(r["stages"]):]:
                        f.write(json.dumps(row, default=_jsonable) + "\n")
    return rows


if __name__ == "__main__":
    raise SystemExit(main())
