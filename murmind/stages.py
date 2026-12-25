"""Staged training: individuals first, then groups that grow by newcomers joining one at a time.

A stage file names a scenario (with `libraries` and model-controlled agents) and a list of stages:

    scenario: foraging.yaml            # relative to the stage file
    set: {...}                         # overrides of the scenario for every stage
    group: robots                      # the agent group whose size the stages set (default the first)
    seed: 0
    defaults: {group: {rounds: {log2: 3, min: 4}}}   # stage keys for every group stage (isolated: for the
                                                     # isolated ones); a stage's own keys win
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
        loop_time_schedule: {steps: [30, 60, 120, 300], key: score.mean, tol: 0.0}
                                       # how long loops run: from 30 s, one step up after each round whose key did not
                                       # drop by more than tol (relative); each round row has loop_time_cap
        target_call_interval_s: 30     # skill-length gate: rounds go on until a round's call_interval_s reaches 30 s
        score_floor: first_round       # ... and its score.mean is not below the first round's (none | <number>)
        on_gate_fail: stop             # a cap (max_rounds, max_wall_s, max_sim_s) came first: stop here | continue
        min_rounds: 8                  # rounds trained before the gate or until is checked (default 1)
        gate: {score_floor: previous_stage, score_tol: 0.05, target_call_interval_s: previous_stage,
               speed_floor: previous_stage, max_rounds: 20}
                                       # optional floors that must all hold in one round (see Gate); its caps are
                                       # the stage's
        schedules: {p_summarize: {start: 0.3, factor: 0.85, min: 0.02}, p_edit: {start: 0.2, end: 0.0},
                    p_chain: [0.3, 0.2, 0.1]}
                                       # per-round values of numeric options (exponential, linear over max_rounds, a
                                       # list): runner stages pass them as runner options or --name flags, scenario
                                       # stages as scenario keys; each round row has schedule
        keep_best: {metric: both, tol: 0.05}   # runner stages: a round worse than the best so far (score,
                                       # call_interval_s or both, by more than tol) is undone for the next round
        value_carry: 0.7               # runner stages: the skill values at the end of a round (times 0.7) start the next
        converge: {k: 3, cv: 0.1, keys: [calls_per_min, score.mean], end: false}
                                       # converged: the last k rounds vary by less than cv (std / mean); end: true
                                       # ends the stage there
        worlds: 5                      # runner stages: the members split into worlds with clocks of their own
        parallel: 5                    # worlds run at once (default all)
      - name: group_20
        agents: 20
        join: {every_s: 10}            # from the individual pool by default; sample: copy takes the previous stage's
        rounds: 8                      # exactly 8 rounds (min_rounds = max_rounds = 8); or scaled with the robots:
                                       # {per_robots: 0.1, min: 4, max: 40}: round(0.1 * agents), clamped
                                       # {log2: 3, min: 4}: 4 + 3 per doubling over the first group stage's agents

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

Worlds (`worlds: K`, a runner stage without join.every_s): each round runs K worlds side by side, each a run of the
runner with its own members, seed and clock. A world steps at full speed until one of its robots waits for an answer
that is due; requests of all worlds go to the same servers. The round row has clock: per_world, the robots' means,
world_speed and robot_speed (simulated world- and robot-seconds per wall second) and one entry per world.

Speed numbers (murmind.speed) are in every round row and stage record as `speed`: seconds_per_call, requests_per_s,
realtime_factor, latency p50 / p90, tokens per call, prefix_cache_hit_rate (when the servers report it), the stall,
robots_per_server_realtime and the bound that limited the speed; `server_rps` (file or stage) gives a measured server
throughput for them.

A bound given as a stage name (call_interval_s: individual) is that stage's last value. Each stage also reports its
trade-off: calls_per_min, call_interval_s (simulated seconds per model call, T_call), realtime_factor, bad_share,
score, effective_genotypes, and its loops: loop_call_share (decisions whose skill runs a loop) and loop_cycles
(cycles per loop started). A runner stage's value of skills is the runner's (continuous.py: --value shared
--value-per time in the stage's runner args).

    murmind stages <file> --out runs/staged [--set key=value ...] [--device cpu]
    murmind stages <file> --grid-file sweep.yaml --out runs/sweep            # one row per run and stage
    murmind stages timeline runs/staged      # timeline.csv / timeline.json: every window on one wall clock

Timeline records: every round row has wall_t0 / wall_t1 (epoch seconds), sim_s, stage_index and join_times; a
runner's window records (continuous.py) carry wall_t0 / wall_t1, t0 / t (simulated), the joins of the window
({t, robot, wall}), the speed numbers (murmind.speed) and the stage, stage_index, round (and world) they belong to.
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
        _apply_defaults(self.spec)
        names = [s.get("name") or f"stage{i}" for i, s in enumerate(self.spec["stages"])]
        if len(set(names)) != len(names):
            raise StageError("stage names must differ")
        self.names = names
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
        for s in self.spec["stages"]:
            w = s.get("worlds", 1)
            if not isinstance(w, int) or isinstance(w, bool) or w < 1:
                raise StageError(f"stage {s['name']}: worlds must be a positive integer")
            if w > 1 and not (self.spec.get("runner") or s.get("runner")):
                raise StageError(f"stage {s['name']}: worlds > 1 needs a runner (each world is a run of its own)")
            if w > 1 and float((s.get("join") or {}).get("every_s", 0.0)) > 0:
                raise StageError(f"stage {s['name']}: worlds > 1 runs every member from the start (no join.every_s)")
            _schedule(s)
        for i, s in enumerate(self.spec["stages"]):
            _check_schedules(s)
            KeepBest(s)
            Converge(s)
            c = s.get("value_carry")
            if c is not None and (isinstance(c, bool) or not isinstance(c, (int, float)) or not 0 <= c <= 1):
                raise StageError(f"stage {s['name']}: value_carry is a factor in [0, 1]")
            if (c is not None or s.get("keep_best")) and not (self.spec.get("runner") or s.get("runner")):
                raise StageError(f"stage {s['name']}: keep_best and value_carry need a runner")
            Gate(s, names[:i])
            for key in GATE_CAPS:  # the gate's caps are the stage's
                if key in (s.get("gate") or {}):
                    s[key] = s["gate"][key]
        first = next((x["agents"] for x in self.spec["stages"] if not x.get("isolated")), None)
        for s in self.spec["stages"]:
            if s.get("rounds") is None:
                continue
            if isinstance(s["rounds"], dict):
                s["rounds_rule"] = s["rounds"]
            n = s["rounds"] = _rounds(s, first)  # exactly n rounds: min_rounds = max_rounds = n
            if any(s.get(key, n) != n for key in ("min_rounds", "max_rounds")):
                raise StageError(f"stage {s['name']}: rounds {n} and min_rounds / max_rounds differ")
            s["min_rounds"] = s["max_rounds"] = n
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
        prev = skillkit.set_limits(max_loop_time=mlt)
        try:
            return self._run_stage(k)
        finally:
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
        sched = LoopSchedule(st)
        gate = self._gate(k)
        conv = Converge(st)
        meter = None
        for rnd in range(int(st.get("max_rounds", 10))):
            if sched.on:
                skillkit.set_limits(loop_time_cap=sched.cap)
            joins = [every * (i + 1) for i in range(queue) if every * (i + 1) < sc.spec.duration] if every > 0 else []
            if every <= 0:
                queue = 0  # no interval: everyone is there from the start
            plan = _scheduled(st, rnd)  # scheduled scenario keys of this round
            sc, _ = self._scenario({**st, "set": {**(st.get("set") or {}), **plan}} if plan else st,
                                   len(members) - queue, joins)
            shared["generation"] = rnd
            task = ScenarioTask(sc, (), out=(o / f"r{rnd:03d}") if o is not None and st.get("keep_rounds") else None,
                                shared=shared)
            tr, w0 = time.perf_counter(), time.time()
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
            wall_r = time.perf_counter() - tr
            live = np.asarray(slots)[alive[slots]]
            if meter is None and self.backends:
                from murmind.speed import SpeedMeter

                meter = SpeedMeter(list(self.backends.values()), server_rps=self._server_rps(st), zero=True)
            speed = {"speed": meter.window(sc.spec.duration, len(live), wall_r)} if meter is not None else {}
            row = libs.record(alive=alive, metric=r["result"], stage=name, round=rnd, decisions=stats.get("decisions"),
                              score={"mean": round(float(scores[live].mean()), 4) if len(live) else 0.0},
                              wall_s=round(time.perf_counter() - tr, 2),
                              **self._measures(libs, alive, run, sc, slots, time.perf_counter() - tr), **speed,
                              **sched.record(), stage_index=k, wall_t0=round(w0, 3), wall_t1=round(time.time(), 3),
                              sim_s=sc.spec.duration, **({"join_times": [float(t) for t in joins]} if joins else {}),
                              **({"schedule": plan} if plan else {}))
            rows.append({**r["result"], **{kk: v for kk, v in row.items() if kk != "metric"}})
            sched.after(rows)
            conv.holds(rows)
            if self.verbose:
                print(json.dumps({"stage": name, "round": rnd, **r["result"], "call_interval_s": row["call_interval_s"],
                                  "kept_social": row["kept_social"], "bad_share": row["bad_share"]}), flush=True)
            for i, m in enumerate(members):
                m["score"] = 0.5 * m.get("score", 0.0) + float(scores[slots[i]])
            end = self._end(st, rows, rnd, queue, groups, t0, sim, gate, conv)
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
               "last": rows[-1] if rows else None, **self._totals(rows, sim, time.perf_counter() - t0), **sched.summary(),
               **gate.summary(rows, end), **_rounds_record(st), **conv.summary(rows)}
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
        sched = LoopSchedule(st)
        gate = self._gate(k)
        keep, conv = KeepBest(st), Converge(st)
        carry = st.get("value_carry")
        values = {} if carry is not None else None
        worlds = int(st.get("worlds", 1))
        extra = {"worlds": worlds, **({"parallel": int(st["parallel"])} if st.get("parallel") is not None else {})} \
            if worlds > 1 else {}
        for rnd in range(int(st.get("max_rounds", 10))):
            if sched.on:
                extra["loop_time_cap"] = sched.cap
            plan = _scheduled(st, rnd)
            ropts = _with_schedule(opts, plan)
            if values is not None:
                extra["values"] = values
            if every <= 0:
                queue = 0  # no interval: everyone is there from the start
            joins = [every * (i + 1) for i in range(queue) if every * (i + 1) < dur] if every > 0 else []
            here = len(members) - queue
            took = members[: here + len(joins)]
            w0 = time.time()
            res = fn(stage={**st, "duration": dur, "index": k}, round=rnd, members=took, present=here, joins=joins, rules=rules,
                     seed=self.seed * 100000 + k * 1000 + rnd, out=(o / f"r{rnd:03d}") if o is not None else None,
                     device=self.device, pool=self.pool, **ropts, **extra)
            queue -= len(joins)
            for m, got in zip(took, res["members"]):
                m["library"] = list(got.get("library") or [])
                m["alleles"] = copy.deepcopy(got.get("alleles") or {})
                m["score"] = 0.5 * m.get("score", 0.0) + float(got.get("score", 0.0))
            sim += dur
            row = {"stage": name, "round": rnd, "members": len(took), **res["row"], **sched.record(),
                   "stage_index": k, "wall_t0": round(w0, 3), "wall_t1": round(time.time(), 3), "sim_s": dur,
                   **({"join_times": [float(t) for t in joins]} if joins else {}),
                   **({"schedule": plan} if plan else {})}
            if values is not None:
                values = _carry(res.get("values"), float(carry))
                row["values_carried"] = len(values)
            rows.append(row)
            sched.after(rows)
            back = keep.after(rnd, row, members, values)
            if back is not None:
                for m, snap in zip(members, back[0]):
                    m.update(snap)
                values = back[1]
            conv.holds(rows)
            if o is not None:
                o.mkdir(parents=True, exist_ok=True)
                with open(o / "generations.jsonl", "a") as f:
                    f.write(json.dumps(row, default=_jsonable) + "\n")
            if self.verbose:
                print(json.dumps({kk: row.get(kk) for kk in ("stage", "round", "members", "per_robot_per_min",
                                                             "call_interval_s", "kept_social", "bad_share")}), flush=True)
            end = self._end(st, rows, rnd, queue, groups, t0, sim, gate, conv)
            if end is not None:
                break
        end = end or "max_rounds"
        for i, m in enumerate(members):
            m.setdefault("origin", f"{name}:{i}")
        rec = {"stage": name, "index": k, "agents": st["agents"], "rounds": len(rows), "end": end,
               "wall_s": round(time.perf_counter() - t0, 2), "sim_s": sim, "members": members, "rules": rules,
               "last": rows[-1] if rows else None, **self._totals(rows, sim, time.perf_counter() - t0), **sched.summary(),
               **gate.summary(rows, end), **_rounds_record(st), **keep.summary(), **conv.summary(rows),
               **({"worlds": worlds} if worlds > 1 else {})}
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

    def _end(self, st: dict, rows: list, rnd: int, queue: int, groups: list, t0: float, sim: float, gate,
             conv=None) -> str | None:
        """Why the stage ends after this round, or None: its until conditions (and the gate, when set) hold, it
        converged (converge.end), or a cap is reached (max_wall_s, max_sim_s)."""
        if conv is not None and conv.on and conv.end and rnd + 1 >= int(st.get("min_rounds", 1)) and not queue \
                and conv.first is not None:
            return "converged"
        if (gate.on or groups) and rnd + 1 >= int(st.get("min_rounds", 1)) and not queue and gate.holds(rows) and \
                (not groups or any(group_holds(g, rows, self._ref) for g in groups)):
            return "until" if groups or not gate.on else "gate"
        if st.get("max_wall_s") is not None and time.perf_counter() - t0 >= st["max_wall_s"]:
            return "max_wall_s"
        if st.get("max_sim_s") is not None and sim >= st["max_sim_s"]:
            return "max_sim_s"
        return None

    def _gate(self, k: int) -> "Gate":
        """Stage k's gate, its references taken from the records of the stages before it."""
        return Gate(self.spec["stages"][k], self.names[:k], self.done)

    def _server_rps(self, st: dict):
        """A measured throughput of one server (req/s) for the speed numbers: the stage's or the file's server_rps."""
        v = st.get("server_rps", self.spec.get("server_rps"))
        return None if v is None else float(v)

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
        from murmind.speed import combine

        speed = combine([r.get("speed") for r in rows])
        return {**({"speed": speed} if speed else {}),
                "calls_per_min": mean("calls_per_min"), "call_interval_s": mean("call_interval_s"),
                "loop_call_share": mean("loop_call_share"), "loop_cycles": mean("loop_cycles"),
                "realtime_factor": round(sim / wall, 3) if wall > 0 else None, "bad_share": last.get("bad_share"),
                "score": (last.get("score") or {}).get("mean"),
                "effective_genotypes": (last.get("diversity") or {}).get("effective_genotypes")}

    def run(self) -> dict:
        t0 = time.perf_counter()
        stopped = None
        try:
            for k in range(len(self.spec["stages"])):
                rec = self.run_stage(k)
                st = self.spec["stages"][k]
                if rec.get("gate") is not None and not rec["gate"]["reached"] and st.get("on_gate_fail", "stop") == "stop" \
                        and k + 1 < len(self.spec["stages"]):
                    stopped = {"after": rec["stage"], "reason": "gate_not_reached"}
                    break
        finally:
            from murmind.scenario import _close_backends

            _close_backends(self.backends)
        summary = {"stages": [{kk: v for kk, v in r.items() if kk not in ("members", "rules")}
                              for r in self.done.values()], "wall_s": round(time.perf_counter() - t0, 2),
                   **({"stopped": stopped} if stopped else {})}
        if self.out is not None:
            self.out.mkdir(parents=True, exist_ok=True)
            (self.out / "stages.json").write_text(json.dumps(summary, indent=1, default=_jsonable))
        return summary


def _rounds(st: dict, first: int | None) -> int:
    """A stage's `rounds`: a number, {per_robots: a, min, max} (round(a * agents)) or {log2: b, min, max}
    (min + b * log2(agents / agents of the first group stage)), clamped to [min, max]."""
    v, name = st["rounds"], st.get("name")
    if isinstance(v, dict):
        if set(v) - {"per_robots", "log2", "min", "max"} or ("per_robots" in v) == ("log2" in v):
            raise StageError(f"stage {name}: rounds is a number, {{per_robots, min, max}} or {{log2, min, max}}")
        lo, hi = int(v.get("min", 1)), v.get("max")
        n = st["agents"]
        if "per_robots" in v:
            x = round(float(v["per_robots"]) * n)
        else:
            x = lo + round(float(v["log2"]) * float(np.log2(n / (first or n))))
        v = max(lo, x if hi is None else min(int(hi), x))
    if isinstance(v, bool) or not isinstance(v, int) or v < 1:
        raise StageError(f"stage {name}: rounds is a positive integer")
    return v


def _rounds_record(st: dict) -> dict:
    """A stage record's rounds_set (the resolved `rounds`) and rounds_rule (the scaling rule it came from)."""
    if st.get("rounds") is None:
        return {}
    return {"rounds_set": st["rounds"], **({"rounds_rule": st["rounds_rule"]} if "rounds_rule" in st else {})}


def _apply_defaults(spec: dict) -> None:
    """The file's `defaults: {group: {...}, isolated: {...}}`: stage keys for every group (not isolated) or isolated
    stage that does not set them itself; a `gate` merges key by key, the stage's own keys winning."""
    d = spec.get("defaults")
    if d is None:
        return
    if not isinstance(d, dict) or set(d) - {"group", "isolated"}:
        raise StageError("defaults has the keys group and isolated (stage keys for those stages)")
    for s in spec["stages"]:
        for key, v in (d.get("isolated" if s.get("isolated") else "group") or {}).items():
            if key == "gate" and isinstance(v, dict) and isinstance(s.get("gate"), dict):
                s["gate"] = {**copy.deepcopy(v), **s["gate"]}
            elif key not in s:
                s[key] = copy.deepcopy(v)


def _schedule(st: dict):
    """A stage's loop_time_schedule as (steps, key, tol), or None; a list is the steps."""
    v = st.get("loop_time_schedule")
    if v is None:
        return None
    d = {"steps": v} if isinstance(v, list) else dict(v)
    steps = d.get("steps")
    if not isinstance(steps, list) or not steps or any(isinstance(x, bool) or not isinstance(x, (int, float)) or x <= 0
                                                       for x in steps):
        raise StageError(f"stage {st.get('name')}: loop_time_schedule.steps must be positive seconds, e.g. [30, 60, 120]")
    if any(b < a for a, b in zip(steps, steps[1:])):
        raise StageError(f"stage {st.get('name')}: loop_time_schedule.steps must not decrease")
    if st.get("max_loop_time") is not None and steps[-1] > st["max_loop_time"]:
        raise StageError(f"stage {st.get('name')}: loop_time_schedule goes above the stage's max_loop_time")
    unknown = set(d) - {"steps", "key", "tol"}
    if unknown:
        raise StageError(f"stage {st.get('name')}: loop_time_schedule takes steps, key, tol, not {sorted(unknown)}")
    return [float(x) for x in steps], str(d.get("key", "score.mean")), float(d.get("tol", 0.0))


def _speed(row: dict):
    """A round's speed: simulated seconds per wall second (realtime_factor, else sim_s over wall_t1 - wall_t0)."""
    v = row.get("realtime_factor")
    if v is not None:
        return v
    w = (row.get("wall_t1") or 0.0) - (row.get("wall_t0") or 0.0)
    return round(row["sim_s"] / w, 3) if row.get("sim_s") is not None and w > 0 else None


GATE_CAPS = ("max_rounds", "min_rounds", "max_wall_s", "max_sim_s", "on_gate_fail")


class Gate:
    """A stage's gate: floors that must all hold in the same round before the stage ends (and the next one starts).

        gate: {score_floor: previous_stage, score_tol: 0.05,              # score.mean
               target_call_interval_s: previous_stage, call_interval_tol: 0,   # simulated seconds per model call
               speed_floor: previous_stage, speed_tol: 0.1,               # realtime_factor (simulated / wall seconds)
               max_rounds: 5, on_gate_fail: stop}

    A floor is a number, first_round (this stage's first round), previous_stage (the previous stage's final round) or
    an earlier stage's name (its final round); none or absent is off. A round holds a floor when its value is at least
    reference - tol * |reference|. target_call_interval_s and score_floor may also be stage keys; the gate's keys win.
    With a gate the stage runs rounds until every floor (and its until conditions, if any) hold; ended by a cap first,
    its record has status gate_not_reached and the later stages do not run (on_gate_fail: stop | continue)."""

    FLOORS = (("score", "score_floor", "score_tol", "score.mean"),
              ("call_interval", "target_call_interval_s", "call_interval_tol", "call_interval_s"),
              ("speed", "speed_floor", "speed_tol", "realtime_factor"))

    def __init__(self, st: dict, earlier: list | None = None, done: dict | None = None):
        name = st.get("name")
        g = st.get("gate") or {}
        if not isinstance(g, dict):
            raise StageError(f"stage {name}: gate is a mapping of floors and caps")
        spec = {**{k: st[k] for k in ("score_floor", "target_call_interval_s") if k in st}, **g}
        known = {k for f in self.FLOORS for k in f[1:3]} | set(GATE_CAPS)
        if set(spec) - known:
            raise StageError(f"stage {name}: gate keys are {sorted(known)}, not {sorted(set(spec) - known)}")
        self.done = done if done is not None else {}
        self.prev = earlier[-1] if earlier else None
        self.floors = []
        for kind, key, tkey, measured in self.FLOORS:
            v, tol = spec.get(key), spec.get(tkey, 0.0)
            if v is None or v == "none":
                continue
            if isinstance(v, bool) or not isinstance(v, (int, float, str)) or \
                    (not isinstance(v, str) and kind != "score" and v <= 0):
                raise StageError(f"stage {name}: {key} is none, first_round, previous_stage, a stage name or a "
                                 f"{'number' if kind == 'score' else 'positive number'}")
            if isinstance(v, str) and v != "first_round" and earlier is not None and \
                    (v not in earlier if v != "previous_stage" else not earlier):
                raise StageError(f"stage {name}: {key} {v!r} needs an earlier stage")
            if isinstance(tol, bool) or not isinstance(tol, (int, float)) or tol < 0:
                raise StageError(f"stage {name}: {tkey} is a fraction >= 0")
            self.floors.append({"floor": kind, "key": key, "spec": v, "tol": float(tol), "measure": measured})
        self.on = bool(self.floors)
        mr = spec.get("min_rounds", st.get("min_rounds", 1))
        if isinstance(mr, bool) or not isinstance(mr, int) or mr < 1:
            raise StageError(f"stage {name}: min_rounds is a positive integer")
        self.min_rounds = mr
        if spec.get("on_gate_fail", st.get("on_gate_fail", "stop")) not in ("stop", "continue"):
            raise StageError(f"stage {name}: on_gate_fail is stop or continue")

    @staticmethod
    def _measure(f: dict, row: dict | None):
        if row is None:
            return None
        return _speed(row) if f["floor"] == "speed" else _value(row, f["measure"])

    def _reference(self, f: dict, rows: list):
        v = f["spec"]
        if not isinstance(v, str):
            return float(v)
        if v == "first_round":
            return self._measure(f, rows[0]) if rows else None
        stage = self.prev if v == "previous_stage" else v
        if stage not in self.done:
            raise StageError(f"a gate refers to stage {stage!r}, which has not run")
        return self._measure(f, self.done[stage].get("last"))

    def _threshold(self, f: dict, rows: list):
        ref = self._reference(f, rows)
        return ref, None if ref is None else ref - f["tol"] * abs(ref)

    def _held(self, f: dict, rows: list, row: dict) -> bool:
        _, t = self._threshold(f, rows)
        x = self._measure(f, row)
        return x is not None and (t is None or x >= t)

    def holds(self, rows: list) -> bool:
        return not self.on or all(self._held(f, rows, rows[-1]) for f in self.floors)

    def summary(self, rows: list, end: str | None) -> dict:
        if not self.on:
            return {}
        floors = []
        for f in self.floors:
            ref, t = self._threshold(f, rows) if rows else (None, None)
            floors.append({"floor": f["floor"], "key": f["key"], "spec": f["spec"], "tol": f["tol"], "reference": ref,
                           "threshold": t, "values": [self._measure(f, r) for r in rows],
                           "held": [self._held(f, rows, r) for r in rows]})
        each = [all(x["held"][i] for x in floors) for i in range(len(rows))]
        reached = len(rows) >= self.min_rounds and bool(rows) and each[-1]
        ci = next((x for x in floors if x["floor"] == "call_interval"), None)
        sf = next((x["spec"] for x in floors if x["floor"] == "score"), "none")
        return {"gate": {"target_call_interval_s": ci["threshold"] if ci else None, "score_floor": sf,
                         "reached": reached, "rounds": len(rows), "min_rounds": self.min_rounds,
                         "ended_by": "gate" if end in ("gate", "until") else "cap", "floors": floors, "held": each,
                         "call_interval_s": rows[-1].get("call_interval_s") if rows else None,
                         "status": "gate_reached" if reached else "gate_not_reached"}}


def _scheduled(st: dict, rnd: int) -> dict:
    """The values of a stage's `schedules` in round rnd: {name: {start, factor, min, max}} (start * factor ** rnd,
    clamped), {name: {start, end}} (linear from start in the first round to end in round max_rounds - 1) or
    {name: [v0, v1, ...]} (one per round, the last one after them)."""
    out = {}
    for name, v in (st.get("schedules") or {}).items():
        if isinstance(v, list):
            x = v[min(rnd, len(v) - 1)]
        elif "factor" in v:
            x = float(v["start"]) * float(v["factor"]) ** rnd
            x = max(float(v.get("min", -np.inf)), min(float(v.get("max", np.inf)), x))
        else:
            n = int(st.get("max_rounds", 10))
            x = float(v["start"]) + (float(v["end"]) - float(v["start"])) * (rnd / (n - 1) if n > 1 else 0.0)
        out[name] = round(float(x), 6)
    return out


def _check_schedules(st: dict) -> None:
    name = st.get("name")
    sch = st.get("schedules")
    if sch is None:
        return
    if not isinstance(sch, dict):
        raise StageError(f"stage {name}: schedules maps option names to schedules")
    for k, v in sch.items():
        ok = (isinstance(v, list) and v and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v)) or \
            (isinstance(v, dict) and "start" in v and (("factor" in v and set(v) <= {"start", "factor", "min", "max"})
                                                       or (set(v) == {"start", "end"})))
        if not ok:
            raise StageError(f"stage {name}: schedules.{k} is [v0, v1, ...], {{start, factor, min, max}} or {{start, end}}")


class KeepBest:
    """A stage's keep_best: {metric: score | call_interval_s | both, tol}. After each round the members' libraries are
    kept when the round is not worse than the best round so far by more than tol (relative, per metric); otherwise the
    next round starts from the libraries of the last kept round. Each round row records keep_best."""

    KEYS = {"score": ("score.mean",), "call_interval_s": ("call_interval_s",), "both": ("score.mean", "call_interval_s")}

    def __init__(self, st: dict):
        d = st.get("keep_best")
        self.on = d is not None and d is not False
        if not self.on:
            return
        d = {} if d is True else dict(d)
        if set(d) - {"metric", "tol"} or d.get("metric", "score") not in self.KEYS or \
                not isinstance(d.get("tol", 0.0), (int, float)) or d.get("tol", 0.0) < 0:
            raise StageError(f"stage {st.get('name')}: keep_best is {{metric: score | call_interval_s | both, tol}}")
        self.keys, self.tol = self.KEYS[d.get("metric", "score")], float(d.get("tol", 0.0))
        self.best: dict = {}  # metric -> best value so far
        self.kept = None  # (round, snapshot of the members, carried values)
        self.restored = 0

    def after(self, rnd: int, row: dict, members: list, values) -> tuple[list, object] | None:
        """Note round rnd; returns (members, values) to start the next round from when it was worse, else None."""
        if not self.on:
            return None
        got = {k: _value(row, k) for k in self.keys}
        worse = [k for k in self.keys if got[k] is not None and k in self.best
                 and got[k] < self.best[k] - self.tol * abs(self.best[k])]
        if worse and self.kept is not None:
            self.restored += 1
            row["keep_best"] = {"kept": False, "worse": worse, "restored_from": self.kept[0]}
            return copy.deepcopy(self.kept[1]), copy.deepcopy(self.kept[2])
        for k, v in got.items():
            if v is not None:
                self.best[k] = v if k not in self.best else max(self.best[k], v)
        self.kept = (rnd, copy.deepcopy([{k: m.get(k) for k in ("library", "alleles")} for m in members]),
                     copy.deepcopy(values))
        row["keep_best"] = {"kept": True}
        return None

    def summary(self) -> dict:
        return {"keep_best": {"restored": self.restored, "kept_round": self.kept[0] if self.kept else None,
                              "best": dict(self.best)}} if self.on else {}


class Converge:
    """A stage's converge: {k: 3, cv: 0.1, keys: [calls_per_min, score.mean], end: false}. A key converged when the
    coefficient of variation (std / |mean|) of its last k rounds is below cv; the stage record has converge with each
    key's cv and the first round at which all keys converged; end: true ends the stage there."""

    def __init__(self, st: dict):
        d = st.get("converge")
        self.on = d is not None
        if not self.on:
            return
        d = dict(d)
        if set(d) - {"k", "cv", "keys", "end"} or not isinstance(d.get("k", 3), int) or d.get("k", 3) < 2:
            raise StageError(f"stage {st.get('name')}: converge is {{k >= 2, cv, keys, end}}")
        self.k, self.cv = int(d.get("k", 3)), float(d.get("cv", 0.1))
        self.keys, self.end = list(d.get("keys", ["calls_per_min", "score.mean"])), bool(d.get("end", False))
        self.first = None

    def _cv(self, rows: list, key: str):
        v = [_value(r, key) for r in rows[-self.k:]]
        if len(v) < self.k or any(x is None for x in v):
            return None
        m = float(np.mean(v))
        return float(np.std(v)) / abs(m) if m else (0.0 if not np.std(v) else None)

    def holds(self, rows: list) -> bool:
        if not self.on:
            return False
        ok = all((c := self._cv(rows, key)) is not None and c < self.cv for key in self.keys)
        if ok and self.first is None:
            self.first = len(rows) - 1
        return ok

    def summary(self, rows: list) -> dict:
        if not self.on:
            return {}
        cvs = {key: self._cv(rows, key) for key in self.keys}
        return {"converge": {"k": self.k, "cv": self.cv, "end": self.end,
                             "keys": {key: {"cv": None if c is None else round(c, 4),
                                            "converged": c is not None and c < self.cv} for key, c in cvs.items()},
                             "converged": all(c is not None and c < self.cv for c in cvs.values()),
                             "first_round": self.first}}


def _with_schedule(opts: dict, plan: dict) -> dict:
    """The runner options of a round with its scheduled values: an option the runner has is replaced, any other
    is appended to its args as --name-with-dashes value (the last flag of a command line wins)."""
    if not plan:
        return opts
    out = {**opts, "args": list(opts.get("args") or [])}
    for name, v in plan.items():
        if name in out and name != "args":
            out[name] = v
        else:
            out["args"] += [f"--{name.replace('_', '-')}", v]
    return out


def _carry(values: dict | None, factor: float) -> dict:
    """Carried skill values (a runner's {skill: tally}) for the next round: every number multiplied by factor."""
    return {s: {k: (v * factor if isinstance(v, (int, float)) and not isinstance(v, bool) else v) for k, v in t.items()}
            for s, t in (values or {}).items()}


class LoopSchedule:
    """A stage's loop_time_schedule: the run-time cap of loops (skillkit.LOOP_TIME_CAP) starts at the first step and
    moves to the next step after a round whose `key` (default score.mean) is not below the round before by more than
    tol (relative); otherwise it stays. Each round row records the cap it ran with (loop_time_cap)."""

    def __init__(self, st: dict):
        sc = _schedule(st)
        self.on = sc is not None
        self.steps, self.key, self.tol = sc if sc is not None else ([], "", 0.0)
        self.i, self.caps = 0, []

    @property
    def cap(self) -> float:
        return self.steps[self.i]

    def record(self) -> dict:
        return {"loop_time_cap": self.cap} if self.on else {}

    def after(self, rows: list) -> None:
        if not self.on:
            return
        self.caps.append(self.cap)
        vals = [_value(r, self.key) for r in rows]
        now, before = vals[-1], (vals[-2] if len(vals) > 1 else None)
        raise_ = now is not None and (before is None or now >= before - self.tol * abs(before))
        rows[-1]["loop_time_raised"] = bool(raise_ and self.i + 1 < len(self.steps))
        if raise_:
            self.i = min(self.i + 1, len(self.steps) - 1)

    def summary(self) -> dict:
        return {"loop_time_caps": self.caps, "loop_time_cap": self.cap} if self.on else {}


def _jsonable(o):
    if isinstance(o, (np.integer, np.floating)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, set):
        return sorted(o)
    return str(o)


def _refs(kind: str, d: dict) -> list:
    """The skill names a record's definition runs (blocks and their alternatives, a preset's base, a playbook's uses)."""
    if kind == "composite":
        return [o["skill"] for st in d.get("steps", []) for o in [st] + list(st.get("alts") or [])]
    return [d.get("base")] if kind == "preset" else list(d.get("uses", []))


def _renamed(kind: str, d: dict, names: dict) -> dict:
    d = copy.deepcopy(d)
    if kind == "composite":
        for st in d.get("steps", []):
            for o in [st] + list(st.get("alts") or []):
                o["skill"] = names.get(o["skill"], o["skill"])
    elif kind == "preset":
        d["base"] = names.get(d.get("base"), d.get("base"))
    elif "uses" in d:
        d["uses"] = [names.get(x, x) for x in d["uses"]]
    return d


def merge_records(pool: dict, records: list[dict], tag: str = "w") -> dict:
    """Merge skill records made apart (e.g. in worlds run side by side, each with its own registry) into `pool` and the
    registry: records in dependency order {name, kind, description, definition}. A record whose definition (its
    references renamed) is that of a pool skill takes that skill's name; a new definition under a name the pool holds
    gets the first free name <name>_<tag><k>. Returns {name in the records: name in the pool}."""
    def key(kind, d):
        return json.dumps([kind, d], sort_keys=True, default=str)

    have = {key(r["kind"], r["definition"]): n for n, r in pool.items() if "definition" in r and "kind" in r}
    names: dict = {}
    for r in records:
        d = _renamed(r["kind"], r["definition"], names)
        k = key(r["kind"], d)
        if k in have:
            names[r["name"]] = have[k]
            continue
        name, i = r["name"], 1
        while name in pool or (name in skillkit.REGISTRY and not _same(name, k, key)):
            name, i = f"{r['name']}_{tag}{i}", i + 1
        rec = {**r, "name": name, "definition": d}
        if name not in skillkit.REGISTRY:
            skillkit.from_dict({"kind": r["kind"], "name": name, "description": r.get("description", ""), **d})
        pool[name] = rec
        have[k] = name
        names[r["name"]] = name
    return names


def _same(name: str, k: str, key) -> bool:
    """A registered skill outside the pool has this definition (key k)."""
    try:
        r = skillkit.to_dict(name)
        if r["kind"] == "composite":
            d = {"steps": r["steps"], "params": r["params"], **({"loop": r["loop"]} if r.get("loop") is not None else {})}
        elif r["kind"] == "preset":
            d = {"base": r["base"], "values": r["values"]}
        else:
            return False
        return key(r["kind"], d) == k
    except Exception:  # noqa: BLE001  (a base skill or a playbook)
        return False


def _call(spec: dict, base: Path):
    from murmind.scenario import _import

    target = spec.get("call")
    if not isinstance(target, str) or ":" not in target:
        raise StageError("finetune: give call: 'module:fn' (or 'file.py:fn')")
    return _import(target, "finetune.call", base)


# ---- one timeline of a staged run -------------------------------------------------------------------------------
TIMELINE_KEYS = ("stage", "stage_index", "round", "world", "window", "wall_start", "wall_end", "wall_s", "sim_start",
                 "sim_end", "sim_s", "speed", "robots", "calls", "requests_per_s", "seconds_per_call", "latency_p50",
                 "latency_p90", "model_wait_share", "limit", "joins", "per_robot_per_min")


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in open(path) if x.strip()] if path.exists() else []


def timeline(out: str | Path) -> dict:
    """One timeline of a `murmind stages` run in `out`: every window of every round of every stage in wall-clock order
    (a round run by a runner that writes window records with wall_t0 / wall_t1, e.g. continuous.py; otherwise one
    row per round), with wall seconds since the run started (wall_start, wall_end: one clock across stages and
    rounds), simulated seconds counted on across rounds (sim_start, sim_end; worlds run side by side share them),
    speed (simulated seconds per wall second), robots, calls (model requests), requests_per_s, latency p50 / p90,
    and the joins. Returns {"windows": [...], "joins": [...], "stages": [{stage, stage_index, wall_start, wall_end}]}."""
    out = Path(out)
    dirs = sorted((d for d in out.iterdir() if d.is_dir() and d.name.split("_", 1)[0].isdigit()),
                  key=lambda d: int(d.name.split("_", 1)[0]))
    wins, joins, sim0 = [], [], 0.0
    for d in dirs:
        k, name = int(d.name.split("_", 1)[0]), d.name.split("_", 1)[1]
        for r in _jsonl(d / "generations.jsonl"):
            rnd = r.get("round", r.get("generation"))
            rdir = d / f"r{int(rnd):03d}" if rnd is not None else None
            parts = sorted(rdir.glob("w*/generations.jsonl")) if rdir is not None and rdir.exists() else []
            if rdir is not None and (rdir / "generations.jsonl").exists():
                parts = [rdir / "generations.jsonl"]
            rows = [(p, x) for p in parts for x in _jsonl(p) if x.get("wall_t0") is not None]
            dur = float(r.get("sim_s") or 0.0)
            if rows:
                for p, x in rows:
                    sp = x.get("speed") or {}
                    t1 = float(x.get("t", 0.0))
                    t0 = float(x.get("t0", t1 - float(sp.get("realtime_factor") or 0.0) * float(sp.get("wall_s") or 0.0)))
                    wins.append({"stage": name, "stage_index": k, "round": rnd, "world": x.get("world"),
                                 "window": x.get("window"), "abs0": x["wall_t0"], "abs1": x["wall_t1"],
                                 "sim_start": sim0 + t0, "sim_end": sim0 + t1, "sim_s": t1 - t0,
                                 "robots": x.get("population"), "calls": sp.get("requests", x.get("decisions")),
                                 "requests_per_s": sp.get("requests_per_s"), "seconds_per_call": x.get("call_interval_s"),
                                 "latency_p50": sp.get("latency_p50"), "latency_p90": sp.get("latency_p90"),
                                 "model_wait_share": sp.get("model_wait_share"), "limit": sp.get("limit"),
                                 "joins": len(x.get("joins") or []), "per_robot_per_min": x.get("per_robot_per_min")})
                    for j in x.get("joins") or []:
                        joins.append({"stage": name, "stage_index": k, "round": rnd, "world": x.get("world"),
                                      "robot": j.get("robot"), "sim": sim0 + float(j["t"]), "abs": j.get("wall")})
            elif r.get("wall_t0") is not None:
                sp = r.get("speed") or {}
                wins.append({"stage": name, "stage_index": k, "round": rnd, "world": None, "window": None,
                             "abs0": r["wall_t0"], "abs1": r["wall_t1"], "sim_start": sim0, "sim_end": sim0 + dur,
                             "sim_s": dur, "robots": r.get("members"), "calls": sp.get("requests", r.get("decisions")),
                             "requests_per_s": sp.get("requests_per_s"), "seconds_per_call": r.get("call_interval_s"),
                             "latency_p50": sp.get("latency_p50"), "latency_p90": sp.get("latency_p90"),
                             "model_wait_share": sp.get("model_wait_share"), "limit": sp.get("limit"),
                             "joins": len(r.get("join_times") or []), "per_robot_per_min": r.get("per_robot_per_min")})
                for t in r.get("join_times") or []:
                    joins.append({"stage": name, "stage_index": k, "round": rnd, "world": None, "robot": None,
                                  "sim": sim0 + float(t), "abs": None})
            sim0 += dur
    if not wins:
        return {"windows": [], "joins": [], "stages": []}
    start = min(w["abs0"] for w in wins)
    for w in wins:
        w["wall_start"], w["wall_end"] = round(w.pop("abs0") - start, 3), round(w.pop("abs1") - start, 3)
        w["wall_s"] = round(w["wall_end"] - w["wall_start"], 3)
        w["speed"] = round(w["sim_s"] / w["wall_s"], 3) if w["wall_s"] > 0 else None
        w["sim_start"], w["sim_end"], w["sim_s"] = round(w["sim_start"], 3), round(w["sim_end"], 3), round(w["sim_s"], 3)
    for j in joins:
        a = j.pop("abs")
        j["wall"] = round(a - start, 3) if a is not None else None
        j["sim"] = round(j["sim"], 3)
    wins.sort(key=lambda w: (w["wall_start"], w["stage_index"], w["world"] or 0))
    stages = []
    for w in wins:
        if not stages or stages[-1]["stage_index"] != w["stage_index"]:
            stages.append({"stage": w["stage"], "stage_index": w["stage_index"], "wall_start": w["wall_start"],
                           "sim_start": w["sim_start"]})
        stages[-1]["wall_end"], stages[-1]["sim_end"] = w["wall_end"], w["sim_end"]
    return {"windows": [{k: w.get(k) for k in TIMELINE_KEYS} for w in wins], "joins": joins, "stages": stages}


def write_timeline(out: str | Path, csv_path: str | Path | None = None, json_path: str | Path | None = None) -> dict:
    """timeline(out) as JSON (default <out>/timeline.json) and its windows as CSV (default <out>/timeline.csv)."""
    import csv

    tl = timeline(out)
    out = Path(out)
    Path(json_path or out / "timeline.json").write_text(json.dumps(tl, indent=1))
    with open(csv_path or out / "timeline.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(TIMELINE_KEYS))
        wr.writeheader()
        wr.writerows(tl["windows"])
    return tl


def main(argv=None) -> int:
    import argparse
    import sys

    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "timeline":
        tp = argparse.ArgumentParser(prog="murmind stages timeline",
                                     description="one timeline (CSV and JSON) of the windows of a staged run")
        tp.add_argument("out", help="the --out directory of a murmind stages run")
        tp.add_argument("--csv", default=None, help="default <out>/timeline.csv")
        tp.add_argument("--json", default=None, help="default <out>/timeline.json")
        t = tp.parse_args(argv[1:])
        tl = write_timeline(t.out, t.csv, t.json)
        print(json.dumps({"windows": len(tl["windows"]), "joins": len(tl["joins"]), "stages": tl["stages"]}))
        return 0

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
