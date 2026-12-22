"""Evidence for skill summarization: what was tried, where, and how it went.

Two kinds of experience are read into one `Evidence` set:

- decision logs (murmind.records.DecisionLog): every skill execution with its arguments, the
  registered skill and parameters that ran, duration, end status and local metric change, joined
  to the local observation it was decided from; per agent, the order in which skills were run;
- trait snapshots of an evolving population (the .npz files of examples/evolution, or a live
  Lifecycle): the parameter sets of a skill that survived selection in an environment.

Decision counts (decisions, invalid answers, messages sent) and, when playbooks were offered,
per playbook how often it was offered, shown in full and asked for (read_skill) are kept too, so
that effects can be attributed to the playbooks that were in the model input.

Each source carries a scene descriptor: the environment parameters of the run (a "meta" line of
the log, or given by the caller). Observations are reduced to short situation summaries by a
replaceable function; nothing global is added to them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

SUCCESS = {"done": True, "failed": False}


def default_success(outcome: dict) -> bool | None:
    """done -> success, failed -> failure; timeout, replaced, died, unfinished -> undecided (None)."""
    return SUCCESS.get(outcome.get("status"))


def default_situation(decision: dict) -> dict:
    """A short summary of the local situation a decision was made in (from its logged observation)."""
    o = decision.get("obs") or {}
    nb = o.get("neighbors") or []
    s = {"event": (decision.get("event") or {}).get("kind"), "neighbors": len(nb)}
    if nb:
        s["nearest_m"] = round(min(n["distance"] for n in nb), 2)
    me = o.get("self") or {}
    if me:
        s["skill"], s["status"] = me.get("skill"), me.get("status")
    if o.get("inbox"):
        s["inbox"] = len(o["inbox"])
    if o.get("memory"):
        s["memory"] = sorted(o["memory"])
    if o.get("sensors"):
        s["sensors"] = sorted(o["sensors"])
    return s


@dataclass
class Usage:
    """How one skill (as models called it, or a composite) went across the evidence."""

    skill: str
    runs: str | None = None  # the registered skill that ran
    composite: bool = False
    status: dict = field(default_factory=dict)  # status -> count
    success: list = field(default_factory=list)  # True / False / None per call
    durations: list = field(default_factory=list)
    deltas: list = field(default_factory=list)
    args: list = field(default_factory=list)
    params: list = field(default_factory=list)
    situations: list = field(default_factory=list)

    @property
    def calls(self) -> int:
        return len(self.success)

    @property
    def success_rate(self) -> float | None:
        decided = [s for s in self.success if s is not None]
        return sum(decided) / len(decided) if decided else None

    def mean_delta(self) -> dict:
        keys = sorted({k for d in self.deltas for k in d})
        return {k: round(float(np.mean([d[k] for d in self.deltas if k in d])), 4) for k in keys}

    def summary(self, examples: int = 3) -> dict:
        d = {"skill": self.skill, "runs": self.runs, "composite": self.composite, "calls": self.calls,
             "status": self.status, "success_rate": None if self.success_rate is None else round(self.success_rate, 3),
             "mean_duration_s": round(float(np.mean(self.durations)), 2) if self.durations else None,
             "mean_delta": self.mean_delta()}
        if examples:
            ok = [k for k, s in enumerate(self.success) if s]
            d["examples"] = [{"args": self.args[k], "situation": self.situations[k]} for k in ok[:examples]]
        return d


@dataclass
class Step:
    """One skill execution in an agent's history."""

    skill: str
    args: dict
    status: str
    success: bool | None
    duration: float
    delta: dict
    composite: str | None
    decision: int
    t0: float
    situation: dict | None = None
    call: int | None = None  # for a step of a composite: the index of the composite call in its decision
    composite_args: dict | None = None  # and that call's arguments, as the model gave them


@dataclass
class Trace:
    """One agent's skill executions in time order (from one log)."""

    agent: int
    source: str
    steps: list[Step] = field(default_factory=list)


@dataclass
class GenomeSet:
    """Parameter sets of one skill held by a population (e.g. traits that survived selection).
    Columns follow the skill's parameter order; `names` are the labels the source used."""

    skill: str
    params: np.ndarray
    names: list[str]
    source: str
    scene: dict = field(default_factory=dict)
    weights: np.ndarray | None = None
    info: dict = field(default_factory=dict)


@dataclass
class Evidence:
    usage: dict[str, Usage] = field(default_factory=dict)
    traces: list[Trace] = field(default_factory=list)
    genomes: list[GenomeSet] = field(default_factory=list)
    scene: dict = field(default_factory=dict)  # the scene the evidence comes from (merged sources: common keys)
    sources: list[str] = field(default_factory=list)
    models: list[dict] = field(default_factory=list)  # models that made the decisions
    decisions: dict = field(default_factory=dict)  # counts: decisions, invalid, messages, read_requests
    playbooks: dict = field(default_factory=dict)  # name -> {"offered", "shown", "read"} (decisions)

    def merge(self, other: Evidence) -> Evidence:
        out = Evidence(dict(self.usage), self.traces + other.traces, self.genomes + other.genomes,
                       _common(self.scene, other.scene) if self.sources else dict(other.scene),
                       self.sources + other.sources, self.models + other.models, _add(self.decisions, other.decisions),
                       {k: _add(self.playbooks.get(k, {}), other.playbooks.get(k, {})) for k in {**self.playbooks, **other.playbooks}})
        for k, u in other.usage.items():
            if k in out.usage:
                a = out.usage[k]
                m = Usage(k, a.runs or u.runs, a.composite or u.composite, {s: a.status.get(s, 0) + u.status.get(s, 0)
                                                                          for s in {**a.status, **u.status}})
                for f in ("success", "durations", "deltas", "args", "params", "situations"):
                    setattr(m, f, getattr(a, f) + getattr(u, f))
                out.usage[k] = m
            else:
                out.usage[k] = u
        return out

    def to_dict(self) -> dict:
        """Everything in this evidence, as plain values and numpy arrays (for checkpoints; from_dict reads it)."""
        from dataclasses import asdict

        return {"usage": {k: asdict(u) for k, u in self.usage.items()},
                "traces": [{"agent": t.agent, "source": t.source, "steps": [asdict(s) for s in t.steps]} for t in self.traces],
                "genomes": [dict(g.__dict__) for g in self.genomes], "scene": self.scene, "sources": self.sources,
                "models": self.models, "decisions": self.decisions, "playbooks": self.playbooks}

    @staticmethod
    def from_dict(d: dict) -> Evidence:
        return Evidence({k: Usage(**u) for k, u in d["usage"].items()},
                        [Trace(t["agent"], t["source"], [Step(**s) for s in t["steps"]]) for t in d["traces"]],
                        [GenomeSet(**g) for g in d["genomes"]], d["scene"], d["sources"], d["models"], d["decisions"],
                        d["playbooks"])

    def summary(self, examples: int = 3) -> dict:
        """A compact, JSON-ready view (what a model-based summarizer is shown)."""
        d = {"scene": self.scene, "sources": self.sources,
             "skills": [u.summary(examples) for u in sorted(self.usage.values(), key=lambda u: -u.calls)]}
        if self.genomes:
            d["populations"] = [_genome_summary(g) for g in self.genomes]
        if self.playbooks:
            d["playbooks"] = self.playbooks
        return d


def _add(a: dict, b: dict) -> dict:
    return {k: a.get(k, 0) + b.get(k, 0) for k in {**a, **b}}


def _common(a: dict, b: dict) -> dict:
    return {k: v for k, v in a.items() if k in b and b[k] == v}


def _genome_summary(g: GenomeSet) -> dict:
    p = np.asarray(g.params, float)
    return {"skill": g.skill, "source": g.source, "scene": g.scene, "size": len(p),
            "mean": dict(zip(g.names, np.round(p.mean(0), 3).tolist())),
            "sd": dict(zip(g.names, np.round(p.std(0), 3).tolist()))}


# ---- readers -----------------------------------------------------------------------------------
def from_log(path: str, scene: dict | None = None, success: Callable[[dict], bool | None] = default_success,
             situation: Callable[[dict], dict] | None = default_situation) -> Evidence:
    """Evidence from a DecisionLog file. The scene is the log's "meta" line updated by `scene`.
    `success(outcome_row)` labels each execution (True, False or None for undecided)."""
    with open(path) as f:
        return from_rows((json.loads(line) for line in f), str(path), scene, success, situation)


def from_rows(rows, source: str = "rows", scene: dict | None = None,
              success: Callable[[dict], bool | None] = default_success,
              situation: Callable[[dict], dict] | None = default_situation, agents=None) -> Evidence:
    """Evidence from decision records in memory (DecisionLog(None).rows, or parsed lines of a log file), as from_log.
    `agents`: only the decisions and outcomes of these agents (e.g. one lineage's own experience)."""
    src = source
    keep = None if agents is None else {int(a) for a in agents}
    meta, decisions, outcomes, models, counts, pbs = {}, {}, [], [], {}, {}
    for r in rows:
        if keep is not None and "agent" in r and r.get("type") in (None, "outcome") and r["agent"] not in keep:
            continue
        t = r.get("type")
        if t is None and "id" in r:
            decisions[r["id"]] = r
            _count(r, counts, pbs)
        elif t == "outcome":
            outcomes.append(r)
        elif t == "meta":
            meta.update({k: v for k, v in r.items() if k != "type"})
        elif t == "model":
            models.append({k: r.get(k) for k in ("controller", "kind", "model", "version", "backend")})
    sc = {**meta.get("scene", {}), **(scene or {})}
    ev = Evidence(scene=sc, sources=[src], models=models, decisions=counts, playbooks=pbs)
    traces: dict[int, Trace] = {}
    comp_runs: dict[tuple, list] = {}
    for o in outcomes:
        if o.get("skill") is None:
            continue
        d = decisions.get(o["id"], {})
        sit = situation(d) if situation is not None else None
        ok = success(o)
        u = ev.usage.setdefault(o["skill"], Usage(o["skill"], o.get("runs")))
        u.status[o["status"]] = u.status.get(o["status"], 0) + 1
        u.success.append(ok)
        u.durations.append(float(o.get("duration", 0.0)))
        u.deltas.append(o.get("delta") or {})
        u.args.append(o.get("args") or {})
        u.params.append(o.get("params"))
        u.situations.append(sit)
        tr = traces.setdefault(o["agent"], Trace(o["agent"], src))
        call, cargs = o.get("call"), None
        if o.get("composite") and call is not None:
            calls = (d.get("decision") or {}).get("skill_calls") or []
            cargs = dict(calls[call].get("args") or {}) if call < len(calls) else None
        tr.steps.append(Step(o["skill"], o.get("args") or {}, o["status"], ok, float(o.get("duration", 0.0)),
                             o.get("delta") or {}, o.get("composite"), o["id"], float(o.get("t0", 0.0)), sit, call, cargs))
        if o.get("composite"):
            comp_runs.setdefault((o["id"], o["agent"], o["composite"]), []).append(o)
    for (rid, _, name), rows in comp_runs.items():  # a composite call succeeds when none of its steps failed
        u = ev.usage.setdefault(name, Usage(name, None, composite=True))
        oks = [success(r) for r in rows]
        ok = False if False in oks else (True if any(oks) else None)
        st = "failed" if ok is False else rows[-1]["status"]
        u.status[st] = u.status.get(st, 0) + 1
        u.success.append(ok)
        u.durations.append(float(sum(r.get("duration", 0.0) for r in rows)))
        delta: dict = {}
        for r in rows:
            for k, v in (r.get("delta") or {}).items():
                delta[k] = round(delta.get(k, 0.0) + v, 4)
        u.deltas.append(delta)
        u.args.append({})
        u.params.append(None)
        u.situations.append(situation(decisions.get(rid, {})) if situation is not None else None)
    for tr in traces.values():
        tr.steps.sort(key=lambda s: s.t0)
    ev.traces = sorted(traces.values(), key=lambda t: t.agent)
    return ev


def _count(r: dict, counts: dict, pbs: dict) -> None:
    dec = r.get("decision") or {}
    read = dec.get("read_skill") or []
    for k, v in (("decisions", 1), ("invalid", 1 if r.get("error") else 0), ("messages", len(dec.get("messages") or [])),
                 ("read_requests", len(read))):
        counts[k] = counts.get(k, 0) + v
    for key, names in (("offered", r.get("playbooks") or []), ("shown", r.get("playbook_text") or []), ("read", read)):
        for n in names:
            c = pbs.setdefault(n, {"offered": 0, "shown": 0, "read": 0})
            c[key] += 1


def from_genomes(path: str, skill: str = "forage", scene: dict | None = None, names: list[str] | None = None) -> Evidence:
    """Evidence from saved traits (.npz with "params" and "names", as examples/evolution writes them).
    Columns are taken in the skill's parameter order."""
    d = np.load(path)
    p = np.asarray(d["params"], np.float32)
    nm = names or ([str(x) for x in d["names"]] if "names" in d else [f"p{k}" for k in range(p.shape[1])])
    info = {k: float(d[k]) for k in ("time",) if k in d}
    if "generation" in d:
        info["generation_mean"] = round(float(np.mean(d["generation"])), 1)
    g = GenomeSet(skill, p, nm, str(path), dict(scene or {}), info=info)
    return Evidence(genomes=[g], scene=dict(scene or {}), sources=[str(path)])


def from_population(world, skill: str = "forage", scene: dict | None = None, names: list[str] | None = None,
                    source: str = "population") -> Evidence:
    """Evidence from the living agents of a world that run `skill` (e.g. during evolution, between rounds)."""
    from murmind import skillkit

    spec = skillkit.get(skill).runs
    k = len(spec.params)
    alive = world.alive.numpy().astype(bool) & (world.skill.numpy() == spec.id)
    p = world.params.numpy().reshape(world.n, -1)[alive, :k]
    g = GenomeSet(spec.name, p, names or list(spec.params), source, dict(scene or {}), info={"time": float(world.time)})
    return Evidence(genomes=[g], scene=dict(scene or {}), sources=[source])


def collect(*sources) -> Evidence:
    """Merge evidence objects and paths (.npz: traits, anything else: a decision log)."""
    ev = Evidence()
    for s in sources:
        if not isinstance(s, Evidence):
            s = from_genomes(s) if Path(str(s)).suffix == ".npz" else from_log(s)
        ev = ev.merge(s)
    return ev
