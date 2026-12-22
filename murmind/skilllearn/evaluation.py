"""Evaluation and admission: does a proposed skill make things better, and where?

An A/B test runs the same episodes, scene and seeds twice: once with the baseline skill set (the
proposal is not registered, so no controller can see it) and once with the proposal added. The
episodes come from a user-provided factory

    make_episode(scene: dict, skills: list[str], seed: int, device: str) -> murmind.bench.Episode

(`from_task` wraps a registered bench Task), and are run by the bench runner (murmind.bench.core.run).
`skills` is the skill set of the arm: the factory decides what it means (which skills a model is
offered, which preset a rule swarm runs). A playbook proposal works the same way: the baseline arm
runs without it (not registered, so nothing offers it) and the other arm with it registered and in
`skills`, with the same prompt otherwise. The user's metric is compared with mean and 95%
confidence interval over the seeds, and an admission rule (replaceable) decides.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from murmind import skillkit
from murmind.bench.core import Episode, Task, _t95, run
from murmind.skilllearn.proposals import SkillProposal

EpisodeFactory = Callable[[dict, list, int, str], Episode]


@dataclass
class Arm:
    name: str
    skills: list
    values: list = field(default_factory=list)

    @property
    def mean(self) -> float:
        return float(np.mean(self.values)) if self.values else float("nan")

    @property
    def ci(self) -> float:
        """95% confidence half-width (Student t); nan with one seed."""
        v = np.asarray(self.values, float)
        return float(_t95(len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float("nan")

    def to_dict(self) -> dict:
        return {"name": self.name, "skills": self.skills, "values": [round(float(x), 4) for x in self.values],
                "mean": round(self.mean, 4), "ci95": None if np.isnan(self.ci) else round(self.ci, 4)}


@dataclass
class ABResult:
    proposal: str
    scene: dict
    metric: str
    higher: bool
    seeds: list
    baseline: Arm
    candidate: Arm
    admitted: bool | None = None
    rule: str = ""

    @property
    def diff(self) -> float:
        """Candidate minus baseline, signed so that positive is better."""
        return (self.candidate.mean - self.baseline.mean) * (1 if self.higher else -1)

    def to_dict(self) -> dict:
        return {"proposal": self.proposal, "scene": self.scene, "metric": self.metric, "higher": self.higher,
                "seeds": self.seeds, "baseline": self.baseline.to_dict(), "candidate": self.candidate.to_dict(),
                "diff": round(self.diff, 4), "admitted": self.admitted, "rule": self.rule}


@dataclass
class BetterThanBaseline:
    """Default admission rule: the candidate is better than the baseline, and either the confidence intervals
    do not overlap or the improvement is at least `margin` (when given)."""

    margin: float | None = None

    def __call__(self, r: ABResult) -> bool:
        b, c, s = r.baseline, r.candidate, 1 if r.higher else -1
        if not r.diff > 0:
            return False
        apart = not (np.isnan(b.ci) or np.isnan(c.ci)) and s * (c.mean - b.mean) > c.ci + b.ci
        return bool(apart or (self.margin is not None and r.diff >= self.margin))

    def __str__(self) -> str:
        return f"better than baseline, CIs apart{'' if self.margin is None else f' or by >= {self.margin:g}'}"


# ---- registration for one arm ----------------------------------------------------------------------
@contextlib.contextmanager
def registered(proposal: SkillProposal):
    """The proposal is registered inside the block (and removed after, if it was not registered before)."""
    had = proposal.name in skillkit.REGISTRY or proposal.name in skillkit.PLAYBOOKS
    if not had:
        proposal.register(meta={"trial": True})
    try:
        yield
    finally:
        if not had:
            skillkit.unregister(proposal.name)


@contextlib.contextmanager
def hidden(names):
    """Presets, composites and playbooks in `names` are unregistered inside the block and restored after, together
    with the registered composites that use them (they cannot run without them)."""
    names = list(names)
    names += [d for n in list(names) if n in skillkit.REGISTRY for d in skillkit.dependents(n) if d not in names]
    saved = [skillkit.to_dict(n) for n in names if n in skillkit.REGISTRY or n in skillkit.PLAYBOOKS]
    for d in saved:
        skillkit.unregister(d["name"], force=True)
    try:
        yield
    finally:
        for d in skillkit.dependency_order(saved):
            skillkit.from_dict(d)


class _ArmTask(Task):
    def __init__(self, make: EpisodeFactory, scene: dict, skills: list, name: str):
        self.make, self.scene, self.skills, self.name, self.defaults = make, scene, skills, name, {}

    def build(self, p, seed, device):
        return self.make(self.scene, list(self.skills), seed, device)


def _value(metric, row: dict) -> float:
    return float(metric(row) if callable(metric) else row["result"][metric])


def run_arm(make_episode: EpisodeFactory, scene: dict, skills: list, seeds: list, metric, device: str = "cuda:0",
            sample_every: float = 1.0, name: str = "arm", verbose: bool = False) -> Arm:
    arm = Arm(name, list(skills))
    for s in seeds:
        r = run(_ArmTask(make_episode, scene, skills, name), seed=s, device=device, sample_every=sample_every)
        arm.values.append(_value(metric, r))
        if verbose:
            print({"arm": name, "scene": scene, "seed": s, "value": round(arm.values[-1], 4), "wall_s": r["wall_s"]}, flush=True)
    return arm


def ab_test(proposal: SkillProposal, make_episode: EpisodeFactory, scene: dict, seeds: list, metric: str | Callable,
            baseline_skills: list = (), higher: bool = True, rule: Callable[[ABResult], bool] | None = None,
            device: str = "cuda:0", sample_every: float = 1.0, baseline: Arm | None = None, verbose: bool = False) -> ABResult:
    """Run the baseline skill set and the set with the proposal on the same scene and seeds. `metric` is a key of
    the episode's final numbers or a function of the bench result row. A precomputed `baseline` arm is reused."""
    rule = rule or BetterThanBaseline()
    if baseline is None:
        with hidden([proposal.name]):
            baseline = run_arm(make_episode, scene, list(baseline_skills), seeds, metric, device, sample_every, "baseline", verbose)
    with registered(proposal):
        cand = run_arm(make_episode, scene, list(baseline_skills) + [proposal.name], seeds, metric, device, sample_every,
                       proposal.name, verbose)
    r = ABResult(proposal.name, dict(scene), metric if isinstance(metric, str) else getattr(metric, "__name__", "metric"),
                 higher, list(seeds), baseline, cand, rule=str(rule))
    r.admitted = bool(rule(r))
    return r


def evaluate(proposals: list[SkillProposal], make_episode: EpisodeFactory, scenes: list[dict], seeds: list, metric,
             baseline_skills: list = (), higher: bool = True, rule=None, device: str = "cuda:0", sample_every: float = 1.0,
             verbose: bool = False) -> list[ABResult]:
    """Every proposal in every scene against one shared baseline per scene."""
    out = []
    for sc in scenes:
        with hidden([p.name for p in proposals]):
            base = run_arm(make_episode, sc, list(baseline_skills), seeds, metric, device, sample_every, "baseline", verbose)
        for p in proposals:
            out.append(ab_test(p, make_episode, sc, seeds, metric, baseline_skills, higher, rule, device, sample_every,
                               baseline=base, verbose=verbose))
    return out


def from_task(task: str | Task, params: dict | None = None) -> EpisodeFactory:
    """An episode factory from a bench Task: the scene updates the task parameters; the skill set reaches the
    controllers through the registry (the proposal is registered only in its arm)."""
    from murmind.bench.core import get_task

    t = get_task(task) if isinstance(task, str) else task

    def make(scene: dict, skills: list, seed: int, device: str) -> Episode:
        p = {"fail_fraction": 0.0, "fail_at": 0.0, **t.defaults, **(params or {}), **scene}
        return t.build(p, seed, device)

    return make
