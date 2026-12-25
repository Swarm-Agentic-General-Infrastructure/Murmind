"""Summarizers: evidence in, skill proposals out.

A summarizer is any callable `summarize(evidence) -> list[SkillProposal]`. How to summarize
(which model, which prompt, when) is the user's choice; the ones here are defaults and examples:

    PresetMiner    clusters parameter sets that worked (evolved traits, or the parameters of
                   successful calls) into named presets of the skill that ran them
    SequenceMiner  turns frequent successful sequences of skill calls into composite skills
    LoopMiner      turns a segment of calls repeated back to back into a looped composite (the segment
                   as one cycle, repeated until a condition holds or a time cap is up)
    LLMSummarizer  formats the evidence into a prompt, asks a model through any ModelBackend
                   (or a plain function), and parses proposals from its JSON answer; with
                   mode="playbooks" it proposes playbooks (guidance on when and how to use the
                   skills and messaging) from the evidence and the outcomes the user supplies
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Callable

import numpy as np

from murmind import skillkit
from murmind.skilllearn.evidence import Evidence, Step
from murmind.skilllearn.proposals import SkillProposal, provenance


# ---- presets from parameter sets ------------------------------------------------------------------
def kmeans(z: np.ndarray, k: int, seed: int = 0, iters: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """Plain k-means (k-means++ start), deterministic for a seed. Returns (labels, centers)."""
    rng = np.random.default_rng(seed)
    c = [z[rng.integers(len(z))]]
    for _ in range(1, k):
        d = np.min([((z - x) ** 2).sum(1) for x in c], 0)
        c.append(z[rng.choice(len(z), p=d / d.sum())] if d.sum() > 0 else z[rng.integers(len(z))])
    c = np.array(c)
    lab = np.zeros(len(z), int)
    for _ in range(iters):
        lab = np.argmin(((z[:, None] - c[None]) ** 2).sum(2), 1)
        new = np.array([z[lab == j].mean(0) if (lab == j).any() else c[j] for j in range(k)])
        if np.allclose(new, c):
            break
        c = new
    return lab, c


def describe_values(spec, values: dict, names: dict | None = None) -> str:
    """Words for a parameter set relative to each parameter's range (low / medium / high)."""
    parts = []
    for k, v in values.items():
        q = spec.params[k]
        lo, hi = q.low, q.high
        if not (isinstance(lo, (int, float)) and isinstance(hi, (int, float)) and np.isfinite(lo) and np.isfinite(hi) and hi > lo):
            parts.append(f"{(names or {}).get(k, k)} {v:.2f}")
            continue
        f = (v - lo) / (hi - lo)
        word = "low" if f < 0.2 else "high" if f > 0.6 else "medium"
        parts.append(f"{word} {(names or {}).get(k, k)} ({v:.2f})")
    return ", ".join(parts)


@dataclass
class PresetMiner:
    """Presets from parameter sets that worked: the traits of evolved populations, and the kernel parameters
    of calls that succeeded. Each population (or skill) is clustered (k-means on parameters scaled to their
    ranges, k up to `k`, clusters smaller than `min_share` dropped); a cluster becomes the preset of its medoid.

    namer(spec, values, scene, cluster_info) -> (name, description) names the presets; the default uses the
    base skill, the scene and the values. `bounds`: the trait ranges to scale by (default the skill's
    parameter ranges, where finite, else the data's)."""

    k: int = 1
    min_share: float = 0.2
    min_calls: int = 5
    seed: int = 0
    namer: Callable | None = None
    fixed: tuple = ()  # parameters left at the base skill's defaults
    digits: int = 3
    bounds: tuple | None = None
    name: str = "preset_miner"

    def __call__(self, ev: Evidence) -> list[SkillProposal]:
        out = []
        for g in ev.genomes:
            out += self._cluster(g.skill, np.asarray(g.params, float), g.scene or ev.scene, [g.source],
                                 {"population": len(g.params), **g.info})
        for u in ev.usage.values():
            if u.composite or u.runs is None:
                continue
            ok = [np.asarray(p, float) for p, s in zip(u.params, u.success) if s and p]
            if len(ok) >= self.min_calls:
                out += self._cluster(u.runs, np.array(ok), ev.scene, ev.sources, {"successful_calls": len(ok)})
        return out

    def _cluster(self, skill: str, p: np.ndarray, scene: dict, sources: list, info: dict) -> list[SkillProposal]:
        spec = skillkit.get(skill).runs
        keys = list(spec.params)[: p.shape[1]]
        if self.bounds is not None:
            lo, hi = np.asarray(self.bounds[0], float)[: len(keys)], np.asarray(self.bounds[1], float)[: len(keys)]
        else:
            lo = np.array([q.low if isinstance(q.low, (int, float)) and np.isfinite(q.low) else p[:, j].min()
                           for j, q in enumerate(spec.params[k] for k in keys)], float)
            hi = np.array([q.high if isinstance(q.high, (int, float)) and np.isfinite(q.high) else p[:, j].max()
                           for j, q in enumerate(spec.params[k] for k in keys)], float)
        z = (p[:, : len(keys)] - lo) / np.maximum(hi - lo, 1e-9)
        k = max(1, min(self.k, len(p)))
        lab, centers = kmeans(z, k, self.seed)
        out = []
        for j in np.argsort(-np.bincount(lab, minlength=k)):
            m = lab == j
            share = float(m.mean())
            if share < self.min_share:
                continue
            idx = np.nonzero(m)[0]
            med = idx[np.argmin(((z[idx] - centers[j]) ** 2).sum(1))]
            values = {key: round(float(p[med, c]), self.digits) for c, key in enumerate(keys) if key not in self.fixed}
            spread = {key: round(float(p[idx, c].std()), self.digits) for c, key in enumerate(keys)}
            cinfo = {**info, "cluster": int(j), "share": round(share, 3), "spread": spread}
            if self.namer is not None:
                name, desc = self.namer(spec, values, scene, cinfo)
            else:
                tag = "_".join(f"{a}{b}" for a, b in sorted(scene.items()) if isinstance(b, (int, float, str)))
                name = f"{spec.name}_{tag}_{j}".replace(".", "p").replace("-", "m") if tag else f"{spec.name}_{j}"
                desc = f"{spec.description} Preset: {describe_values(spec, values)}."
            out.append(SkillProposal("preset", name, desc, {"base": spec.name, "values": values},
                                     provenance(self.name, sources, evidence=cinfo), dict(scene)))
        return out


# ---- composites from successful sequences -----------------------------------------------------------
@dataclass
class SequenceMiner:
    """Composites from frequent successful sequences of skill calls in agents' histories.

    A call of a composite skill is one item of the sequence, named by the composite (its steps, however deeply
    nested, are not mined separately), so a frequent sequence that starts with a composite becomes a bigger
    composite whose first step is that composite: skills chain up generation by generation.
    Repeats of the same skill in a row count once (a model that keeps calling it is carrying on). A
    sequence of `length` distinct skills is kept when it occurs at least `min_support` times and succeeded
    (no execution failed, at least one succeeded) in at least `min_success` of the occurrences. Arguments that are the same in every
    occurrence become fixed values; the others become parameters of the composite. Every step but the last
    moves on after a timeout taken from the durations seen (`timeout_quantile` x `timeout_factor`)."""

    lengths: tuple = (2, 3)
    min_support: int = 5
    min_success: float = 0.6
    top: int = 3
    rtol: float = 0.05
    timeout_quantile: float = 0.75
    timeout_factor: float = 1.5
    namer: Callable | None = None
    name: str = "sequence_miner"

    def __call__(self, ev: Evidence) -> list[SkillProposal]:
        occ: dict[tuple, list] = {}
        for tr in ev.traces:
            runs = []
            for s in _units(tr.steps):
                if runs and runs[-1][-1].skill == s.skill:
                    runs[-1].append(s)
                else:
                    runs.append([s])
            for n in self.lengths:
                for i in range(len(runs) - n + 1):
                    occ.setdefault(tuple(r[0].skill for r in runs[i: i + n]), []).append(runs[i: i + n])
        scored = []
        for seq, os in occ.items():
            if len(os) < self.min_support:
                continue
            good = [o for o in os if not any(s.success is False for r in o for s in r) and any(s.success for r in o for s in r)]
            rate = len(good) / len(os)
            if rate >= self.min_success and len(good) >= self.min_support:
                scored.append((len(good) * rate, seq, good, rate, len(os)))
        scored.sort(key=lambda x: -x[0])
        out = []
        for _, seq, good, rate, support in scored[: self.top]:
            out.append(self._composite(seq, good, rate, support, ev))
        return out

    def _composite(self, seq, good, rate, support, ev) -> SkillProposal:
        steps, params = [], {}
        for n, skill in enumerate(seq):
            sub = skillkit.get(skill)
            first = [r[n][0] for r in good]  # the first call of each run of this skill
            args = {}
            for k in sorted({a for s in first for a in s.args}):
                vals = [s.args.get(k) for s in first]
                q = sub.params.get(k)
                if q is None:
                    continue
                num = [v for v in vals if isinstance(v, (int, float))]
                if q.kind != "neighbor" and len(num) == len(vals) and np.ptp(num) <= self.rtol * max(1e-9, abs(np.mean(num))):
                    args[k] = round(float(np.median(num)), 3)
                else:
                    pk = k if k not in params else f"{k}_{n}"
                    params[pk] = {kk: v for kk, v in {"low": q.low, "high": q.high, "kind": q.kind, "doc": q.doc}.items()
                                  if v not in ("", None) and not (isinstance(v, float) and not np.isfinite(v))}
                    if isinstance(q.default, (int, float, str)):
                        params[pk]["default"] = q.default  # otherwise required, as in the skill itself
                    args[k] = f"${pk}"
            step = {"skill": sub.tool or sub.name, "args": args}
            if n < len(seq) - 1:
                dur = [sum(s.duration for s in r[n]) for r in good]
                step["timeout"] = round(float(np.quantile(dur, self.timeout_quantile)) * self.timeout_factor, 1) or 1.0
                step["on_timeout"] = "next"
            steps.append(step)
        info = {"support": support, "successful": len(good), "success_rate": round(rate, 3)}
        if self.namer is not None:
            name, desc = self.namer(seq, steps, params, info)
        else:
            name = "_then_".join(seq)
            desc = "Run " + ", then ".join(seq) + f" (seen {len(good)} times, {rate:.0%} successful)."
        return SkillProposal("composite", name, desc, {"steps": steps, "params": params},
                             provenance(self.name, ev.sources, evidence=info), dict(ev.scene))


def _units(steps: list) -> list:
    """A trace with the steps of each composite call collapsed into one step named by the composite: its arguments
    are the call's, its duration and metric change the sums over its steps, it failed if a step failed and
    succeeded otherwise if a step succeeded."""
    out, key = [], None
    for s in steps:
        if not s.composite:
            out.append(s)
            key = None
            continue
        k = (s.decision, s.composite, s.call)
        if k != key:
            out.append([s])
            key = k
        else:
            out[-1].append(s)
    return [_unit(x) if isinstance(x, list) else x for x in out]


def _unit(rows: list) -> Step:
    oks = [r.success for r in rows]
    delta: dict = {}
    for r in rows:
        for k, v in r.delta.items():
            delta[k] = round(delta.get(k, 0.0) + v, 4)
    ok = False if False in oks else (True if any(oks) else None)
    return Step(rows[0].composite, dict(rows[0].composite_args or {}), "failed" if ok is False else rows[-1].status, ok,
                float(sum(r.duration for r in rows)), delta, None, rows[0].decision, rows[0].t0, rows[0].situation)


# ---- loops from segments repeated back to back --------------------------------------------------------
@dataclass
class LoopMiner:
    """A looped composite from a segment of calls that an agent ran at least `min_repeats` times back to back
    (A, B, C, A, B, C: the segment A, B, C twice; A, A, A: the segment A three times), segments of `lengths` units
    (a composite call is one unit, as for SequenceMiner). The segment that covers the most calls of the traces
    becomes the body (built as SequenceMiner builds a composite from the repeats seen), run as one cycle again and
    again (`loop`: repeat "inf") until one of the conditions `until` holds or `max_time` simulated seconds are up
    (default skillkit.MAX_LOOP_TIME); a failed cycle fails the skill. `top`: proposals, best first."""

    lengths: tuple = (1, 2, 3)
    min_repeats: int = 2
    until: tuple = ()
    max_time: float | None = None
    top: int = 1
    namer: Callable | None = None
    name: str = "loop_miner"

    def segments(self, ev: Evidence) -> dict:
        """Segment -> its cycles (each a list of units) across the traces, where it repeats back to back."""
        occ: dict[tuple, list] = {}
        for tr in ev.traces:
            units = _units(tr.steps)
            names = [u.skill for u in units]
            for L in self.lengths:
                i = 0
                while i + L <= len(names):
                    seg = tuple(names[i: i + L])
                    if L > 1 and any(len(seg) % q == 0 and seg == seg[:q] * (L // q) for q in range(1, L)):
                        i += 1  # a shorter segment repeated: counted at its own length
                        continue
                    k = 1
                    while tuple(names[i + k * L: i + (k + 1) * L]) == seg:
                        k += 1
                    if k >= self.min_repeats:
                        occ.setdefault(seg, []).extend(units[i + c * L: i + (c + 1) * L] for c in range(k))
                        i += k * L
                    else:
                        i += 1
        return occ

    def __call__(self, ev: Evidence) -> list[SkillProposal]:
        occ = self.segments(ev)
        ranked = sorted(occ.items(), key=lambda kv: (-len(kv[1]) * len(kv[0]), -len(kv[0]), kv[0]))
        out = []
        miner = SequenceMiner(namer=self.namer)
        for seq, cycles in ranked[: self.top]:
            good = [[[u] for u in c] for c in cycles]
            ok = sum(1 for c in cycles if not any(u.success is False for u in c))
            p = miner._composite(seq, good, ok / len(cycles), len(cycles), ev)
            p.name = f"{p.name}_loop"
            lp = {"repeat": skillkit.INF, "until": list(self.until),
                  "max_time": float(self.max_time if self.max_time is not None else skillkit.MAX_LOOP_TIME)}
            p.definition["loop"] = skillkit.loop_short(lp)
            p.description = "Again and again: " + p.description[:1].lower() + p.description[1:] + \
                (f" Until {', '.join(self.until)}," if self.until else "") + f" at most {lp['max_time']:g} s."
            p.provenance = provenance(self.name, ev.sources, evidence={"cycles": len(cycles), "length": len(seq)})
            out.append(p)
        return out


# ---- a model as the summarizer -----------------------------------------------------------------------
PROPOSAL_SCHEMA = {
    "type": "object",
    "properties": {"skills": {"type": "array", "items": {
        "type": "object",
        "properties": {"kind": {"enum": ["preset", "composite"]}, "name": {"type": "string", "pattern": "^[a-z][a-z0-9_]*$"},
                       "description": {"type": "string"}, "tags": {"type": "array", "items": {"type": "string"}},
                       "definition": {"type": "object"}},
        "required": ["kind", "name", "description", "definition"]}}},
    "required": ["skills"],
}

TEMPLATE = """You maintain the skill library of a robot swarm. Each robot sees only its neighbors and its own sensors.
From the experience below, propose up to {max_skills} new skills that would help in this scene.
A skill is either
- a preset: {{"kind": "preset", "name": ..., "description": ..., "definition": {{"base": <skill>, "values": {{<param>: <number>}}}}}}
- a composite: {{"kind": "composite", "name": ..., "description": ..., "definition": {{"steps": [{{"skill": <skill>, "args": {{...}}, "timeout": <s>, "on_timeout": "next"}}], "params": {{<name>: {{"low": .., "high": .., "default": ..}}}}}}}}
  (an argument may be "$<param>"; neighbors must be parameters)
Use only these registered skills:
{skills}
Experience (JSON):
{evidence}
Answer with one JSON object {{"skills": [...]}} and nothing else."""


PLAYBOOK_TEMPLATE = """You maintain the playbooks of a robot swarm. A playbook is guidance for the model that controls one robot:
when to use which of its skills and messages, and how. It adds no new skill. A robot knows only its own state and position,
its neighbors (by local handles that change between decisions), its sensors, its memory and messages from nearby robots.
There are no global ids, no map and no global counts, so a playbook may only refer to what a robot can sense or remember.
From the experience and outcomes below, propose up to {max_skills} playbooks that would improve the outcomes in this scene. Each is
{{"kind": "playbook", "name": <lowercase words joined by underscores>, "description": <what it does and when to use it, one or two sentences>,
 "definition": {{"instructions": <short numbered steps in plain language>, "uses": [<the skills and tools it refers to>]}}}}
Skills the robot can call:
{skills}
Other tools: send_message (a short text to nearby robots), remember (facts kept in memory).
Playbooks that exist already (do not repeat them):
{playbooks}
Experience (JSON):
{evidence}
Outcomes (JSON):
{outcomes}
Answer with one JSON object {{"skills": [...]}} and nothing else."""


def playbook_schema(max_instructions: int = 4000) -> dict:
    """PROPOSAL_SCHEMA for playbooks: `uses` limited to the skills offered to models and the messaging tools."""
    uses = [s.tool for s in skillkit.tools() if not isinstance(s, skillkit.Composite)] + ["send_message", "remember"]
    return {"type": "object", "properties": {"skills": {"type": "array", "items": {
        "type": "object",
        "properties": {"kind": {"const": "playbook"}, "name": {"type": "string", "pattern": "^[a-z][a-z0-9]*(_[a-z0-9]+)*$",
                                                                "maxLength": 64},
                       "description": {"type": "string", "maxLength": 1024}, "tags": {"type": "array", "items": {"type": "string"}},
                       "definition": {"type": "object", "properties": {
                           "instructions": {"type": "string", "maxLength": max_instructions},
                           "uses": {"type": "array", "items": {"enum": uses}}}, "required": ["instructions", "uses"]}},
        "required": ["kind", "name", "description", "definition"]}}},
        "required": ["skills"]}


def _playbook_catalog() -> str:
    return "\n".join(f"- {p.name}: {p.description}" for p in skillkit.playbooks()) or "none"


def _skill_catalog() -> str:
    lines = []
    for s in skillkit.REGISTRY.values():
        if isinstance(s, skillkit.Composite):
            continue
        ps = ", ".join(f"{k} [{p.low}, {p.high}]" for k, p in s.params.items())
        lines.append(f"- {s.name}{' (tool ' + s.tool + ')' if s.tool and s.tool != s.name else ''}: {s.description} params: {ps or 'none'}")
    return "\n".join(lines)


class LLMSummarizer:
    """Asks a model for proposals. `backend`: a ModelBackend (submit / drain, e.g. a mock Gateway, a RemoteGateway)
    or a function prompt -> text. `template` (str.format with evidence, skills, max_skills, and for playbooks
    playbooks and outcomes) or a function evidence -> prompt is the prompt, the user's choice. The answer is
    parsed as {"skills": [...]} and the request carries a JSON schema for constrained decoding ("auto":
    PROPOSAL_SCHEMA, or playbook_schema() with mode="playbooks").

    mode="playbooks" proposes playbooks (PLAYBOOK_TEMPLATE by default). `outcomes` (a dict, or a function
    evidence -> dict) is outcome-oriented evidence for the prompt, e.g. episode metrics or A/B results; by
    default the decision counts of the evidence (decisions, invalid answers, messages)."""

    def __init__(self, backend, template: str | Callable[[Evidence], str] | None = None, max_skills: int = 3,
                 examples: int = 3, max_tokens: int = 1024, model: str | None = None, version: str | None = None,
                 schema: dict | None | str = "auto", name: str = "llm_summarizer", mode: str = "skills",
                 outcomes: dict | Callable[[Evidence], dict] | None = None):
        if mode not in ("skills", "playbooks"):
            raise ValueError("mode must be 'skills' or 'playbooks'")
        template = template if template is not None else (PLAYBOOK_TEMPLATE if mode == "playbooks" else TEMPLATE)
        self.backend, self.template, self.max_skills, self.examples = backend, template, max_skills, examples
        self.max_tokens, self.model, self.version, self._schema, self.name = max_tokens, model, version, schema, name
        self.mode, self.outcomes = mode, outcomes
        self.last_prompt: str | None = None
        self.last_answer: str | None = None

    @property
    def schema(self) -> dict | None:
        if self._schema == "auto":
            return playbook_schema() if self.mode == "playbooks" else PROPOSAL_SCHEMA
        return self._schema

    def prompt(self, ev: Evidence) -> str:
        if callable(self.template):
            return self.template(ev)
        extra = {}
        if self.mode == "playbooks":
            out = self.outcomes(ev) if callable(self.outcomes) else self.outcomes
            extra = {"playbooks": _playbook_catalog(),
                     "outcomes": json.dumps(out if out is not None else {"decisions": ev.decisions}, default=float)}
        return self.template.format(evidence=json.dumps(ev.summary(self.examples), default=float), skills=_skill_catalog(),
                                    max_skills=self.max_skills, **extra)

    def ask(self, prompt: str) -> str:
        if not hasattr(self.backend, "submit"):
            return self.backend(prompt)
        from murmind.inference import Request

        r = Request(-1, prompt, self.max_tokens, submit_time=0.0, model=self.model, schema=self.schema)
        t = self.backend.submit(r)
        self.backend.drain(0.0)
        return t.text or ""

    def __call__(self, ev: Evidence) -> list[SkillProposal]:
        self.last_prompt = p = self.prompt(ev)
        self.last_answer = text = self.ask(p)
        model = self.model or getattr(self.backend, "model", None)
        out = []
        for d in parse_proposals(text)[: self.max_skills]:
            d.setdefault("scene", dict(ev.scene))
            d["provenance"] = provenance(self.name, ev.sources, model, self.version)
            out.append(SkillProposal.from_dict(d))
        return out


def parse_proposals(text: str) -> list[dict]:
    """{"skills": [...]} (or a list, or one skill) from a model answer; ValueError if there is none."""
    s = text.strip()
    i = min([k for k in (s.find("{"), s.find("[")) if k >= 0], default=-1)
    if i < 0:
        raise ValueError("answer has no JSON")
    try:
        d = json.JSONDecoder().raw_decode(s[i:])[0]
    except json.JSONDecodeError as e:
        raise ValueError(f"answer is not valid JSON: {e.msg}") from None
    items = d.get("skills", [d] if "kind" in d else []) if isinstance(d, dict) else d
    return [x for x in items if isinstance(x, dict) and {"kind", "name", "definition"} <= set(x)]


def chain(*summarizers) -> Callable[[Evidence], list[SkillProposal]]:
    """Run several summarizers on the same evidence and pool their proposals."""
    return lambda ev: [p for s in summarizers for p in s(ev)]

