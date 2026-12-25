"""Skill proposals and their validation before anything runs.

A proposal is a candidate skill in one of these forms (design 11.10), from safest to riskiest:

    playbook   guidance for model controllers on when and how to use        {"instructions", "uses"}
               the registered skills and messaging (no motion primitive; the body of an Agent Skills SKILL.md)
    preset     a registered skill with a named set of parameter values      {"base", "values", "expose"}
    composite  a sequence of registered skills, composites included (declarative)  {"steps", "params"[, "loop"]}
    learned    a trained policy run as a skill executor (murmind.learned)   {"policy", "params", "scale",
                                                                             "termination", "executor"}

Skills written as Warp functions are registered from Python (murmind.skillkit.skill) and are not a
proposal kind.

`validate` checks a proposal against the skill registry without registering it: format and
parameter ranges, that composites only reference registered skills (a step may be a composite, as
long as the proposal does not reach itself through it), locality (the skills it runs, through every
level, declare only local inputs, and no step names a fixed agent), and that it is not a duplicate
or near-duplicate of a skill that is already there. Learned skills are checked for their
policy (a decodable murmind-mlp policy with finite weights whose layer sizes fit its observation),
that every observation feature is in the local vocabulary of murmind.learned, their parameters,
scale and termination conditions, and against the policies of registered learned skills. Playbooks are checked for name and length
limits, that every skill they use is registered and offered to models, by a locality heuristic on
their text (patterns for global ids, absolute coordinates and global quantities; warnings by
default), and against the text of existing playbooks.
"""

from __future__ import annotations

import difflib
import json
import math
import re
import time
from dataclasses import dataclass, field

import numpy as np

from murmind import skillkit
from murmind.skillkit import Composite, Param, SkillError, SkillSpec

KINDS = ("preset", "composite", "learned", "playbook")


@dataclass
class SkillProposal:
    kind: str
    name: str
    description: str
    definition: dict
    provenance: dict = field(default_factory=dict)  # sources, summarizer, model, version, time, evidence
    scene: dict = field(default_factory=dict)  # where it was summarized from
    tags: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"kind": self.kind, "name": self.name, "description": self.description, "definition": self.definition,
                "provenance": self.provenance, "scene": self.scene, "tags": list(self.tags)}

    @staticmethod
    def from_dict(d: dict) -> SkillProposal:
        return SkillProposal(d["kind"], d["name"], d.get("description", ""), dict(d.get("definition") or {}),
                             dict(d.get("provenance") or {}), dict(d.get("scene") or {}), list(d.get("tags") or []))

    def register(self, meta: dict | None = None, tool: bool | str = True):
        """Add it to the skill registry (murmind.skillkit); returns the SkillSpec or Composite."""
        meta = {"provenance": self.provenance, "scene": self.scene, "tags": self.tags, **(meta or {})}
        d = self.definition
        if self.kind == "preset":
            return skillkit.preset(self.name, d["base"], d.get("values", {}), self.description, tool,
                                   expose=d.get("expose"), meta=meta)
        if self.kind == "composite":
            params = {k: v if isinstance(v, Param) else Param(**v) for k, v in (d.get("params") or {}).items()}
            return skillkit.composite(self.name, [dict(s) for s in d["steps"]], params, self.description, tool, meta=meta,
                                      loop=d.get("loop"))
        if self.kind == "playbook":
            return skillkit.playbook(self.name, self.description, d.get("instructions", ""), d.get("uses"), meta=meta)
        if self.kind == "learned":
            from murmind import learned

            return learned.from_dict({"name": self.name, "description": self.description, "tool": tool,
                                      "meta": meta, **d})
        raise SkillError(f"unknown proposal kind {self.kind!r}; kinds: {', '.join(KINDS)}")


def provenance(summarizer: str, sources: list[str], model: str | None = None, version: str | None = None, **extra) -> dict:
    return {"summarizer": summarizer, "sources": list(sources), "model": model, "version": version,
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"), **extra}


# ---- validation ---------------------------------------------------------------------------------
@dataclass
class Check:
    ok: bool
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    nearest: tuple | None = None  # (name, distance) of the most similar registered skill

    def __bool__(self) -> bool:
        return self.ok


LOCAL_INPUTS = None  # None: every registered input kind (each is local by construction)


def _number(v, ctx: dict):
    if isinstance(v, (int, float)):
        return float(v)
    try:
        return skillkit._resolve(v, _Ctx(**ctx))
    except (SkillError, TypeError, ValueError):
        return None


@dataclass
class _Ctx:
    half_size: float | None = None
    max_speed: float | None = None


def _span(p: Param, ctx: dict) -> tuple[float, float]:
    lo, hi = _number(p.low, ctx), _number(p.high, ctx)
    return (-math.inf if lo is None else lo), (math.inf if hi is None else hi)


def _scale(p: Param, ctx: dict, v: float) -> float:
    lo, hi = _span(p, ctx)
    if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
        return hi - lo
    return max(1.0, abs(v))


def _check_inputs(spec, allowed, errors: list) -> None:
    kinds = set(skillkit.INPUTS) if allowed is None else set(allowed)
    for x in spec.inputs:
        if x in skillkit.CORE_INPUTS:
            continue
        if x not in kinds and x.partition(":")[0] not in kinds:
            errors.append(f"skill '{spec.name}' uses input {x!r}, which is not an allowed local input")


def _runs_name(s) -> str:
    """The code skill a preset or skill runs; a composite by its own name."""
    return s.name if isinstance(s, Composite) else s.runs.name


def _leaves(c: Composite, seen: tuple = ()) -> list:
    """The skills (not composites) a composite runs, through every level."""
    out = []
    for st in c.steps:
        sub = skillkit.get(st.skill)
        if isinstance(sub, Composite):
            if sub.name not in seen:
                out += _leaves(sub, seen + (sub.name,))
        else:
            out.append(sub)
    return out


def _reaches(c: Composite, name: str, seen: tuple = ()) -> bool:
    """Whether composite c runs the skill `name`, at any level."""
    for st in c.steps:
        sub = skillkit.get(st.skill)
        if sub.name == name or st.skill == name:
            return True
        if isinstance(sub, Composite) and sub.name not in seen and _reaches(sub, name, seen + (sub.name,)):
            return True
    return False


def validate(p: SkillProposal, near: float = 0.05, bounds: dict | None = None, local_inputs=LOCAL_INPUTS,
             replace: bool = False, playbook: PlaybookRules | None = None, existing: list | None = None) -> Check:
    """Check a proposal against the registry. `near`: presets whose values differ from a registered preset of
    the same skill (or from the skill's defaults) by less than this, as a share of each parameter's range,
    are duplicates. `bounds`: half_size / max_speed to resolve bounds that depend on the body or arena.
    `local_inputs`: input kinds or names a skill may use (None: all registered, which are local).
    `playbook`: the rules for playbooks (PlaybookRules); `existing`: more playbook proposals to compare
    against besides the registered ones (e.g. a library's candidates)."""
    ctx = {"half_size": None, "max_speed": None, **(bounds or {})}
    errors, warnings = [], []
    if p.kind not in KINDS:
        return Check(False, [f"unknown kind {p.kind!r}; kinds: {', '.join(KINDS)}"])
    if p.kind == "playbook":
        nearest = _check_playbook(p, playbook or PlaybookRules(), replace, existing or [], errors, warnings)
        return Check(not errors, errors, warnings, nearest)
    if not isinstance(p.name, str) or not skillkit._ident(p.name):
        errors.append(f"name {p.name!r} must be an identifier")
    elif (p.name in skillkit.REGISTRY and not replace) or p.name in skillkit.PLAYBOOKS:
        errors.append(f"a skill named '{p.name}' is already registered")
    if not isinstance(p.description, str) or not p.description.strip():
        errors.append("a description is needed (models read it)")
    d = p.definition if isinstance(p.definition, dict) else {}
    nearest = None
    if p.kind == "preset":
        nearest = _check_preset(p, d, ctx, near, local_inputs, errors, warnings)
    elif p.kind == "learned":
        nearest = _check_learned(p, d, errors)
    else:
        nearest = _check_composite(p, d, ctx, local_inputs, errors, warnings)
    return Check(not errors, errors, warnings, nearest)


def _check_preset(p, d, ctx, near, local_inputs, errors, warnings):
    extra = set(d) - {"base", "values", "expose"}
    if extra:
        errors.append(f"unknown keys in preset definition: {', '.join(sorted(extra))}")
    try:
        base = skillkit.get(d.get("base", "")).runs if d.get("base") else None
    except SkillError as e:
        base = None
        errors.append(str(e))
    if base is None:
        if not d.get("base"):
            errors.append("a preset needs a base skill")
        return None
    if isinstance(base, Composite):
        errors.append("the base of a preset must be a skill, not a composite")
        return None
    _check_inputs(base, local_inputs, errors)
    if not base.params:
        errors.append(f"skill '{base.name}' has no parameters, so a preset of it would only rename it")
        return None
    values = d.get("values") or {}
    if not isinstance(values, dict):
        errors.append("values must be an object")
        return None
    for k, v in values.items():
        if k not in base.params:
            errors.append(f"skill '{base.name}' has no parameter '{k}'")
            continue
        q = base.params[k]
        if q.kind == "neighbor":
            errors.append(f"'{k}' names a neighbor; a preset cannot fix one (handles are per decision)")
            continue
        if not isinstance(v, (int, float)) or not math.isfinite(v):
            errors.append(f"'{k}' must be a finite number")
            continue
        lo, hi = _span(q, ctx)
        if v < lo or v > hi:
            errors.append(f"'{k}'={v:g} is outside [{lo:g}, {hi:g}]")
    for k in d.get("expose") or []:
        if k not in base.params:
            errors.append(f"expose: skill '{base.name}' has no parameter '{k}'")
    if errors:
        return None
    full = lambda vals: {k: float(vals.get(k, skillkit._default(q))) for k, q in base.params.items()}  # noqa: E731
    me = full(values)

    def dist(other: dict) -> float:
        return max(abs(me[k] - other[k]) / _scale(q, ctx, me[k]) for k, q in base.params.items())

    cands = [(f"{base.name} (defaults)", dist(full({})))]
    cands += [(s.name, dist(full(s.preset))) for s in skillkit.REGISTRY.values()
              if isinstance(s, SkillSpec) and s.base is base and s.name != p.name]
    nearest = min(cands, key=lambda c: c[1])
    if nearest[1] < near:
        errors.append(f"near-duplicate of '{nearest[0]}' (largest parameter difference {nearest[1]:.3f} of range)")
    return nearest


def _check_learned(p, d, errors):
    from murmind import learned

    extra = set(d) - {"policy", "params", "scale", "termination", "executor"}
    if extra:
        errors.append(f"unknown keys in learned definition: {', '.join(sorted(extra))}")
    try:
        pol = learned.Policy.from_dict(d.get("policy") or {})
        params = {k: v if isinstance(v, Param) else Param(**v) for k, v in (d.get("params") or {}).items()}
    except (SkillError, KeyError, TypeError, ValueError) as e:
        errors.append(f"the policy or parameters cannot be read: {e}")
        return None
    errors += learned.check_definition(pol, params, d.get("scale", 1.0), d.get("termination") or [],
                                       d.get("executor", "warp"))
    if errors:
        return None
    me = pol.digest()
    for s in skillkit.REGISTRY.values():
        if isinstance(s, SkillSpec) and s.learned is not None and s.name != p.name and s.learned.policy.digest() == me:
            errors.append(f"duplicate of learned skill '{s.name}' (same policy)")
            return (s.name, 0.0)
    return None


def _check_composite(p, d, ctx, local_inputs, errors, warnings):
    extra = set(d) - {"steps", "params", "loop"}
    if extra:
        errors.append(f"unknown keys in composite definition: {', '.join(sorted(extra))}")
    steps = d.get("steps")
    if not isinstance(steps, list) or not steps:
        errors.append("a composite needs a list of steps")
        return None
    params = d.get("params") or {}
    if not isinstance(params, dict):
        errors.append("params must be an object")
        return None
    for k, v in params.items():
        if not skillkit._ident(k):
            errors.append(f"parameter name {k!r} must be an identifier")
        if not isinstance(v, (dict, Param)):
            errors.append(f"parameter '{k}' must be an object with low, high, default, kind")
    used = set()
    seq = []
    for n, s in enumerate(steps):
        if not isinstance(s, dict) or "skill" not in s:
            errors.append(f"step {n} needs a skill")
            continue
        unknown = set(s) - {"skill", "args", "timeout", "on_timeout"} - set(skillkit.STEP_EXTRAS)
        if unknown:
            errors.append(f"step {n}: unknown keys {', '.join(sorted(unknown))}")
        try:
            sub = skillkit.get(s["skill"])
        except SkillError:
            errors.append(f"step {n}: '{s['skill']}' is not a registered skill")
            continue
        if not sub.tool:
            errors.append(f"step {n}: '{sub.name}' is not offered to models, so a plan cannot call it")
        if isinstance(sub, Composite):
            if sub.name == p.name or _reaches(sub, p.name):
                errors.append(f"step {n}: '{s['skill']}' runs '{p.name}' itself; a composite may not reach itself")
                continue
            for leaf in _leaves(sub):
                _check_inputs(leaf.runs, local_inputs, errors)
        else:
            _check_inputs(sub.runs, local_inputs, errors)
        if s.get("on_timeout", "wake") not in ("wake", "next"):
            errors.append(f"step {n}: on_timeout must be 'wake' or 'next'")
        t = s.get("timeout")
        if t is not None and not (isinstance(t, (int, float)) and t > 0):
            errors.append(f"step {n}: timeout must be a positive number of seconds")
        args = s.get("args") or {}
        lit = []
        for k, v in args.items():
            q = sub.params.get(k)
            if q is None or not q.model:
                errors.append(f"step {n}: '{sub.tool or sub.name}' takes no argument '{k}'")
                continue
            if isinstance(v, str) and v.startswith("$"):
                if v[1:] not in params:
                    errors.append(f"step {n}: '{v}' is not a parameter of the composite")
                else:
                    used.add(v[1:])
                    pk = params[v[1:]].get("kind", "float") if isinstance(params[v[1:]], dict) else params[v[1:]].kind
                    if (q.kind == "neighbor") != (pk == "neighbor"):
                        errors.append(f"step {n}: '{k}' and parameter '{v[1:]}' differ in kind")
                continue
            if q.kind == "neighbor":
                errors.append(f"step {n}: '{k}' must be a parameter ($name): a fixed neighbor would not be local")
                continue
            if not isinstance(v, (int, float)) or not math.isfinite(v):
                errors.append(f"step {n}: '{k}' must be a number or a $parameter")
                continue
            lo, hi = _span(q, ctx)
            if v < lo or v > hi:
                errors.append(f"step {n}: '{k}'={v:g} is outside [{lo:g}, {hi:g}]")
            lit.append((k, round(float(v), 3)))
        missing = [k for k, q in sub.params.items() if q.model and q.default is None and k not in args]
        if missing:
            errors.append(f"step {n}: '{sub.tool or sub.name}' needs {', '.join(missing)}")
        extra = {k: s[k] for k in skillkit.STEP_EXTRAS if k in s and k != "inno" and s[k] != skillkit.STEP_EXTRAS[k]}
        if extra:
            for a in extra.get("alts") or []:
                if isinstance(a, dict) and a.get("skill") is not None:
                    try:
                        if not skillkit.get(a["skill"]).tool:
                            errors.append(f"step {n}: '{a['skill']}' is not offered to models, so a plan cannot call it")
                    except SkillError:
                        errors.append(f"step {n}: '{a['skill']}' is not a registered skill")
            for v in [v for a in extra.get("alts") or [] if isinstance(a, dict) for v in (a.get("args") or {}).values()] \
                    + [extra.get("repeat")]:
                if isinstance(v, str) and v.startswith("$"):
                    used.add(v[1:])
            for t in [t for k in ("when", "unless", "until") for t in extra.get(k) or []] + \
                    [t for a in extra.get("alts") or [] if isinstance(a, dict) for k in ("when", "unless") for t in a.get(k) or []]:
                used.update(m[1:] for m in re.findall(r"\$[A-Za-z_][A-Za-z0-9_]*", str(t)))
            try:
                from murmind.genes import check_blocks

                check_blocks([skillkit.Step(**{k: v for k, v in s.items()})], {k: None for k in params})
            except (SkillError, TypeError) as e:
                errors.append(f"step {n}: {e}")
        seq.append((_runs_name(sub), tuple(sorted(lit))) + ((json.dumps(extra, sort_keys=True, default=str),) if extra else ()))
    loop = d.get("loop")
    if loop is not None:
        try:
            from murmind.genes import check_loop

            check_loop(loop, {k: None for k in params})
            lp = skillkit.loop_dict(loop)
            if isinstance(lp["repeat"], str) and lp["repeat"].startswith("$"):
                used.add(lp["repeat"][1:])
            for t in lp["until"]:
                used.update(m[1:] for m in re.findall(r"\$[A-Za-z_][A-Za-z0-9_]*", str(t)))
            seq.append(("loop", json.dumps(skillkit.loop_short(lp), sort_keys=True, default=str)))
        except (SkillError, TypeError) as e:
            errors.append(str(e))
    for k in set(params) - used:
        warnings.append(f"parameter '{k}' is not used by any step")
    if errors:
        return None
    nearest = None
    for s in skillkit.REGISTRY.values():
        if isinstance(s, Composite) and s.name != p.name:
            other = [(_runs_name(skillkit.get(st.skill)), tuple(sorted((k, round(float(v), 3)) for k, v in st.args.items()
                                                                     if not (isinstance(v, str)))))
                     + ((json.dumps(x, sort_keys=True, default=str),) if (x := {k: v for k, v in st.to_dict().items()
                                                                               if k in skillkit.STEP_EXTRAS and k != "inno"})
                        else ())
                     for st in s.steps]
            if s.loop is not None:
                other.append(("loop", json.dumps(skillkit.loop_short(s.loop), sort_keys=True, default=str)))
            same = [a[0] for a in seq] == [b[0] for b in other]
            if same:
                nearest = (s.name, 0.0 if seq == other else 0.5)
                if seq == other:
                    errors.append(f"duplicate of composite '{s.name}' (same steps and arguments)")
    if len(seq) == 1 and loop is None:
        warnings.append("a one-step composite; a preset would do")
    return nearest


# ---- playbooks ----------------------------------------------------------------------------------
PLAYBOOK_NAME = re.compile(r"^[a-z][a-z0-9]*(_[a-z0-9]+)*$")  # maps one to one onto Agent Skills names (_ <-> -)

# Locality heuristic: text an agent could not act on with local information. Patterns are case-insensitive.
LOCALITY_PATTERNS = {
    "global id": [r"\b(?:agent|robot|drone|id)\s*(?:#|no\.?|number)?\s*\d+\b", r"\b(?:agent|robot)_\d+\b",
                  r"\b(?:neighbor|seen|object):\d+\b"],
    "absolute coordinates": [r"\(\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*\)", r"\b[xy]\s*[=:]\s*-?\d",
                             r"\b(?:north|south|east|west)(?:ern)?\s+(?:edge|corner|wall|side)\b"],
    "global quantity": [r"\b(?:whole|entire)\s+(?:swarm|population|arena|map)\b", r"\bglobal(?:ly)?\b",
                        r"\btotal\s+(?:number|count)\s+of\s+(?:robots|agents)\b",
                        r"\b(?:swarm|population)\s+size\b", r"\bevery\s+(?:robot|agent)\s+in\s+the\s+(?:swarm|arena|world)\b"],
}


@dataclass
class PlaybookRules:
    """How playbooks are checked. Limits follow the Agent Skills spec (name up to 64 characters, description up
    to 1024); `max_instructions` is in characters. `locality`: {label: [regex]} flagged in the description and
    instructions (warnings, or errors with strict_locality). Text similarity (difflib ratio of the normalized
    description and instructions) to an existing playbook of at least `duplicate` is an error, of at least
    `similar` a warning. `extra_uses`: names a playbook may use besides the skills offered to models
    (messaging, memory, read_skill)."""

    max_name: int = 64
    max_description: int = 1024
    max_instructions: int = 4000
    locality: dict = field(default_factory=lambda: {k: list(v) for k, v in LOCALITY_PATTERNS.items()})
    strict_locality: bool = False
    duplicate: float = 0.9
    similar: float = 0.7
    extra_uses: tuple = ("send_message", "remember", "read_skill")


def normalize_text(s: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", (s or "").lower()))


def text_similarity(a: str, b: str) -> float:
    """difflib ratio of the normalized texts, on words."""
    wa, wb = normalize_text(a).split(), normalize_text(b).split()
    return difflib.SequenceMatcher(None, wa, wb, autojunk=False).ratio() if wa or wb else 1.0


def locality_flags(text: str, patterns: dict | None = None) -> list[tuple[str, str]]:
    """(label, matched text) for every locality pattern found in the text."""
    out = []
    for label, pats in (LOCALITY_PATTERNS if patterns is None else patterns).items():
        for pat in pats:
            out += [(label, m.group(0)) for m in re.finditer(pat, text or "", re.I)]
    return out


def _check_playbook(p, rules: PlaybookRules, replace, existing, errors, warnings):
    d = p.definition if isinstance(p.definition, dict) else {}
    if not isinstance(p.name, str) or not PLAYBOOK_NAME.match(p.name):
        errors.append(f"name {p.name!r} must be lowercase letters and digits in words joined by single underscores")
    elif len(p.name) > rules.max_name:
        errors.append(f"name is {len(p.name)} characters; at most {rules.max_name}")
    elif p.name in skillkit.REGISTRY or any(s.tool == p.name for s in skillkit.REGISTRY.values()):
        errors.append(f"'{p.name}' is the name of a skill")
    elif p.name in skillkit.PLAYBOOKS and not replace:
        errors.append(f"a playbook named '{p.name}' is already registered")
    if not isinstance(p.description, str) or not p.description.strip():
        errors.append("a description is needed (models choose playbooks by it)")
    elif len(p.description) > rules.max_description:
        errors.append(f"description is {len(p.description)} characters; at most {rules.max_description}")
    extra = set(d) - {"instructions", "uses"}
    if extra:
        errors.append(f"unknown keys in playbook definition: {', '.join(sorted(extra))}")
    text = d.get("instructions")
    if not isinstance(text, str) or not text.strip():
        errors.append("a playbook needs instructions (text)")
        text = ""
    elif len(text) > rules.max_instructions:
        errors.append(f"instructions are {len(text)} characters; at most {rules.max_instructions}")
    uses = d.get("uses", [])
    if not isinstance(uses, list) or not all(isinstance(u, str) for u in uses):
        errors.append("uses must be a list of skill names")
        uses = []
    offered = {s.tool for s in skillkit.tools()} | {s.name for s in skillkit.tools()}
    for u in uses:
        if u in rules.extra_uses or u in offered:
            continue
        if u in skillkit.REGISTRY:
            errors.append(f"uses '{u}', which is not offered to models")
        else:
            errors.append(f"uses '{u}', which is not a registered skill")
    known = offered | set(rules.extra_uses) | set(skillkit.PLAYBOOKS) | set(uses)
    for m in sorted(set(re.findall(r"`([a-z_][a-z0-9_]*)`", text))):
        if m not in known:
            warnings.append(f"the instructions name `{m}`, which is not a registered skill or tool")
    for m in sorted({t.tool for t in skillkit.tools() if t.tool and re.search(rf"\b{re.escape(t.tool)}\b", text)} - set(uses)):
        warnings.append(f"the instructions name the skill '{m}', which is not listed in uses")
    for label, hit in locality_flags(f"{p.description}\n{text}", rules.locality):
        msg = f"locality: {label} {hit!r} (agents only see their own state, neighbors and messages)"
        (errors if rules.strict_locality else warnings).append(msg)
    me = f"{p.description}\n{text}"
    others = [(q.name, f"{q.description}\n{q.instructions}") for q in skillkit.PLAYBOOKS.values() if q.name != p.name]
    others += [(q.name, f"{q.description}\n{(q.definition or {}).get('instructions', '')}") for q in existing
               if q.kind == "playbook" and q.name != p.name]
    nearest = None
    for name, other in others:
        sim = text_similarity(me, other)
        if nearest is None or sim > 1.0 - nearest[1]:
            nearest = (name, round(1.0 - sim, 3))
    if nearest is not None:
        sim = 1.0 - nearest[1]
        if sim >= rules.duplicate:
            errors.append(f"near-duplicate of playbook '{nearest[0]}' (text similarity {sim:.2f})")
        elif sim >= rules.similar:
            warnings.append(f"similar to playbook '{nearest[0]}' (text similarity {sim:.2f})")
    return nearest
