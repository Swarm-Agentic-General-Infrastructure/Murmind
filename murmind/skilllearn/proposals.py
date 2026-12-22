"""Skill proposals and their validation before anything runs.

A proposal is a candidate skill in one of four forms (design 11.10), from safest to riskiest:

    preset     a registered skill with a named set of parameter values      {"base", "values", "expose"}
    composite  a sequence of registered skills (declarative)                {"steps", "params"}
    learned    a trained policy loaded as a skill executor                  (declared; not implemented yet)
    code       a model-written Warp function                                (declared; not implemented yet)

`validate` checks a proposal against the skill registry without registering it: format and
parameter ranges, that composites only reference registered skills, locality (the skills it
uses declare only local inputs, and no step names a fixed agent), and that it is not a duplicate
or near-duplicate of a skill that is already there.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from murmind import skillkit
from murmind.skillkit import Composite, Param, SkillError, SkillSpec

KINDS = ("preset", "composite", "learned", "code")
IMPLEMENTED = ("preset", "composite")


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
            return skillkit.composite(self.name, [dict(s) for s in d["steps"]], params, self.description, tool, meta=meta)
        if self.kind in KINDS:
            raise NotImplementedError(f"{self.kind} skills are a declared future form (design 11.10); "
                                      "presets and composites are implemented")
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


def validate(p: SkillProposal, near: float = 0.05, bounds: dict | None = None, local_inputs=LOCAL_INPUTS,
             replace: bool = False) -> Check:
    """Check a proposal against the registry. `near`: presets whose values differ from a registered preset of
    the same skill (or from the skill's defaults) by less than this, as a share of each parameter's range,
    are duplicates. `bounds`: half_size / max_speed to resolve bounds that depend on the body or arena.
    `local_inputs`: input kinds or names a skill may use (None: all registered, which are local)."""
    ctx = {"half_size": None, "max_speed": None, **(bounds or {})}
    errors, warnings = [], []
    if p.kind not in KINDS:
        return Check(False, [f"unknown kind {p.kind!r}; kinds: {', '.join(KINDS)}"])
    if p.kind not in IMPLEMENTED:
        return Check(False, [f"{p.kind} skills are not implemented yet (design 11.10)"])
    if not isinstance(p.name, str) or not skillkit._ident(p.name):
        errors.append(f"name {p.name!r} must be an identifier")
    elif p.name in skillkit.REGISTRY and not replace:
        errors.append(f"a skill named '{p.name}' is already registered")
    if not isinstance(p.description, str) or not p.description.strip():
        errors.append("a description is needed (models read it)")
    d = p.definition if isinstance(p.definition, dict) else {}
    nearest = None
    if p.kind == "preset":
        nearest = _check_preset(p, d, ctx, near, local_inputs, errors, warnings)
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


def _check_composite(p, d, ctx, local_inputs, errors, warnings):
    extra = set(d) - {"steps", "params"}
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
        unknown = set(s) - {"skill", "args", "timeout", "on_timeout"}
        if unknown:
            errors.append(f"step {n}: unknown keys {', '.join(sorted(unknown))}")
        try:
            sub = skillkit.get(s["skill"])
        except SkillError:
            errors.append(f"step {n}: '{s['skill']}' is not a registered skill")
            continue
        if isinstance(sub, Composite):
            errors.append(f"step {n}: '{s['skill']}' is a composite; steps must be skills (no nesting)")
            continue
        if not sub.tool:
            errors.append(f"step {n}: '{sub.name}' is not offered to models, so a plan cannot call it")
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
        seq.append((sub.runs.name, tuple(sorted(lit))))
    for k in set(params) - used:
        warnings.append(f"parameter '{k}' is not used by any step")
    if errors:
        return None
    nearest = None
    for s in skillkit.REGISTRY.values():
        if isinstance(s, Composite) and s.name != p.name:
            other = [(skillkit.get(st.skill).runs.name, tuple(sorted((k, round(float(v), 3)) for k, v in st.args.items()
                                                                     if not (isinstance(v, str)))))
                     for st in s.steps]
            same = [a[0] for a in seq] == [b[0] for b in other]
            if same:
                nearest = (s.name, 0.0 if seq == other else 0.5)
                if seq == other:
                    errors.append(f"duplicate of composite '{s.name}' (same steps and arguments)")
    if len(seq) == 1:
        warnings.append("a one-step composite; a preset would do")
    return nearest
