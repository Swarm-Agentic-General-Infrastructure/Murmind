"""How different the agents' skill libraries and skill use are: genotypes, block distances, use entropy, division of labour.

A library is a genotype. Its genes are the learned skills it holds, and their blocks are the steps of
composites (through every level of nesting; a preset or a playbook is one block). Blocks and skills
are compared by content, not by name: `content_fingerprint` hashes a skill's canonical form, in which
the skills a composite runs are replaced by their own content fingerprints, so two skills with the
same steps under different names are the same gene, and a sub-composite shared by several skills
is the same block in each.

    d = diversity(libs, alive=alive)                       # a dict, see `diversity`
    SkillLibraries(..., diversity=True)                    # record() writes it as "diversity" (the default)

`diversity` draws pairs with its own random generator (seeded by the generation), so measuring changes
nothing else in a run.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter

import numpy as np

from murmind import skillkit


def _h(obj) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:12]


def _definition(name: str, libs=None) -> tuple[str, dict] | None:
    """(kind, definition) of a learned skill: from the libraries' pool, else the registry; None for a code skill."""
    rec = (getattr(libs, "pool", None) or {}).get(name) or {}
    if "definition" in rec and "kind" in rec:
        return rec["kind"], rec["definition"]
    try:
        r = dict(skillkit.to_dict(name))
    except (skillkit.SkillError, KeyError):
        return None
    kind = r.pop("kind")
    for k in ("name", "tool", "meta", "description"):
        r.pop(k, None)
    return kind, r


def _resolve(name: str) -> str:
    """A tool name's registered skill name (composites are called by tool or name)."""
    s = skillkit.REGISTRY.get(name) or next((x for x in skillkit.REGISTRY.values() if getattr(x, "tool", None) == name), None)
    return s.name if s is not None else name


class Fingerprints:
    """Content fingerprints of skills and their blocks, cached (one instance per measurement)."""

    def __init__(self, libs=None):
        self.libs = libs
        self._fp: dict[str, str] = {}
        self._blocks: dict[str, list[str]] = {}

    def skill(self, name: str, depth: int = 0) -> str:
        """The content fingerprint of a skill: a code skill is its name; a learned skill the hash of its canonical form."""
        name = _resolve(name)
        if name in self._fp:
            return self._fp[name]
        d = _definition(name, self.libs) if depth <= skillkit.MAX_DEPTH else None
        if d is None:
            fp = name  # a code skill (a primitive): its name is its content
            self._fp[name], self._blocks[name] = fp, []
            return fp
        kind, defn = d
        if kind == "composite":
            steps = [self._step(s, depth) for s in defn.get("steps", [])]
            loop = defn.get("loop")
            fp = _h(["composite", [b for b, _ in steps], defn.get("params", {})]
                    + ([skillkit.loop_short(loop)] if loop is not None else []))  # a loop is content
            blocks = [x for b, sub in steps for x in [b] + sub]
        elif kind == "playbook":
            fp = _h(["playbook", defn.get("instructions", "")])
            blocks = [fp]
        else:
            fp = _h([kind, {k: v for k, v in defn.items() if k not in ("expose",)}])
            blocks = [fp]
        self._fp[name], self._blocks[name] = fp, blocks
        return fp

    def _step(self, s: dict, depth: int) -> tuple[str, list[str]]:
        sub = self.skill(s["skill"], depth + 1)
        canon = {k: v for k, v in s.items() if k not in ("skill", "inno") and v not in (None, {}, [])}
        if canon.get("on_timeout") == "wake":
            canon.pop("on_timeout")
        if canon.get("repeat") == 1:
            canon.pop("repeat")
        if canon.get("on_fail") == "fail":
            canon.pop("on_fail")
        inner = list(self._blocks.get(_resolve(s["skill"]), []))
        if canon.get("alts"):
            alts = []
            for a in canon["alts"]:
                alts.append({**{k: v for k, v in a.items() if v not in (None, {}, [])}, "skill": self.skill(a["skill"], depth + 1)})
                inner += list(self._blocks.get(_resolve(a["skill"]), []))
            canon["alts"] = alts
        for k in ("when", "unless", "until"):
            if k in canon:
                canon[k] = sorted(canon[k])
        return _h(["step", sub, canon]), inner

    def blocks(self, name: str) -> list[str]:
        """The block fingerprints of a skill: its steps and, for composites it runs, theirs (with repeats)."""
        self.skill(name)
        return self._blocks[_resolve(name)]

    def library(self, lib, alleles: dict | None = None) -> str:
        """A library's genotype: the hash of its skills' content fingerprints and alleles (the order does not count)."""
        al = alleles or {}
        return _h(sorted([self.skill(s), sorted((al.get(s) or {}).items())] for s in set(lib)))


def content_fingerprint(name: str, libs=None) -> str:
    """The content fingerprint of one skill (see the module text)."""
    return Fingerprints(libs).skill(name)


def _entropy(counts) -> float:
    c = np.asarray([x for x in counts if x > 0], float)
    if not len(c):
        return 0.0
    p = c / c.sum()
    return float(-(p * np.log(p)).sum())


def _jaccard(a: Counter, b: Counter) -> float:
    """1 - |a & b| / |a | b| for multisets (0 for two empty ones)."""
    inter = sum((a & b).values())
    union = sum((a | b).values())
    return 0.0 if union == 0 else 1.0 - inter / union


def division_of_labour(m: np.ndarray) -> float:
    """I(agent; task) / H(task) of a count matrix agents x tasks (Gorelick, Bertram, Killeen and Fewell 2004):
    0 when every agent does the tasks in the same proportions, 1 when every task is done by agents that do nothing else."""
    m = np.asarray(m, float)
    tot = m.sum()
    if tot <= 0 or m.shape[1] < 2:
        return 0.0
    p = m / tot
    pa, pt = p.sum(1, keepdims=True), p.sum(0, keepdims=True)
    nz = p > 0
    mi = float((p[nz] * np.log(p[nz] / (pa @ pt)[nz])).sum())
    ht = _entropy(pt.ravel())
    return 0.0 if ht <= 0 else round(mi / ht, 6)


def _leaf_counts(usage: dict, fps: Fingerprints) -> Counter:
    """Calls per primitive: a call of a learned skill counts once for each primitive it runs."""
    from murmind.skilllearn.libraries import leaf_skills

    out = Counter()
    for name, n in usage.items():
        if not n:
            continue
        try:
            leaves = leaf_skills(name)
        except Exception:  # noqa: BLE001  no longer registered
            leaves = [name]
        for x in leaves:
            out[x] += n
    return out


def _allele_spread(lists, alleles, ids) -> float:
    """Mean coefficient of variation of a gene's parameter values across the agents that hold it (genes held by two
    or more, numeric parameters with a nonzero mean)."""
    cvs = []
    holders: dict[str, list[int]] = {}
    for a in ids:
        for g in lists[a]:
            holders.setdefault(g, []).append(a)
    for g, hs in holders.items():
        c = skillkit.REGISTRY.get(g)
        if len(hs) < 2 or not isinstance(c, skillkit.Composite):
            continue
        for k, p in c.params.items():
            if not isinstance(p.default, (int, float)):
                continue
            v = np.array([(alleles[a].get(g) or {}).get(k, p.default) for a in hs], float)
            m = abs(v.mean())
            if m > 1e-12:
                cvs.append(v.std() / m)
    return round(float(np.mean(cvs)), 6) if cvs else 0.0


def diversity(libs, alive=None, usage=None, pairs: int = 2000, seed: int | None = None) -> dict:
    """Diversity of a population's skill libraries and skill use.

    libs: SkillLibraries, or a list of libraries (lists of skill names) per agent. alive: which agents count (default
    all). usage: per agent {skill: calls} (default: from each SkillLibraries lineage's latest evidence; None for plain
    lists). pairs: most random pairs of agents for the mean block distance. seed: of the pair draw (default the
    libraries' generation).

    Returns {"agents", "genotypes" (distinct libraries by content), "genotype_entropy", "effective_genotypes" (exp of
    the entropy), "largest_genotype" (share of agents holding the most common library), "genes" (distinct learned
    skills by content), "blocks" (distinct blocks), "block_distance" (mean Jaccard distance between two agents'
    block multisets), "pairs", "allele_spread" (mean coefficient of variation of a gene's parameter values among its
    holders, from SkillLibraries.alleles)}, and with usage {"use_entropy" (mean entropy of an agent's calls per primitive),
    "dol" (division of labour over agents x primitives, see `division_of_labour`), "primitives" (calls per primitive)}.
    """
    pool = libs if not isinstance(libs, list) else None
    lists = libs.libs if pool is not None else libs
    n = len(lists)
    ids = np.arange(n) if alive is None else np.flatnonzero(np.asarray(alive, bool))
    fps = Fingerprints(pool)
    alleles = getattr(pool, "alleles", None)
    geno = [fps.library(lists[a], alleles[a] if alleles else None) for a in ids]
    bags = [Counter(b for s in lists[a] for b in [fps.skill(s)] + fps.blocks(s)) for a in ids]
    gc = Counter(geno)
    h = _entropy(list(gc.values()))
    out = {"agents": int(len(ids)), "genotypes": len(gc), "genotype_entropy": round(h, 6),
           "effective_genotypes": round(math.exp(h), 4) if len(ids) else 0.0,
           "largest_genotype": round(max(gc.values()) / len(ids), 4) if len(ids) else 0.0,
           "genes": len({fps.skill(s) for a in ids for s in lists[a]}),
           "blocks": len({b for bag in bags for b in bag})}
    k = len(ids)
    if k >= 2:
        g = getattr(pool, "generation", 0) if seed is None else seed
        rng = np.random.default_rng([int(g), 7919])
        total = k * (k - 1) // 2
        if total <= pairs:
            pr = [(i, j) for i in range(k) for j in range(i + 1, k)]
        else:
            i = rng.integers(k, size=pairs)
            j = (i + 1 + rng.integers(k - 1, size=pairs)) % k
            pr = list(zip(i.tolist(), j.tolist()))
        out["block_distance"] = round(float(np.mean([_jaccard(bags[i], bags[j]) for i, j in pr])), 6)
        out["pairs"] = len(pr)
    else:
        out["block_distance"], out["pairs"] = 0.0, 0
    out["allele_spread"] = _allele_spread(lists, alleles, ids) if alleles and any(alleles[a] for a in ids) else 0.0
    if usage is None and pool is not None:
        usage = []
        for a in range(n):
            ev = pool.lineage[a][-1] if pool.lineage[a] else None
            usage.append({s: u.calls for s, u in ev.usage.items()} if ev is not None else {})
    if usage is not None:
        leaf = [_leaf_counts(usage[a], fps) for a in ids]
        names = sorted({x for c in leaf for x in c})
        m = np.array([[c.get(x, 0) for x in names] for c in leaf], float) if names else np.zeros((len(ids), 0))
        ent = [_entropy(list(c.values())) for c in leaf if sum(c.values())]
        out["use_entropy"] = round(float(np.mean(ent)), 6) if ent else 0.0
        out["dol"] = division_of_labour(m) if len(names) else 0.0
        out["primitives"] = {x: int(v) for x, v in zip(names, m.sum(0))} if names else {}
    return out
