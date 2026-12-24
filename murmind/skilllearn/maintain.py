"""Keeping skill libraries diverse: self-adapted mutation rates, species and fitness sharing, protection of new
skills, acceptance of rare skills, and an archive of elites. All are off unless used.

    SelfAdapt(tau=0.3)                    operator: each agent's mutation scale (libs.mutation_scale) drifts
                                          log-normally and is inherited; Edit and Mutate multiply their rates by it
    SharedFitness(libs, threshold=0.5)    selection: scores divided by the size of the agent's species (agents
                                          whose libraries are within `threshold` block distance of a representative)
    libs.protect = k                      a new skill is kept from forgetting (Forget, value_forget) and from
                                          eviction for k records (generations, or windows of a continuous run)
    Rare(share=0.2)                       transfer acceptance: a skill held by less than `share` of the living
                                          agents (by content), then the rule `then`, if any
    Archive(libs, bins=(4, 4))            the best library of each cell of a descriptor grid (MAP-Elites);
                                          FromArchive(archive, p) seeds an agent's library from it

`record()` of SkillLibraries adds "maintenance" (species, mutation scales, archive cells) when one of them is on.
"""

from __future__ import annotations

from collections import Counter
from typing import Callable

import numpy as np

from murmind import registry, skillkit
from murmind.skilllearn.diversity import Fingerprints, _jaccard
from murmind.skilllearn.libraries import Tournament


# ---- self-adapted mutation rates ------------------------------------------------------------------------
class SelfAdapt:
    """Each agent's mutation scale (libs.mutation_scale, created at `init`) is multiplied by exp(tau * normal) when
    its library is varied, kept in [low, high]; children inherit their parent's scale. Put it first among the operators."""

    name = "self_adapt"

    def __init__(self, tau: float = 0.3, init: float = 1.0, low: float = 0.1, high: float = 10.0):
        self.tau, self.init, self.low, self.high = tau, init, low, high

    def __call__(self, libs, agent: int, rng) -> list[dict]:
        if libs.mutation_scale is None:
            libs.mutation_scale = np.full(libs.n, float(self.init))
        v = float(np.clip(libs.mutation_scale[agent] * np.exp(self.tau * rng.normal()), self.low, self.high))
        libs.mutation_scale[agent] = v
        return []


# ---- species and fitness sharing ------------------------------------------------------------------------
def bags(libs, ids) -> list[Counter]:
    """The block multiset of each agent's library (content fingerprints, as in diversity)."""
    fps = Fingerprints(libs)
    return [Counter(b for s in libs.libs[a] for b in [fps.skill(s)] + fps.blocks(s)) for a in ids]


def species(libs, threshold: float = 0.5, alive=None, previous: list | None = None) -> tuple[np.ndarray, list]:
    """Species of the agents (NEAT): each agent joins the first species whose representative's library is within
    `threshold` block distance of its own, else founds a new one. `previous`: representatives (block multisets) of
    the last call, tried first so species keep their numbers. Returns (species per agent, -1 for the dead;
    representatives)."""
    ids = np.arange(libs.n) if alive is None else np.flatnonzero(np.asarray(alive, bool))
    reps = list(previous or [])
    out = np.full(libs.n, -1, int)
    used = set()
    for a, bag in zip(ids.tolist(), bags(libs, ids)):
        for k, r in enumerate(reps):
            if _jaccard(bag, r) <= threshold:
                out[a] = k
                break
        else:
            reps.append(bag)
            out[a] = len(reps) - 1
        used.add(int(out[a]))
    # representatives of species with members only, renumbered in order
    keep = sorted(used)
    remap = {k: i for i, k in enumerate(keep)}
    out = np.array([remap[s] if s >= 0 else -1 for s in out.tolist()], int)
    return out, [reps[k] for k in keep]


class SharedFitness:
    """Selection with fitness sharing: an agent's score is divided by the size of its species (`species`), then
    `select` (default Tournament(3)) picks parents. Scores are shifted to be positive first. Sets libs.species."""

    name = "shared"

    def __init__(self, libs, threshold: float = 0.5, select: Callable | None = None):
        self.libs, self.threshold, self.select = libs, threshold, select or Tournament()
        self.reps: list = []

    def __call__(self, scores: np.ndarray, rng: np.random.Generator, alive: np.ndarray | None = None,
                 calls=None) -> np.ndarray:
        sp, self.reps = species(self.libs, self.threshold, alive, self.reps)
        self.libs.species = sp
        s = np.asarray(scores, float)
        live = sp >= 0
        s = s - (s[live].min() if live.any() else 0.0) + 1e-9
        size = np.bincount(sp[live], minlength=int(sp.max()) + 1 if live.any() else 0)
        shared = np.where(live, s / np.maximum(size[np.maximum(sp, 0)], 1), s)
        return self.select(shared, rng, alive) if calls is None else self.select(shared, rng, alive, calls=calls)

    def describe(self) -> dict:
        return {"selection": "shared", "threshold": self.threshold}


# ---- acceptance of rare skills --------------------------------------------------------------------------
class Rare:
    """Accept a skill that fewer than `share` of the living agents hold (negative frequency dependence: common
    skills stop spreading); with probability `common`, a common one too. `then`: a further acceptance rule
    (e.g. ValueAtLeast) the skill must also pass."""

    name = "rare"

    def __init__(self, share: float = 0.2, common: float = 0.0, then: Callable | None = None):
        self.share, self.common, self.then = float(share), float(common), then

    def __call__(self, tr, agent: int, message: dict, rng: np.random.Generator) -> bool:
        libs = tr.libs
        alive = getattr(tr, "alive", None)
        ids = range(libs.n) if alive is None else np.flatnonzero(np.asarray(alive, bool)).tolist()
        n = max(len(ids), 1)
        name = message.get("skill")
        fps = Fingerprints(libs)
        try:
            fp = fps.skill(name) if name in skillkit.REGISTRY else None
        except Exception:
            fp = None
        held = sum(1 for a in ids if name in libs.libs[a] or (fp is not None and any(fps.skill(s) == fp for s in libs.libs[a])))
        ok = held / n < self.share or rng.random() < self.common
        return bool(ok and (self.then is None or self.then(tr, agent, message, rng)))

    def describe(self) -> dict:
        return {"accept": "rare", "share": self.share, "common": self.common}


# ---- archive of elites ----------------------------------------------------------------------------------
def genes_blocks(libs, agent: int) -> tuple[float, float]:
    """Default descriptor: learned skills held, and mean blocks per learned skill."""
    fps = Fingerprints(libs)
    lib = libs.libs[agent]
    return float(len(lib)), float(np.mean([len(fps.blocks(s)) or 1 for s in lib])) if lib else 0.0


class Archive:
    """MAP-Elites: the best-scoring library (with its alleles) of each cell of a grid over `descriptor(libs, agent)
    -> tuple` (default genes_blocks), `bins` cells per axis over `ranges` (default (0, max_skills) and (0, 16)).
    update(scores, alive) after each generation or window; the archived skills stay registered (libs.held)."""

    def __init__(self, libs, bins=(4, 4), ranges=None, descriptor: Callable | None = None):
        self.libs, self.bins = libs, tuple(int(b) for b in bins)
        self.ranges = [tuple(r) for r in (ranges or [(0, libs.max_skills), (0, skillkit.MAX_BLOCKS)])]
        self.descriptor = descriptor or genes_blocks
        self.cells: dict[tuple, dict] = {}
        libs.archive = self

    def cell(self, d) -> tuple:
        return tuple(int(np.clip((x - lo) / max(hi - lo, 1e-9) * b, 0, b - 1))
                     for x, (lo, hi), b in zip(d, self.ranges, self.bins))

    def update(self, scores, alive=None) -> int:
        """Put each living agent's library in its cell when it beats the cell's elite. Returns the cells changed."""
        scores = np.asarray(scores, float)
        changed = 0
        for a in range(self.libs.n):
            if (alive is not None and not alive[a]) or not self.libs.libs[a]:
                continue
            c = self.cell(self.descriptor(self.libs, a))
            e = self.cells.get(c)
            if e is None or scores[a] > e["score"]:
                self.cells[c] = {"score": float(scores[a]), "library": list(self.libs.libs[a]),
                                 "alleles": {g: dict(v) for g, v in self.libs.alleles[a].items()},
                                 "generation": self.libs.generation}
                changed += 1
        return changed

    def held(self) -> set:
        return {s for e in self.cells.values() for s in e["library"]}

    def sample(self, rng) -> dict | None:
        if not self.cells:
            return None
        keys = sorted(self.cells)
        return self.cells[keys[int(rng.integers(len(keys)))]]

    def state_dict(self) -> dict:
        return {"cells": [[list(k), v] for k, v in sorted(self.cells.items())]}

    def load_state_dict(self, d: dict) -> None:
        self.cells = {tuple(k): dict(v) for k, v in d["cells"]}


class FromArchive:
    """With probability `p`, an agent's library becomes a copy of a random elite of `archive` (with its alleles)."""

    name = "from_archive"

    def __init__(self, archive: Archive, p: float = 0.05):
        self.archive, self.p = archive, p

    def __call__(self, libs, agent: int, rng) -> list[dict]:
        if rng.random() >= self.p:
            return []
        e = self.archive.sample(rng)
        if e is None:
            return []
        for s in list(libs.libs[agent]):
            libs.remove(agent, s)
        for s in e["library"]:
            if s in skillkit.REGISTRY and libs.add(agent, s) and e["alleles"].get(s):
                libs.set_allele(agent, s, e["alleles"][s])
        return [{"op": self.name, "agent": agent, "added": list(libs.libs[agent])}]


def maintenance_record(libs, alive=None) -> dict:
    """The "maintenance" part of a record: species, mutation scales, archive cells."""
    ids = np.arange(libs.n) if alive is None else np.flatnonzero(np.asarray(alive, bool))
    out = {}
    if libs.species is not None:
        sp = libs.species[libs.species >= 0]
        c = Counter(sp.tolist())
        out["species"] = len(c)
        out["largest_species"] = round(max(c.values()) / len(sp), 4) if len(sp) else 0.0
    if libs.mutation_scale is not None and len(ids):
        m = libs.mutation_scale[ids]
        out["mutation_scale"] = {"mean": round(float(m.mean()), 4), "min": round(float(m.min()), 4),
                                 "max": round(float(m.max()), 4)}
    if libs.archive is not None:
        sc = [e["score"] for e in libs.archive.cells.values()]
        out["archive"] = {"cells": len(sc), "best": round(max(sc), 4) if sc else None}
    return out


for _k, _o in (("operator", SelfAdapt), ("operator", FromArchive), ("transfer_accept", Rare)):
    registry.register(_k, _o.name, _o, description=(_o.__doc__ or "").strip().split("\n")[0])
