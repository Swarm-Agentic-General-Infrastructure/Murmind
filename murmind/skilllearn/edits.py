"""Editing genes: the genetic operators on the blocks of composite skills (murmind.genes).

A gene's definition is {"steps": [block, ...], "params": {...}}, a list of blocks, so every edit is a list
operation (a looped gene also has "loop": {"repeat", "until", "max_time"}, see skillkit.composite). `apply_edit(definition, edit)` returns the edited definition (a new dict); an edit is a dict:

    {"op": "insert", "at": i, "block": {...}}             a new block before position i (len: at the end)
    {"op": "delete", "at": i}                            remove block i (a gene keeps at least one block)
    {"op": "replace", "at": i, "block": {...}}            a new block in place of block i
    {"op": "set_arg", "at": i, "key": k, "value": v}      a literal argument of block i (alt: of its alternative)
    {"op": "add_cond", "at": i, "slot": s, "cond": c}     s: when, unless (of the block's own skill, or "alt": k)
    {"op": "remove_cond", "at": i, "slot": s, "cond": c}  or until ("cond", "cond -> fail", "cond -> wake")
    {"op": "set_repeat", "at": i, "repeat": n}            n: an integer or "$param"
    {"op": "add_alt", "at": i, "alt": {"skill", "args", "when", "unless"}}
    {"op": "remove_alt", "at": i, "index": k}             k >= 1 (0 is the block's own skill)
    {"op": "set_on_fail", "at": i, "on_fail": "fail" | "next" | "wake"}
    {"op": "wrap_loop", "until": [c, ...], "max_time": s}   the whole backbone repeated as one cycle ("repeat":
                                                         "inf" unless given), until a condition holds or s seconds
    {"op": "unwrap_loop"}                                  the backbone runs once again
    {"op": "set_max_time", "max_time": s}                  the loop's time cap (with "at": i, block i's)
    {"op": "add_cond", "slot": "loop", "cond": c}          a loop until condition (remove_cond: take one away)
    {"op": "add_handler", "on": c | "fail", "skill": s, "args": {}}   a handler of the loop: on condition c (or a
                                                         failed block) skill s runs and the loop goes on (murmind.genes)
    {"op": "remove_handler", "index": k}                   take handler k (from 0) away

New blocks (insert, replace) get a fresh innovation number (`inno`); edits of a block's regulation keep
its number, so the edited block stays homologous to its ancestor. A block without a number is known by
its coding part (skill and arguments). `crossover(a, b, rng)` cuts two genes at a block they share (by
innovation number or coding part) and joins the head of one to the tail of the other.

Operators of SkillLibraries (`op(libs, agent, rng) -> events`), each with its own probability:

    Edit        a random edit of one of the agent's genes (or a copy of it, `keep=True`: duplication and
                divergence); the child replaces the parent in the agent's library
    Mutate      a random change of one parameter value of one gene (an allele, SkillLibraries.set_allele)
    Crossover   genes of the agent recombined with homologous genes of a mate (another agent)
    Extract     a run of blocks that two of the agent's genes share becomes a gene of its own, referenced by both
    Revise      a model reads a gene whose observed value is below its reference (SkillValue) and returns edits

Every edited gene is validated (murmind.skilllearn.proposals.validate) and enters the pool through
SkillLibraries.adopt, so a gene with the same content as one already there is that one.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from typing import Callable

import numpy as np

from murmind import registry, skillkit
from murmind.skilllearn.proposals import SkillProposal

EDIT_OPS = ("insert", "delete", "replace", "set_arg", "add_cond", "remove_cond", "set_repeat", "add_alt", "remove_alt",
            "set_on_fail", "wrap_loop", "unwrap_loop", "set_max_time")
LOOP_OPS = ("wrap_loop", "unwrap_loop", "set_max_time", "loop_until")  # Edit kinds of loops (weight `loops`)
HANDLER_OPS = ("add_handler", "remove_handler")  # handlers of loops (murmind.skilllearn.handlers)
ABORT_KINDS = ("until", "loop_until")  # Edit kinds that add a condition ending a block or a loop


class EditError(ValueError):
    pass


def definition(name: str, libs=None) -> dict:
    """A composite's definition {"steps", "params"} (from the libraries' pool, else the registry)."""
    rec = (getattr(libs, "pool", None) or {}).get(name) or {}
    if rec.get("kind") == "composite" and "definition" in rec:
        d = copy.deepcopy(rec["definition"])
    else:
        r = skillkit.to_dict(name)
        if r["kind"] != "composite":
            raise EditError(f"'{name}' is not a composite")
        d = {"steps": copy.deepcopy(r["steps"]), "params": copy.deepcopy(r["params"])}
        if r.get("loop") is not None:
            d["loop"] = copy.deepcopy(r["loop"])
    d["steps"] = [skillkit.Step(**s).to_dict() for s in d["steps"]]
    d.setdefault("params", {})
    if d.get("loop") is None:
        d.pop("loop", None)
    return d


def coding_key(block: dict) -> str:
    """What a block does, without its regulation: its skill and arguments."""
    return hashlib.sha1(json.dumps([block["skill"], block.get("args") or {}], sort_keys=True, default=str).encode()).hexdigest()[:10]


def homology(block: dict):
    """The key that aligns a block with its relatives: its innovation number, else its coding part."""
    return block["inno"] if block.get("inno") is not None else coding_key(block)


def _block(b: dict) -> dict:
    if not isinstance(b, dict) or "skill" not in b:
        raise EditError(f"a block is a dict with a skill, got {b!r}")
    return skillkit.Step(**{k: v for k, v in b.items()}).to_dict()


def _at(steps, e, end=False) -> int:
    i = e.get("at")
    hi = len(steps) if end else len(steps) - 1
    if not isinstance(i, int) or isinstance(i, bool) or not 0 <= i <= hi:
        raise EditError(f"block position {i!r} is not in 0..{hi}")
    return i


def apply_edit(defn: dict, e: dict, new_inno: Callable[[], int] | None = None) -> dict:
    """The definition after one edit (see the module text); raises EditError if the edit does not apply."""
    d = copy.deepcopy(defn)
    st = d["steps"]
    op = e.get("op")
    fresh = new_inno or (lambda: None)
    if op == "insert":
        b = _block(e.get("block"))
        b["inno"] = fresh()
        st.insert(_at(st, e, end=True), b)
    elif op == "delete":
        if len(st) <= 1:
            raise EditError("a gene keeps at least one block")
        del st[_at(st, e)]
    elif op == "replace":
        i = _at(st, e)
        b = _block(e.get("block"))
        b["inno"] = fresh()
        st[i] = b
    elif op == "set_arg":
        i = _at(st, e)
        k = e.get("alt", 0)
        tgt = st[i] if not k else _alt(st[i], k)
        tgt.setdefault("args", {})[e["key"]] = e["value"]
    elif op in ("add_cond", "remove_cond") and e.get("slot") == "loop":
        cond = e.get("cond")
        if d.get("loop") is None or not isinstance(cond, str):
            raise EditError("a loop condition edit needs a looped gene and cond (text)")
        lp = skillkit.loop_dict(d["loop"])
        if op == "add_cond":
            if cond in lp["until"]:
                raise EditError(f"the loop already has until {cond}")
            lp["until"].append(cond)
        else:
            if cond not in lp["until"]:
                raise EditError(f"the loop has no until {cond}")
            lp["until"].remove(cond)
        d["loop"] = skillkit.loop_short(lp)
    elif op == "wrap_loop":
        if d.get("loop") is not None:
            raise EditError("the gene is a loop already")
        until, mt = list(e.get("until") or []), e.get("max_time")
        if not all(isinstance(c, str) for c in until):
            raise EditError("wrap_loop: until is a list of condition texts")
        d["loop"] = skillkit.loop_short({"repeat": e.get("repeat", skillkit.INF), "until": until, "max_time": mt})
    elif op == "unwrap_loop":
        if d.get("loop") is None:
            raise EditError("the gene is not a loop")
        del d["loop"]
    elif op == "set_max_time":
        mt = e.get("max_time")
        if e.get("at") is not None:
            st[_at(st, e)]["max_time"] = mt
        else:
            if d.get("loop") is None:
                raise EditError("set_max_time without a block (at) needs a looped gene")
            lp = skillkit.loop_dict(d["loop"])
            lp["max_time"] = mt
            d["loop"] = skillkit.loop_short(lp)
    elif op in ("add_cond", "remove_cond"):
        i = _at(st, e)
        slot, cond = e.get("slot"), e.get("cond")
        if slot not in ("when", "unless", "until") or not isinstance(cond, str):
            raise EditError("a condition edit needs slot (when, unless, until) and cond (text)")
        k = e.get("alt", 0)
        if slot == "until" and k:
            raise EditError("until belongs to the block, not to an alternative")
        tgt = st[i] if not k else _alt(st[i], k)
        lst = list(tgt.get(slot) or [])
        if op == "add_cond":
            if cond in lst:
                raise EditError(f"block {i} already has {slot} {cond}")
            lst.append(cond)
        else:
            if cond not in lst:
                raise EditError(f"block {i} has no {slot} {cond}")
            lst.remove(cond)
        tgt[slot] = lst
    elif op == "set_repeat":
        i = _at(st, e)
        st[i]["repeat"] = e.get("repeat")
    elif op == "add_alt":
        i = _at(st, e)
        a = e.get("alt")
        if not isinstance(a, dict) or "skill" not in a:
            raise EditError("add_alt needs alt: {skill, args, when, unless}")
        st[i]["alts"] = list(st[i].get("alts") or []) + [{k: v for k, v in a.items() if k in ("skill", "args", "when", "unless")}]
    elif op == "remove_alt":
        i = _at(st, e)
        k = e.get("index")
        alts = list(st[i].get("alts") or [])
        if not isinstance(k, int) or not 1 <= k <= len(alts):
            raise EditError(f"block {i} has no alternative {k!r}")
        del alts[k - 1]
        st[i]["alts"] = alts
    elif op == "set_on_fail":
        i = _at(st, e)
        st[i]["on_fail"] = e.get("on_fail")
    elif op in HANDLER_OPS:
        if d.get("loop") is None:
            raise EditError(f"{op} needs a looped gene")
        lp = skillkit.loop_dict(d["loop"])
        if op == "add_handler":
            on, sk = e.get("on"), e.get("skill")
            if not isinstance(on, str) or not isinstance(sk, str):
                raise EditError("add_handler needs on (a condition or \"fail\") and skill")
            if any(h["on"] == on for h in lp["handle"]):
                raise EditError(f"the loop has a handler on {on} already")
            if len(lp["handle"]) >= skillkit.MAX_HANDLERS:
                raise EditError(f"the loop has {skillkit.MAX_HANDLERS} handlers")
            lp["handle"].append({"on": on, "skill": sk, **({"args": dict(e["args"])} if e.get("args") else {})})
        else:
            k = e.get("index")
            if not isinstance(k, int) or isinstance(k, bool) or not 0 <= k < len(lp["handle"]):
                raise EditError(f"the loop has no handler {k!r}")
            del lp["handle"][k]
        d["loop"] = skillkit.loop_short(lp)
    else:
        raise EditError(f"unknown edit {op!r}; edits: {', '.join(EDIT_OPS + HANDLER_OPS)}")
    d["steps"] = [skillkit.Step(**s).to_dict() for s in st]  # defaults dropped again
    return d


def _alt(b: dict, k) -> dict:
    alts = b.get("alts") or []
    if not isinstance(k, int) or not 1 <= k <= len(alts):
        raise EditError(f"no alternative {k!r}")
    return alts[k - 1]


def crossover(a: dict, b: dict, rng: np.random.Generator) -> dict | None:
    """One-point crossover at a homologous block: a's blocks before it, then b's from it on (None if they share none).
    Parameters: a's, then b's that a lacks."""
    ka = [homology(s) for s in a["steps"]]
    kb = [homology(s) for s in b["steps"]]
    common = [k for k in dict.fromkeys(ka) if k in kb]
    if not common:
        return None
    k = common[int(rng.integers(len(common)))]
    i, j = ka.index(k), kb.index(k)
    steps = copy.deepcopy(a["steps"][:i] + b["steps"][j:])
    if steps == a["steps"] or steps == b["steps"] or len(steps) > skillkit.MAX_BLOCKS:
        return None
    params = {**copy.deepcopy(b.get("params") or {}), **copy.deepcopy(a.get("params") or {})}
    used = set(re.findall(r"\$([A-Za-z_][A-Za-z0-9_]*)", json.dumps(steps)))
    return {"steps": steps, "params": {p: v for p, v in params.items() if p in used}}


# ---- entering the libraries ---------------------------------------------------------------------------
def next_inno(libs) -> int:
    """A fresh innovation number (kept by the libraries, saved in their checkpoints)."""
    n = libs.inno
    libs.inno = n + 1
    return n


def _child_name(parent: str, libs) -> str:
    base = re.sub(r"_v\d+$", "", parent)
    k = libs.edits + 1
    libs.edits = k
    return f"{base}_v{k}"[: libs.max_name]


def adopt_definition(libs, agent: int, defn: dict, parent: str | None, op: str, description: str = "") -> str | None:
    """Validate and register an edited definition (SkillLibraries.adopt); its name, or None if it is invalid."""
    desc = description or (skillkit.get(parent).description if parent else "") or "An edited skill."
    p = SkillProposal("composite", _child_name(parent or "gene", libs), desc, defn)
    return libs.adopt(p, agent, op)


def replace_in_library(libs, agent: int, parent: str | None, child: str, keep: bool = False) -> bool:
    """Put child in the agent's library in place of parent (or next to it, keep=True); the allele carries over for
    the parameters the child has."""
    if child == parent or child in libs.libs[agent]:
        return False
    al = libs.allele(agent, parent) if parent and parent in libs.libs[agent] else {}
    if parent and not keep and parent in libs.libs[agent]:
        libs.remove(agent, parent)
    if not libs.add(agent, child):
        return False
    c = skillkit.get(child)
    al = {k: v for k, v in al.items() if k in c.params}
    if al:
        libs.set_allele(agent, child, al)
    return True


def genes_of(libs, agent: int) -> list[str]:
    """The composites in an agent's library."""
    return [s for s in libs.libs[agent] if isinstance(skillkit.REGISTRY.get(s), skillkit.Composite)]


# ---- random edits ---------------------------------------------------------------------------------------
class Edit:
    """With probability `p`, one random edit of one of the agent's genes (see the module text). `weights`: edit kind
    -> weight. `skills`: fn(libs, agent) -> skill names that may enter (default: the agent's offered skills).
    `conditions`: condition texts that may be added (default: every registered condition, with default parameters).
    `keep`: the parent stays (duplication, then divergence of the copy). `tries`: attempts before giving up.
    `loops`: weight of each loop edit (wrap_loop, unwrap_loop, set_max_time, a loop until condition; 0, the default,
    none). A wrapped loop repeats without a count, with a condition drawn from `conditions` (half of the time) and
    the time cap `loop_time` (default skillkit.MAX_LOOP_TIME); set_max_time halves or doubles the cap.
    `prefer_handle`: the odds of handling over ending. An edit that would add an until condition to a looped gene (of a
    block or of the loop) adds, with probability prefer_handle / (1 + prefer_handle), a handler on that condition
    instead: a skill drawn from `skills` runs when it holds and the loop goes on. 0, the default, never (no random
    draw). `max_handlers`: the most handlers such an edit leaves a loop with."""

    name = "edit"
    WEIGHTS = {"insert": 1.0, "delete": 1.0, "add_cond": 2.0, "remove_cond": 1.0, "set_repeat": 1.0, "add_alt": 1.0,
               "remove_alt": 0.5, "until": 1.0}

    def __init__(self, p: float = 0.1, weights: dict | None = None, skills: Callable | None = None,
                 conditions: list[str] | None = None, keep: bool = False, tries: int = 5, name: str | None = None,
                 max_repeat: int = 8, allowed=None, compress_on_full: bool = False, loops: float = 0.0,
                 loop_time: float | None = None, prefer_handle: float = 0.0, max_handlers: int = 2):
        self.allowed = None if allowed is None else set(allowed)  # categories it may add or remove (phases)
        self.prefer_handle, self.max_handlers = float(prefer_handle), int(max_handlers)
        self.compress_on_full = compress_on_full  # a full gene makes room by moving a repeated part into a sub-gene
        self.p, self.weights = p, dict(weights or self.WEIGHTS)
        self.skills, self.conditions, self.keep, self.tries = skills, conditions, keep, tries
        self.name = name or ("duplicate" if keep else self.name)
        self.max_repeat = max_repeat
        self.loop_time = loop_time
        if loops > 0:
            self.weights.update({k: float(loops) for k in LOOP_OPS if k not in (weights or {})})

    def _loop_time(self, libs) -> float:
        cap = skillkit.MAX_LOOP_TIME
        rules = _rules(self, libs)
        if rules is not None and getattr(rules, "max_loop_time", None) is not None:
            cap = min(cap, rules.max_loop_time)
        return min(self.loop_time, cap) if self.loop_time is not None else cap

    def _skills(self, libs, agent) -> list[str]:
        if self.skills is not None:
            out = list(self.skills(libs, agent))
        else:
            out = [s for s in libs.offer(agent) if s not in skillkit.PLAYBOOKS]
        rules = _rules(self, libs)
        if rules is not None:
            from murmind.skilllearn.phases import skill_categories

            out = [s for s in out if all(rules.may(c) for c in skill_categories(s))]
        return out

    def _conditions(self, libs=None) -> list[str]:
        from murmind.conditions import PREDICATES

        out = list(self.conditions) if self.conditions is not None else sorted(PREDICATES)
        rules = _rules(self, libs)
        if rules is not None:
            from murmind.skilllearn.phases import condition_category

            out = [c for c in out if rules.may(condition_category(c))]
        return out

    def propose(self, defn: dict, libs, agent: int, rng) -> dict | None:
        """One random edit that applies to this definition, or None."""
        st = defn["steps"]
        kinds = list(self.weights)
        w = np.array([self.weights[k] for k in kinds], float)
        kind = kinds[int(rng.choice(len(kinds), p=w / w.sum()))]
        i = int(rng.integers(len(st)))
        skills, conds = self._skills(libs, agent), self._conditions(libs)
        lp = defn.get("loop")
        if kind in ABORT_KINDS and self.prefer_handle > 0 and lp is not None and conds \
                and rng.random() < self.prefer_handle / (1.0 + self.prefer_handle):
            return self._handler(defn, skills, conds, rng)
        if kind == "insert" and skills:
            return {"op": "insert", "at": int(rng.integers(len(st) + 1)), "block": {"skill": skills[int(rng.integers(len(skills)))]}}
        if kind == "delete" and len(st) > 1:
            return {"op": "delete", "at": i}
        if kind == "add_cond" and conds:
            return {"op": "add_cond", "at": i, "slot": ("when", "unless")[int(rng.integers(2))],
                    "cond": conds[int(rng.integers(len(conds)))]}
        if kind == "until" and conds:
            return {"op": "add_cond", "at": i, "slot": "until", "cond": conds[int(rng.integers(len(conds)))]}
        if kind == "remove_cond":
            have = [(s, c) for s in ("when", "unless", "until") for c in st[i].get(s) or []]
            if have:
                s, c = have[int(rng.integers(len(have)))]
                return {"op": "remove_cond", "at": i, "slot": s, "cond": c}
        if kind == "set_repeat" and not isinstance(st[i].get("repeat", 1), str):
            r = int(st[i].get("repeat", 1))
            n = max(1, min(self.max_repeat, r + (1 if r == 1 else int(rng.choice([-1, 1])) * max(1, r // 2))))
            if n != r:
                return {"op": "set_repeat", "at": i, "repeat": n}
        if kind == "add_alt" and skills and len(st[i].get("alts") or []) + 1 < skillkit.MAX_ALTS:
            return {"op": "add_alt", "at": i, "alt": {"skill": skills[int(rng.integers(len(skills)))]}}
        if kind == "remove_alt" and st[i].get("alts"):
            return {"op": "remove_alt", "at": i, "index": int(rng.integers(len(st[i]["alts"]))) + 1}
        if kind == "wrap_loop" and lp is None:
            until = [conds[int(rng.integers(len(conds)))]] if conds and rng.random() < 0.5 else []
            return {"op": "wrap_loop", "until": until, "max_time": self._loop_time(libs)}
        if kind == "unwrap_loop" and lp is not None:
            return {"op": "unwrap_loop"}
        if kind == "set_max_time" and lp is not None:
            cur = skillkit.loop_dict(lp)["max_time"] or self._loop_time(libs)
            new = round(min(cur * (0.5 if rng.random() < 0.5 else 2.0), self._loop_time(libs)), 3)
            if new != cur:
                return {"op": "set_max_time", "max_time": new}
        if kind == "loop_until" and lp is not None and conds:
            have = skillkit.loop_dict(lp)["until"]
            c = conds[int(rng.integers(len(conds)))]
            if c in have:
                return {"op": "remove_cond", "slot": "loop", "cond": c}
            if len(have) < skillkit.MAX_CONDS:
                return {"op": "add_cond", "slot": "loop", "cond": c}
        return None

    def _handler(self, defn: dict, skills: list, conds: list, rng) -> dict | None:
        """A handler on a random condition the loop has none on yet, running a random skill without a loop."""
        from murmind.genes import looped

        have = skillkit.loop_dict(defn["loop"])["handle"]
        if len(have) >= min(self.max_handlers, skillkit.MAX_HANDLERS):
            return None
        free = [c for c in conds if all(h["on"] != c for h in have)]
        hs = [s for s in skills if not looped(s)]
        if not free or not hs:
            return None
        return {"op": "add_handler", "on": free[int(rng.integers(len(free)))], "skill": hs[int(rng.integers(len(hs)))]}

    def __call__(self, libs, agent: int, rng) -> list[dict]:
        scale = getattr(libs, "mutation_scale", None)  # per-agent factors, if the libraries keep them
        if rng.random() >= self.p * (float(scale[agent]) if scale is not None else 1.0):
            return []
        own = genes_of(libs, agent)
        if not own:
            return []
        parent = own[int(rng.integers(len(own)))]
        defn = definition(parent, libs)
        rules = _rules(self, libs)
        for _ in range(self.tries):
            e = self.propose(defn, libs, agent, rng)
            if e is None or (rules is not None and not rules.permits(defn, e)):
                continue
            try:
                child = fit_edit(libs, agent, defn, e, rules, self.compress_on_full, parent)
            except EditError:
                continue
            name = adopt_definition(libs, agent, child, parent, self.name)
            if name is not None and replace_in_library(libs, agent, parent, name, self.keep):
                return [{"op": self.name, "agent": agent, "added": name, "from": parent, "edit": e}]
        return []


def _rules(op, libs):
    """The phase rules an operator follows: the libraries' (libs.rules), narrowed by the operator's own `allowed`."""
    r = getattr(libs, "rules", None) if libs is not None else None
    allowed = getattr(op, "allowed", None)
    if allowed is None:
        return r
    from murmind.skilllearn.phases import PhaseRules

    if r is None:
        return PhaseRules(allowed=allowed)
    import dataclasses

    return dataclasses.replace(r, allowed=allowed if r.allowed is None else allowed & r.allowed)


# ---- room in a full gene --------------------------------------------------------------------------------
def blocks_cap(rules) -> int:
    """The most blocks a gene may have: the phase's bound, else the global one (skillkit.MAX_BLOCKS)."""
    return rules.blocks_cap() if rules is not None else skillkit.MAX_BLOCKS


def _content(b: dict) -> str:
    return json.dumps({k: v for k, v in b.items() if k != "inno"}, sort_keys=True, default=str)


def compress(libs, agent: int, defn: dict, avoid: int | None = None, name: str | None = None):
    """Make room in a gene without losing content: a run of blocks that repeats in it (or that another gene of the
    agent's library also has) becomes a sub-gene, referenced by one block in its place. The run never spans the
    gap before block `avoid` (where something is to go in). Returns (definition, positions: old block -> new
    block) or None when nothing repeats."""
    st = defn["steps"]
    keys = [_content(b) for b in st]
    n = len(st)
    best = None  # (saved, length, starts)

    def clear(i, L):
        return avoid is None or not (i < avoid < i + L)

    for L in range(n // 2, 1, -1):  # repeated inside the gene: every occurrence goes
        for i in range(n - L + 1):
            seg = keys[i: i + L]
            starts, j = [], 0
            while j <= n - L:
                if keys[j: j + L] == seg and clear(j, L):
                    starts.append(j)
                    j += L
                else:
                    j += 1
            if len(starts) >= 2 and (best is None or len(starts) * (L - 1) > best[0]):
                best = (len(starts) * (L - 1), L, starts)
    if best is None:  # shared with another gene of the agent
        other_keys = [[_content(b) for b in definition(g, libs)["steps"]] for g in genes_of(libs, agent) if g != name]
        for L in range(n - 1, 1, -1):
            for i in range(n - L + 1):
                seg = keys[i: i + L]
                if clear(i, L) and any(ok[j: j + L] == seg for ok in other_keys for j in range(len(ok) - L + 1)):
                    best = (L - 1, L, [i])
                    break
            if best is not None:
                break
    if best is None:
        return None
    _, L, starts = best
    seg = copy.deepcopy(st[starts[0]: starts[0] + L])
    refs = sorted(set(re.findall(r"\$([A-Za-z_][A-Za-z0-9_]*)", json.dumps(seg))))
    params = {p: defn["params"][p] for p in refs if p in defn.get("params", {})}
    sub = adopt_definition(libs, agent, {"steps": seg, "params": params}, None, "compress",
                           "Part of " + (name or "a skill") + ".")
    if sub is None:
        return None
    ref = skillkit.Step(**{"skill": sub, "args": {p: f"${p}" for p in params}, "inno": next_inno(libs)}).to_dict()
    out, pos, i = [], [], 0
    while i < n:
        if i in starts:
            pos += [len(out)] * L
            out.append(copy.deepcopy(ref))
            i += L
        else:
            pos.append(len(out))
            out.append(copy.deepcopy(st[i]))
            i += 1
    return {"steps": out, "params": copy.deepcopy(defn.get("params", {}))}, pos


def fit_edit(libs, agent: int, defn: dict, e: dict, rules=None, compress_on_full: bool = False,
             name: str | None = None) -> dict:
    """apply_edit; an insertion into a gene that is full (blocks_cap) either makes room by `compress` (with
    compress_on_full) or is refused (EditError). Nothing else of the gene is taken out to make room."""
    cap = blocks_cap(rules)
    if e.get("op") == "insert" and len(defn["steps"]) >= cap:
        at = e.get("at")
        if not compress_on_full or not isinstance(at, int):
            raise EditError(f"the gene is full ({cap} blocks)")
        packed = compress(libs, agent, defn, avoid=at, name=name)
        if packed is None or len(packed[0]["steps"]) >= cap:
            raise EditError(f"the gene is full ({cap} blocks) and has no repeated part to move into a sub-gene")
        d2, pos = packed
        e = {**e, "at": len(d2["steps"]) if at >= len(pos) else pos[at]}
        return apply_edit(d2, e, lambda: next_inno(libs))
    return apply_edit(defn, e, lambda: next_inno(libs))


class Mutate:
    """With probability `p`, change one numeric parameter of one of the agent's genes: an allele (no new skill).
    Bounded parameters move by a normal step of `sigma` times their range; unbounded ones are multiplied by
    exp(sigma * normal); integers round, and move by at least one."""

    name = "mutate"

    def __init__(self, p: float = 0.1, sigma: float = 0.2):
        self.p, self.sigma = p, sigma

    def __call__(self, libs, agent: int, rng) -> list[dict]:
        if rng.random() >= self.p:
            return []
        cand = [(g, k, q) for g in genes_of(libs, agent) for k, q in skillkit.get(g).params.items()
                if isinstance(q.default, (int, float)) and q.kind not in ("neighbor", "object")]
        if not cand:
            return []
        g, k, q = cand[int(rng.integers(len(cand)))]
        v = float(libs.allele(agent, g).get(k, q.default))
        lo = q.low if isinstance(q.low, (int, float)) else -np.inf
        hi = q.high if isinstance(q.high, (int, float)) else np.inf
        scale = getattr(libs, "mutation_scale", None)  # per-agent factors, if the libraries keep them
        sig = self.sigma * (float(scale[agent]) if scale is not None else 1.0)
        if np.isfinite(lo) and np.isfinite(hi):
            new = v + sig * (hi - lo) * rng.normal()
        else:
            new = v * float(np.exp(sig * rng.normal())) if v != 0 else sig * rng.normal()
        if q.integer and int(round(new)) == int(round(v)):
            new = v + (1 if rng.random() < 0.5 else -1)
        out = libs.set_allele(agent, g, {k: new})
        return [{"op": self.name, "agent": agent, "gene": g, "param": k, "value": out.get(k, q.default)}]


def random_mate(libs, agent: int, rng) -> int | None:
    """Another agent that holds a gene (uniform among them)."""
    pool = [a for a in range(libs.n) if a != agent and genes_of(libs, a)]
    return pool[int(rng.integers(len(pool)))] if pool else None


class Crossover:
    """With probability `p`, recombine with a mate (`mate(libs, agent, rng) -> agent or None`, default random_mate): one
    of the agent's genes and a homologous gene of the mate are cut at a shared block and joined (`crossover`); when
    none is homologous and `swap` > 0, with that probability a gene of the mate the agent lacks joins its library."""

    name = "crossover"

    def __init__(self, p: float = 0.1, mate: Callable | None = None, swap: float = 0.0):
        self.p, self.mate, self.swap = p, mate or random_mate, swap

    def __call__(self, libs, agent: int, rng) -> list[dict]:
        if rng.random() >= self.p:
            return []
        m = self.mate(libs, agent, rng)
        if m is None:
            return []
        mine, theirs = genes_of(libs, agent), genes_of(libs, m)
        pairs = []
        for g in mine:
            dg = definition(g, libs)
            kg = {homology(s) for s in dg["steps"]}
            for h in theirs:
                if h != g:
                    dh = definition(h, libs)
                    if kg & {homology(s) for s in dh["steps"]}:
                        pairs.append((g, dg, h, dh))
        if pairs:
            g, dg, h, dh = pairs[int(rng.integers(len(pairs)))]
            child = crossover(dg, dh, rng) if rng.random() < 0.5 else crossover(dh, dg, rng)
            if child is not None:
                name = adopt_definition(libs, agent, child, g, self.name)
                if name is not None and replace_in_library(libs, agent, g, name):
                    return [{"op": self.name, "agent": agent, "mate": m, "added": name, "from": [g, h]}]
            return []
        new = [h for h in theirs if h not in mine]
        if new and self.swap > 0 and rng.random() < self.swap:
            h = new[int(rng.integers(len(new)))]
            if libs.add(agent, h):
                al = libs.allele(m, h)
                if al:
                    libs.set_allele(agent, h, al)
                return [{"op": self.name, "agent": agent, "mate": m, "added": h}]
        return []


class Extract:
    """With probability `p`, a run of at least `min_len` blocks that two of the agent's genes share (same content, by
    position) becomes a gene of its own; both genes reference it instead (the agent's library holds the rewritten
    genes; the shared gene enters the pool, and the library when `hold`)."""

    name = "extract"

    def __init__(self, p: float = 0.1, min_len: int = 2, hold: bool = False):
        self.p, self.min_len, self.hold = p, min_len, hold

    @staticmethod
    def _key(b: dict) -> str:
        return json.dumps({k: v for k, v in b.items() if k != "inno"}, sort_keys=True, default=str)

    def __call__(self, libs, agent: int, rng) -> list[dict]:
        if rng.random() >= self.p:
            return []
        own = genes_of(libs, agent)
        defs = {g: definition(g, libs) for g in own}
        best = None
        for x in range(len(own)):
            for y in range(x + 1, len(own)):
                a, b = [self._key(s) for s in defs[own[x]]["steps"]], [self._key(s) for s in defs[own[y]]["steps"]]
                for i in range(len(a)):
                    for j in range(len(b)):
                        n = 0
                        while i + n < len(a) and j + n < len(b) and a[i + n] == b[j + n]:
                            n += 1
                        if n >= self.min_len and (best is None or n > best[0]) and not (n == len(a) or n == len(b)):
                            best = (n, own[x], i, own[y], j)
        if best is None:
            return []
        n, g1, i, g2, j = best
        seg = copy.deepcopy(defs[g1]["steps"][i: i + n])
        refs = sorted(set(re.findall(r"\$([A-Za-z_][A-Za-z0-9_]*)", json.dumps(seg))))
        params = {p: defs[g1]["params"][p] for p in refs if p in defs[g1]["params"]}
        shared = adopt_definition(libs, agent, {"steps": seg, "params": params}, None, self.name,
                                  "Shared part of " + ", ".join([g1, g2]) + ".")
        if shared is None:
            return []
        out = [{"op": self.name, "agent": agent, "added": shared, "from": [g1, g2]}]
        for g, at in ((g1, i), (g2, j)):
            d = defs[g]
            ref = {"skill": shared, "args": {p: f"${p}" for p in params}, "inno": next_inno(libs)}
            d2 = {"steps": d["steps"][:at] + [skillkit.Step(**ref).to_dict()] + d["steps"][at + n:], "params": d["params"]}
            name = adopt_definition(libs, agent, d2, g, self.name)
            if name is not None and replace_in_library(libs, agent, g, name):
                out.append({"op": self.name, "agent": agent, "added": name, "from": g})
        if self.hold:
            libs.add(agent, shared)
        return out


# ---- edits proposed by a model --------------------------------------------------------------------------
REVISE_TEMPLATE = """You improve one skill of a robot. A skill is a list of blocks run left to right (→). A block runs a skill; [c] runs it only when condition c holds, [!c] only when c does not hold; (a | b) tries a, then b if a is held back or fails; ×n repeats the block up to n times; [until c] ends the block as soon as c holds ("-> wake" stops the skill and asks the robot's controller instead).

The skill, with its blocks numbered from 0:
{gene}

How it went: {stats}

Skills a block may run:
{skills}

Conditions:
{conditions}

Answer with one JSON object: {{"edits": [...]}}, at most {max_edits} edits, applied in order. Each edit is one of:
{{"op": "insert", "at": i, "block": {{"skill": s, "args": {{}}}}}}, {{"op": "delete", "at": i}}, {{"op": "replace", "at": i, "block": {{...}}}},
{{"op": "add_cond", "at": i, "slot": "when" | "unless" | "until", "cond": c}}, {{"op": "remove_cond", "at": i, "slot": ..., "cond": c}},
{{"op": "set_repeat", "at": i, "repeat": n}}, {{"op": "add_alt", "at": i, "alt": {{"skill": s, "when": [c]}}}}, {{"op": "remove_alt", "at": i, "index": k}}."""

LOOP_HELP = """
A skill may also run its blocks as one cycle, again and again, until a condition holds or a time cap (seconds) is up, then the robot's controller is asked: {{"op": "wrap_loop", "until": [c], "max_time": s}}, {{"op": "unwrap_loop"}}, {{"op": "set_max_time", "max_time": s}}, {{"op": "add_cond", "slot": "loop", "cond": c}}, {{"op": "remove_cond", "slot": "loop", "cond": c}}. The time cap is at most {cap:g} s."""


def _edit_schema(ops) -> dict:
    return {"type": "object", "required": ["edits"], "properties": {"edits": {"type": "array", "items": {
        "type": "object", "required": ["op"], "properties": {"op": {"enum": list(ops)}}}}}}


EDIT_SCHEMA = _edit_schema(EDIT_OPS[:10])
LOOP_EDIT_SCHEMA = _edit_schema(EDIT_OPS)


def numbered(name: str) -> str:
    """A gene's blocks one per line, numbered."""
    from murmind.genes import block_text

    from murmind.genes import loop_text

    c = skillkit.get(name)
    head = f"{c.tool or c.name}({', '.join(c.params)})"
    out = head + "\n" + "\n".join(f"  {i}: {block_text(s)}" for i, s in enumerate(c.steps))
    if c.loop is not None:
        out += "\n  the blocks above run as one cycle, again and again:" + loop_text(c.loop)
    return out


class Revise:
    """A model edits a gene whose observed value is below its reference (SkillValue.worse; with `always`, any gene).
    backend: a callable prompt -> text, or a ModelBackend (as LLMSummarizer). The answer's edits are applied in order;
    an edit that does not apply is dropped; the result is validated and replaces the gene in the agent's library.
    With probability `p` per call; at most `max_edits` edits. Every revision is a model call: `every` keeps a robot's
    revisions at least that many records (generations or windows) apart; each event carries model_calls: 1, counted
    per operator in the records."""

    name = "revise"

    def __init__(self, backend, p: float = 1.0, max_edits: int = 3, template: str = REVISE_TEMPLATE, always: bool = False,
                 skills: Callable | None = None, model: str | None = None, max_tokens: int = 512, allowed=None,
                 compress_on_full: bool = False, every: int = 0, loops: bool = False):
        self.allowed = None if allowed is None else set(allowed)  # categories it may add or remove (phases)
        self.compress_on_full = compress_on_full  # as Edit's
        self.loops = loops  # the prompt also offers the loop edits (wrap_loop, unwrap_loop, set_max_time)
        self.every = int(every)
        self.revised: dict[int, int] = {}  # agent -> libs.windows at its last revision
        self.backend, self.p, self.max_edits, self.template, self.always = backend, p, max_edits, template, always
        self.skills, self.model, self.max_tokens = skills, model, max_tokens
        self.calls = 0
        self.last_prompt = None

    def state_dict(self) -> dict:
        return {"calls": self.calls, **({"revised": {str(a): w for a, w in self.revised.items()}} if self.revised else {})}

    def load_state_dict(self, d: dict) -> None:
        self.calls = int(d["calls"])
        self.revised = {int(a): int(w) for a, w in d.get("revised", {}).items()}

    def ask(self, prompt: str) -> str:
        if not hasattr(self.backend, "submit"):
            return self.backend(prompt)
        from murmind.inference import Request

        t = self.backend.submit(Request(-1, prompt, self.max_tokens, submit_time=0.0, model=self.model,
                                        schema=LOOP_EDIT_SCHEMA if self.loops else EDIT_SCHEMA))
        self.backend.drain(0.0)
        return t.text or ""

    def prompt(self, libs, agent: int, gene: str) -> str:
        from murmind.genes import vocabulary

        v = libs.value.of(agent, gene) if getattr(libs, "value", None) is not None else None
        stats = ("no record yet" if v is None else
                 f"called {v['calls']:g} times, good outcome after {v['hits']:g} of them"
                 + (f" (rate {v['rate']:.2f}; its first skill alone: {v['reference']:.2f})" if v["rate"] is not None
                    and v["reference"] is not None else ""))
        names = list(self.skills(libs, agent)) if self.skills is not None else [s for s in libs.offer(agent)
                                                                                 if s not in skillkit.PLAYBOOKS]
        rules = _rules(self, libs)
        conds = None
        if rules is not None:
            from murmind.conditions import PREDICATES
            from murmind.skilllearn.phases import condition_category, skill_categories

            names = [s for s in names if all(rules.may(c) for c in skill_categories(s))]
            conds = [c for c in PREDICATES if rules.may(condition_category(c))]
        skills = "\n".join(f"- {s}: {skillkit.get(s).description}" for s in names if s != gene)
        out = self.template.format(gene=numbered(gene), stats=stats, skills=skills,
                                   conditions="\n".join(f"- {x}" for x in vocabulary(conds)), max_edits=self.max_edits)
        if self.loops:
            cap = skillkit.MAX_LOOP_TIME
            if rules is not None and getattr(rules, "max_loop_time", None) is not None:
                cap = min(cap, rules.max_loop_time)
            out += LOOP_HELP.format(cap=cap)
        return out

    def __call__(self, libs, agent: int, rng) -> list[dict]:
        if rng.random() >= self.p:
            return []
        val = getattr(libs, "value", None)
        cand = [g for g in genes_of(libs, agent) if self.always or (val is not None and val.worse(agent, g))]
        if not cand:
            return []
        if self.every and libs.windows - self.revised.get(agent, -self.every) < self.every:
            return []
        gene = cand[int(rng.integers(len(cand)))]
        self.calls += 1
        self.revised[agent] = libs.windows
        self.last_prompt = pr = self.prompt(libs, agent, gene)
        try:
            ans = json.loads(_json_part(self.ask(pr)))
            edits = list(ans.get("edits") or [])[: self.max_edits]
        except (ValueError, AttributeError, TypeError):
            return [{"op": self.name, "model_calls": 1, "agent": agent, "gene": gene, "error": "no edits"}]
        d, done = definition(gene, libs), []
        rules = _rules(self, libs)
        for e in edits:
            if rules is not None and (not isinstance(e, dict) or not rules.permits(d, e)):
                continue
            try:
                d = fit_edit(libs, agent, d, e, rules, self.compress_on_full, gene)
                done.append(e)
            except (EditError, TypeError, KeyError, skillkit.SkillError):
                continue
        if not done:
            return [{"op": self.name, "model_calls": 1, "agent": agent, "gene": gene, "error": "no edit applied"}]
        name = adopt_definition(libs, agent, d, gene, self.name)
        if name is None or not replace_in_library(libs, agent, gene, name):
            return [{"op": self.name, "model_calls": 1, "agent": agent, "gene": gene, "rejected": True, "edits": done}]
        return [{"op": self.name, "model_calls": 1, "agent": agent, "added": name, "from": gene, "edits": done}]


def _json_part(text: str) -> str:
    a, b = text.find("{"), text.rfind("}")
    return text[a: b + 1] if a >= 0 and b > a else text


for _o in (Edit, Mutate, Crossover, Extract, Revise):
    registry.register("operator", _o.__name__.lower(), _o, description=(_o.__doc__ or "").strip().split("\n")[0])
