"""Categories of skills and conditions, and the rules of a training phase.

Every skill and condition has a category: "core" (the task's own actions and the agent's own state), "environment"
(reactions to the surroundings) or "social" (anything whose outcome depends on other agents: skills that act on
neighbors, conditions on neighbors, messages, skill transfer). Users may add more.

    tag("social", skills=["toward_carrier"], conditions=["carrier_in_sight"])
    skill_category("follow")            # tagged, else "social" for a code skill that reads `neighbors`
                                        # (or a sensor named neighbors), else "core";
                                        # a composite: the categories of its blocks and conditions (with references)
    categories_of(definition)           # the set of categories a definition uses

A phase (`PhaseRules`) limits what may enter the libraries:

    forbidden   categories no library may hold (adopt, add and transfers refuse them; offer drops base skills
                of these categories). The individual phase forbids "social".
    allowed     categories the edit operators may add or take away (insert, replace, delete, alternatives,
                conditions); a block may enter or leave only if everything it runs is of these categories
                (a composite: all its content). Blocks of other categories stay as they are: with allowed={"environment", "social"}
                the core blocks are never removed or replaced, only wrapped by conditions, given alternatives, or
                joined by new blocks.
    keep        conditions that blocks brought into the phase are kept (remove_cond only removes conditions added
                in this phase); so are the until conditions of loops brought into it.

Loops (a gene's whole backbone repeated, skillkit.composite's `loop`): wrap_loop may add only until conditions of
allowed categories; unwrap_loop takes the loop's conditions away, so each must be of an allowed category and not kept;
the blocks stay as they are either way. A loop's handlers (add_handler, remove_handler) are content like
alternatives: a handler may enter or leave only if its skill and its condition are of allowed categories, and the
handlers a loop brought into the phase are kept. max_loop_time bounds the max_time of new loops and, while the phase is set
(start_phase), the time cap of every loop (skillkit.MAX_LOOP_TIME).

    start_phase(libs, PhaseRules(forbidden={"social"}, allowed={"core", "environment"}))   # individual phase
    start_phase(libs, PhaseRules(allowed={"environment", "social"}))                      # group phase
"""

from __future__ import annotations

from dataclasses import dataclass, field

from murmind import skillkit

CATEGORIES = ["core", "environment", "social"]
_SKILLS: dict[str, str] = {}
_CONDS: dict[str, str] = {"neighbors_at_least": "social", "message_received": "social"}


def tag(category: str, skills=(), conditions=()) -> None:
    """Give skills and conditions (by name) a category (new categories are added to CATEGORIES)."""
    if category not in CATEGORIES:
        CATEGORIES.append(category)
    for s in skills:
        _SKILLS[s] = category
    for c in conditions:
        _CONDS[c] = category


def condition_category(text: str) -> str:
    """The category of a condition (its text, e.g. "crowded(k=3)", or an until text "c -> wake")."""
    name = text.split("->")[0].strip().split("(")[0].strip()
    return _CONDS.get(name, "core")


def _code_category(s) -> str:
    inputs = getattr(s, "inputs", None) or []
    def nbr(k: str) -> bool:
        kind, _, rest = k.partition(":")
        return kind == "neighbors" or (kind == "sensor" and rest.split(".")[0] == "neighbors")

    return "social" if any(nbr(str(k)) for k in inputs) else "core"


def categories_of(defn: dict, depth: int = 0, own: str | None = None) -> set:
    """The categories a composite definition ({"steps", ...}) uses: those of its blocks' skills (alternatives
    included, referenced composites through every level) and of their conditions."""
    out = set()
    for st in defn.get("steps", []):
        for o in [st] + list(st.get("alts") or []):
            out |= skill_categories(o["skill"], depth + 1)
            out |= {condition_category(c) for c in list(o.get("when") or []) + list(o.get("unless") or [])}
        out |= {condition_category(c) for c in st.get("until") or []}
    out |= {condition_category(c) for c in (defn.get("loop") or {}).get("until") or []}
    for h in (defn.get("loop") or {}).get("handle") or []:
        out |= skill_categories(h["skill"], depth + 1)
        if h.get("on") != "fail":
            out.add(condition_category(h["on"]))
    return out


def skill_categories(name: str, depth: int = 0) -> set:
    """The categories a skill uses: its tag; or, for a composite, those of its definition."""
    if name in _SKILLS:
        return {_SKILLS[name]}
    s = skillkit.REGISTRY.get(name) or next((x for x in skillkit.REGISTRY.values() if getattr(x, "tool", None) == name), None)
    if s is None or depth > skillkit.MAX_DEPTH:
        return {"core"}
    if isinstance(s, skillkit.Composite):
        return categories_of({"steps": [st.to_dict() for st in s.steps], "loop": s.loop}, depth) or {"core"}
    if isinstance(s, skillkit.Playbook):
        return set().union(*[skill_categories(u, depth + 1) for u in s.uses]) if s.uses else {"core"}
    base = getattr(s, "base", None)
    if base is not None and getattr(base, "name", None) and base.name != name:
        return skill_categories(base.name, depth + 1)
    return {_code_category(s)}


def skill_category(name: str) -> str:
    """One category for a skill: social if it uses anything social, else environment if it uses anything of the
    environment, else core (or its single tag)."""
    cats = skill_categories(name)
    for c in ("social", "environment"):
        if c in cats:
            return c
    return next(iter(cats)) if len(cats) == 1 else "core"


def length_of(d: dict, unit: str = "blocks", depth: int = 0) -> int:
    """The length of a composite definition: its top-level blocks, or the primitives one run goes through (every
    level expanded, repeats included: a parameter repeat counts its default; of a block's alternatives the longest)."""
    if unit == "blocks":
        return len(d.get("steps", []))
    params = d.get("params") or {}
    total = 0
    for s in d.get("steps", []):
        best = 1
        for k in [s["skill"]] + [a["skill"] for a in s.get("alts") or []]:
            c = skillkit.REGISTRY.get(k) or next((x for x in skillkit.REGISTRY.values()
                                                   if getattr(x, "tool", None) == k), None)
            if isinstance(c, skillkit.Composite) and depth < skillkit.MAX_DEPTH:
                sub = {"steps": [st.to_dict() for st in c.steps], "params": {n: {"default": p.default}
                                                                             for n, p in c.params.items()}}
                best = max(best, length_of(sub, unit, depth + 1))
        r = s.get("repeat", 1)
        if isinstance(r, str):
            p = params.get(r[1:])
            r = (p.get("default") if isinstance(p, dict) else getattr(p, "default", 1)) or 1
        total += best * int(r)
    return total


def definition_of(kind: str, d: dict) -> dict:
    """A proposal's definition as a composite-like dict (presets: their base skill; playbooks: what they use)."""
    if kind == "composite":
        return d
    if kind == "preset":
        return {"steps": [{"skill": d["base"]}]}
    if kind == "playbook":
        return {"steps": [{"skill": u} for u in d.get("uses", [])]}
    return {"steps": []}


def _homology(block: dict):
    from murmind.skilllearn.edits import homology

    return homology(block)


@dataclass
class PhaseRules:
    """See the module text. allowed None: every category."""

    allowed: set | None = None
    forbidden: set = field(default_factory=set)
    keep: bool = True
    frozen: dict = field(default_factory=dict)  # block homology -> conditions it had when the phase started
    max_blocks: int | None = None  # bounds of the composites made in this phase (None: the global ones, skillkit)
    max_alts: int | None = None
    max_conds: int | None = None
    max_repeat: int | None = None
    max_depth: int | None = None
    min_length: int | None = None  # length of a new composite, counted as `length`
    max_length: int | None = None
    length: str = "blocks"  # blocks (top-level blocks) | primitives (every level expanded, repeats included)
    max_loop_time: float | None = None  # simulated seconds: the most a loop's max_time may be, and its cap while set

    CAPS = ("max_blocks", "max_alts", "max_conds", "max_repeat", "max_depth", "min_length", "max_length")

    def __post_init__(self):
        self.allowed = None if self.allowed is None else set(self.allowed)
        self.forbidden = set(self.forbidden)
        for k in self.CAPS:
            v = getattr(self, k)
            if v is not None and (not isinstance(v, int) or isinstance(v, bool) or v < 1):
                raise ValueError(f"{k} must be a positive integer, got {v!r}")
        if self.length not in ("blocks", "primitives"):
            raise ValueError(f"length is counted as blocks or primitives, not {self.length!r}")
        v = self.max_loop_time
        if v is not None and (not isinstance(v, (int, float)) or isinstance(v, bool) or not v > 0 or v == float("inf")):
            raise ValueError(f"max_loop_time must be a positive number of seconds, got {v!r}")

    def may(self, category: str) -> bool:
        return category not in self.forbidden and (self.allowed is None or category in self.allowed)

    def blocks_cap(self) -> int:
        """The most blocks a gene may have in this phase."""
        caps = [skillkit.MAX_BLOCKS, self.max_blocks or skillkit.MAX_BLOCKS]
        if self.length == "blocks" and self.max_length is not None:
            caps.append(self.max_length)
        return min(caps)

    def over_caps(self, kind: str, d: dict) -> list[str]:
        """The phase's bounds a composite definition exceeds (empty: within them)."""
        if kind != "composite":
            return []
        st, out = d.get("steps", []), []
        if self.max_blocks is not None and len(st) > self.max_blocks:
            out.append(f"{len(st)} blocks, this phase allows {self.max_blocks}")
        if self.max_alts is not None and any(len(s.get("alts") or []) + 1 > self.max_alts for s in st):
            out.append(f"a block with more than {self.max_alts - 1} alternatives")
        if self.max_conds is not None and any(len(s.get(k) or []) > self.max_conds for s in st
                                              for k in ("when", "unless", "until")):
            out.append(f"a condition list longer than {self.max_conds}")
        if self.max_repeat is not None and any(isinstance(s.get("repeat", 1), int) and s.get("repeat", 1) > self.max_repeat
                                               for s in st):
            out.append(f"a repeat above {self.max_repeat}")
        if self.max_depth is not None:
            from murmind.skilllearn.libraries import _depth

            names = [k for s in st for k in [s["skill"]] + [a["skill"] for a in s.get("alts") or []]]
            if names and _depth(names) > self.max_depth:
                out.append(f"nesting deeper than {self.max_depth}")
        if self.max_loop_time is not None:
            times = [s.get("max_time") for s in st] + [(d.get("loop") or {}).get("max_time")]
            if any(isinstance(t, (int, float)) and t > self.max_loop_time for t in times):
                out.append(f"a loop time cap above {self.max_loop_time:g} s")
        if self.min_length is not None or self.max_length is not None:
            n = length_of(d, self.length)
            if self.max_length is not None and n > self.max_length:
                out.append(f"length {n} ({self.length}) above {self.max_length}")
            if self.min_length is not None and n < self.min_length:
                out.append(f"length {n} ({self.length}) below {self.min_length}")
        return out

    def refuses(self, kind: str, d: dict) -> list[str]:
        """The forbidden categories a proposal uses (empty: it may enter)."""
        return sorted(categories_of(definition_of(kind, d)) & self.forbidden)

    def permits(self, defn: dict, e: dict) -> bool:
        """Whether this phase allows edit `e` of a definition (murmind.skilllearn.edits.apply_edit)."""
        op, st = e.get("op"), defn["steps"]
        i = e.get("at")
        blk = st[i] if isinstance(i, int) and 0 <= i < len(st) else None

        def ok(n):  # every category the skill uses (a composite: all its content) may enter or leave
            return isinstance(n, str) and all(self.may(c) for c in skill_categories(n))

        if op == "insert":
            return ok((e.get("block") or {}).get("skill"))
        if op in ("delete", "replace"):
            if blk is None or not ok(blk["skill"]):
                return False
            return op == "delete" or ok((e.get("block") or {}).get("skill"))
        if op == "add_alt":
            a = e.get("alt") or {}
            return ok(a.get("skill")) and all(
                self.may(condition_category(c)) for c in list(a.get("when") or []) + list(a.get("unless") or []))
        if op == "remove_alt":
            k = e.get("index")
            alts = (blk or {}).get("alts") or []
            return isinstance(k, int) and 1 <= k <= len(alts) and ok(alts[k - 1]["skill"])
        if op in ("add_cond", "remove_cond") and e.get("slot") == "loop":
            c = e.get("cond")
            if not isinstance(c, str) or not self.may(condition_category(c)):
                return False
            return not (op == "remove_cond" and self.keep and c in self.frozen.get(LOOP_KEY, ()))
        if op == "wrap_loop":
            u = e.get("until") or []
            return isinstance(u, list) and all(isinstance(c, str) and self.may(condition_category(c)) for c in u)
        if op == "unwrap_loop":
            u = (defn.get("loop") or {}).get("until") or []
            hs = (defn.get("loop") or {}).get("handle") or []
            return all(self.may(condition_category(c)) and not (self.keep and c in self.frozen.get(LOOP_KEY, ()))
                       for c in u) and all(self.permits(defn, {"op": "remove_handler", "index": k}) for k in range(len(hs)))
        if op in ("add_cond", "remove_cond"):
            c = e.get("cond")
            if not isinstance(c, str) or not self.may(condition_category(c)):
                return False
            if op == "remove_cond" and self.keep and blk is not None and c in self.frozen.get(_key(blk), ()):
                return False
            return True
        if op in ("add_handler", "remove_handler"):
            if op == "add_handler":
                h = e
            else:
                hs = (defn.get("loop") or {}).get("handle") or []
                k = e.get("index")
                if not isinstance(k, int) or not 0 <= k < len(hs):
                    return False
                h = hs[k]
                if self.keep and handler_key(h) in self.frozen.get(HANDLE_KEY, ()):
                    return False
            on = h.get("on")
            return ok(h.get("skill")) and isinstance(on, str) and (on == "fail" or self.may(condition_category(on)))
        if op == "set_arg" and blk is not None:
            k = e.get("alt", 0)
            tgt = blk if not k else ((blk.get("alts") or [None] * k)[k - 1] or {})
            return ok(tgt.get("skill"))
        return True  # set_repeat, set_on_fail, set_max_time: regulation, no module enters or leaves


LOOP_KEY = "loop"  # PhaseRules.frozen: the until conditions of the loops brought into the phase
HANDLE_KEY = "handle"  # PhaseRules.frozen: the handlers of the loops brought into the phase


def handler_key(h: dict) -> str:
    return f"{h.get('on')}|{h.get('skill')}"


def _key(block: dict) -> str:
    return str(_homology(block))


def _conds(block: dict) -> set:
    out = set(block.get("when") or []) | set(block.get("unless") or []) | set(block.get("until") or [])
    for a in block.get("alts") or []:
        out |= set(a.get("when") or []) | set(a.get("unless") or [])
    return out


def start_phase(libs, rules: PhaseRules | None) -> PhaseRules | None:
    """Set the libraries' phase (None: no limits). With rules.keep, the conditions every block of every gene in the
    pool holds now are frozen: no edit of this phase removes them."""
    if rules is not None and rules.keep:
        from murmind.skilllearn.edits import definition

        frozen: dict = {}
        for name, rec in libs.pool.items():
            if rec.get("kind") != "composite" or name not in skillkit.REGISTRY:
                continue
            d = definition(name, libs)
            for b in d["steps"]:
                frozen.setdefault(_key(b), set()).update(_conds(b))
            frozen.setdefault(LOOP_KEY, set()).update((d.get("loop") or {}).get("until") or [])
            frozen.setdefault(HANDLE_KEY, set()).update(handler_key(h) for h in (d.get("loop") or {}).get("handle") or [])
        rules.frozen = {k: sorted(v) for k, v in frozen.items() if v}
    old = getattr(libs, "rules", None)
    if rules is not None and old is not None:  # bounds the phase leaves open stay those of the libraries
        for k in PhaseRules.CAPS + ("max_loop_time",):
            if getattr(rules, k) is None and getattr(old, k) is not None:
                setattr(rules, k, getattr(old, k))
    if rules is not None and rules.max_loop_time is not None:
        skillkit.set_limits(max_loop_time=rules.max_loop_time)
    libs.rules = rules
    return rules


def limits(**caps) -> PhaseRules | None:
    """Bounds of new composites as PhaseRules without categories (SkillLibraries(limits=...)); bounds above the
    global ones (skillkit.MAX_BLOCKS, ...) raise those too. None for no bounds."""
    caps = {k: v for k, v in caps.items() if v is not None}
    if not caps:
        return None
    up = {k: v for k, v in caps.items() if k in ("max_blocks", "max_alts", "max_conds", "max_repeat", "max_depth")
          and v > getattr(skillkit, k.upper())}
    if "max_loop_time" in caps:  # the cap of every loop while these libraries run
        up["max_loop_time"] = caps["max_loop_time"]
    if up:
        skillkit.set_limits(**up)
    return PhaseRules(**caps)
