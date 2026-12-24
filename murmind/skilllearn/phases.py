"""Categories of skills and conditions, and the rules of a training phase.

Every skill and condition has a category: "core" (the task's own actions and the agent's own state), "environment"
(reactions to the surroundings) or "social" (anything whose outcome depends on other agents: skills that act on
neighbors, conditions on neighbors, messages, skill transfer). Users may add more.

    tag("social", skills=["toward_carrier"], conditions=["carrier_in_sight"])
    skill_category("follow")            # tagged, else "social" for a code skill that reads `neighbors`, else "core";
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
                in this phase).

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
    return "social" if any(str(k).split(":")[0] == "neighbors" for k in inputs) else "core"


def categories_of(defn: dict, depth: int = 0, own: str | None = None) -> set:
    """The categories a composite definition ({"steps", ...}) uses: those of its blocks' skills (alternatives
    included, referenced composites through every level) and of their conditions."""
    out = set()
    for st in defn.get("steps", []):
        for o in [st] + list(st.get("alts") or []):
            out |= skill_categories(o["skill"], depth + 1)
            out |= {condition_category(c) for c in list(o.get("when") or []) + list(o.get("unless") or [])}
        out |= {condition_category(c) for c in st.get("until") or []}
    return out


def skill_categories(name: str, depth: int = 0) -> set:
    """The categories a skill uses: its tag; or, for a composite, those of its definition."""
    if name in _SKILLS:
        return {_SKILLS[name]}
    s = skillkit.REGISTRY.get(name) or next((x for x in skillkit.REGISTRY.values() if getattr(x, "tool", None) == name), None)
    if s is None or depth > skillkit.MAX_DEPTH:
        return {"core"}
    if isinstance(s, skillkit.Composite):
        return categories_of({"steps": [st.to_dict() for st in s.steps]}, depth) or {"core"}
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

    def __post_init__(self):
        self.allowed = None if self.allowed is None else set(self.allowed)
        self.forbidden = set(self.forbidden)

    def may(self, category: str) -> bool:
        return category not in self.forbidden and (self.allowed is None or category in self.allowed)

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
        if op in ("add_cond", "remove_cond"):
            c = e.get("cond")
            if not isinstance(c, str) or not self.may(condition_category(c)):
                return False
            if op == "remove_cond" and self.keep and blk is not None and c in self.frozen.get(_key(blk), ()):
                return False
            return True
        if op == "set_arg" and blk is not None:
            k = e.get("alt", 0)
            tgt = blk if not k else ((blk.get("alts") or [None] * k)[k - 1] or {})
            return ok(tgt.get("skill"))
        return True  # set_repeat, set_on_fail: regulation, no module enters or leaves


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
            for b in definition(name, libs)["steps"]:
                frozen.setdefault(_key(b), set()).update(_conds(b))
        rules.frozen = {k: sorted(v) for k, v in frozen.items() if v}
    libs.rules = rules
    return rules
