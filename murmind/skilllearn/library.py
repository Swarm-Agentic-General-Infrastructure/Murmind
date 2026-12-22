"""The skill library: versioned skills with where they came from, how they did and how much they are used.

Every proposal that enters the library becomes an entry (name, version, status, provenance, scene
descriptor, evaluation results, usage). Statuses: candidate (validated, not yet evaluated),
admitted (registered, offered to controllers), rejected (failed validation or evaluation),
retired (was admitted; removed for lack of use or for doing worse). A new proposal under a
taken name becomes the next version of it.

Composites may use other skills of the library, composites included. Their steps name skills, so
when a skill they use is admitted in a new version, they run the new version. A skill that admitted
composites use is not retired while they are registered (retire returns False and notes why);
retire them first.

Saved as JSON lines in the format of `skillkit.save_library`: admitted skills are ordinary preset,
composite and playbook lines, with the library's record under meta["library"], so
`skillkit.load_library` registers them; the other entries are "library_entry" lines, which skillkit
skips. `export_skills` / `import_skills` write and read the same entries as Agent Skills folders
(murmind.skilllearn.skillmd).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable

from murmind import skillkit
from murmind.skilllearn.evaluation import ABResult
from murmind.skilllearn.evidence import Evidence
from murmind.skilllearn.proposals import Check, SkillProposal, validate

STATUSES = ("candidate", "admitted", "rejected", "retired")


def registered_entry(name: str):
    """The registered skill or playbook of that name, or None."""
    return skillkit.PLAYBOOKS.get(name) or skillkit.REGISTRY.get(name)


@dataclass
class Entry:
    proposal: SkillProposal
    version: int = 1
    status: str = "candidate"
    evals: list = field(default_factory=list)  # ABResult.to_dict() rows
    usage: dict = field(default_factory=lambda: {"calls": 0, "successes": 0, "failures": 0, "last_seen": None})
    notes: list = field(default_factory=list)  # validation messages, status changes

    @property
    def name(self) -> str:
        return self.proposal.name

    @property
    def tool(self) -> str:
        return self.proposal.name

    def admitted_scenes(self) -> list[dict]:
        """Scenes where an evaluation admitted it."""
        return [e["scene"] for e in self.evals if e.get("admitted")]

    def record(self) -> dict:
        return {"version": self.version, "status": self.status, "provenance": self.proposal.provenance,
                "scene": self.proposal.scene, "tags": self.proposal.tags, "evals": self.evals, "usage": self.usage,
                "notes": self.notes}


class SkillLibrary:
    def __init__(self):
        self.entries: dict[str, list[Entry]] = {}

    # ---- entries ----------------------------------------------------------------------------------
    def current(self, name: str) -> Entry | None:
        v = self.entries.get(name)
        return v[-1] if v else None

    def __iter__(self):
        return (v[-1] for v in self.entries.values())

    def with_status(self, status: str) -> list[Entry]:
        return [e for e in self if e.status == status]

    def add(self, proposal: SkillProposal, check: Check | None = None, **validate_kw) -> Entry:
        """Add a proposal (validated here unless a Check is given); rejected ones are kept as rejected."""
        prev = self.current(proposal.name)
        replace = prev is not None and prev.status == "admitted"
        if check is None and proposal.kind == "playbook":
            validate_kw.setdefault("existing", [e.proposal for e in self if e.proposal.kind == "playbook"
                                                and e.status in ("candidate", "admitted")])
        check = check if check is not None else validate(proposal, replace=replace, **validate_kw)
        e = Entry(proposal, (prev.version + 1) if prev else 1)
        e.status = "candidate" if check.ok else "rejected"
        e.notes += [f"invalid: {x}" for x in check.errors] + [f"warning: {x}" for x in check.warnings]
        self.entries.setdefault(proposal.name, []).append(e)
        return e

    def add_eval(self, result: ABResult | dict) -> Entry:
        d = result.to_dict() if isinstance(result, ABResult) else dict(result)
        e = self.current(d["proposal"])
        if e is None:
            raise KeyError(f"no library entry '{d['proposal']}'")
        e.evals.append(d)
        return e

    def admit(self, name: str, rule: Callable[[Entry], bool] | None = None) -> bool:
        """Admit the current version if `rule(entry)` (default: some evaluation admitted it) and register it."""
        e = self.current(name)
        if e is None or e.status not in ("candidate", "retired"):
            return False
        ok = rule(e) if rule is not None else bool(e.admitted_scenes())
        if not ok:
            e.status = "rejected"
            e.notes.append("rejected: no evaluation admitted it")
            return False
        e.status = "admitted"
        e.proposal.register(meta={"library": e.record()})
        return True

    def retire(self, name: str, reason: str = "") -> bool:
        """Retire an admitted skill and unregister it. A skill that registered composites use stays (False)."""
        e = self.current(name)
        if e is None or e.status != "admitted":
            return False
        dep = skillkit.dependents(name) if registered_entry(name) is not None else []
        if dep:
            note = f"kept: used by {', '.join(dep)}" + (f" (would retire: {reason})" if reason else "")
            if not e.notes or e.notes[-1] != note:
                e.notes.append(note)
            return False
        e.status = "retired"
        e.notes.append(f"retired: {reason}" if reason else "retired")
        if registered_entry(name) is not None:
            skillkit.unregister(name)
        return True

    # ---- usage and retirement ---------------------------------------------------------------------
    def observe(self, ev: Evidence, time: float | None = None) -> None:
        """Count calls, successes and failures of admitted skills in new evidence. For a playbook, a call is a
        decision whose model input held its full text, and the usage also counts how often it was offered and read."""
        for e in self.with_status("admitted"):
            if e.proposal.kind == "playbook":
                c = ev.playbooks.get(e.name)
                if c is None:
                    continue
                for k, key in (("calls", "shown"), ("offered", "offered"), ("read", "read")):
                    e.usage[k] = e.usage.get(k, 0) + c.get(key, 0)
                e.usage["last_seen"] = time if time is not None else e.usage["last_seen"]
                continue
            u = ev.usage.get(e.tool)
            if u is None:
                continue
            e.usage["calls"] += u.calls
            e.usage["successes"] += sum(1 for s in u.success if s)
            e.usage["failures"] += sum(1 for s in u.success if s is False)
            e.usage["last_seen"] = time if time is not None else e.usage["last_seen"]

    def sweep(self, policy: Callable[[Entry], str | None] | None = None) -> list[str]:
        """Retire admitted skills for which `policy(entry)` gives a reason (default: `default_retirement()`)."""
        policy = policy or default_retirement()
        out = []
        for e in self.with_status("admitted"):
            reason = policy(e)
            if reason and self.retire(e.name, reason):
                out.append(e.name)
        return out

    # ---- checkpoints (murmind.checkpoint) ----------------------------------------------------------
    def state_dict(self) -> dict:
        """Every version of every entry. Registered skills are in the skill registry, which a world checkpoint saves."""
        return {"entries": [[{"proposal": e.proposal.to_dict(), "version": e.version, "status": e.status,
                              "evals": e.evals, "usage": e.usage, "notes": e.notes} for e in v]
                            for v in self.entries.values()]}

    def load_state_dict(self, d: dict) -> None:
        self.entries = {}
        for versions in d["entries"]:
            for r in versions:
                e = Entry(SkillProposal.from_dict(r["proposal"]), r["version"], r["status"], list(r["evals"]),
                          dict(r["usage"]), list(r["notes"]))
                self.entries.setdefault(e.name, []).append(e)

    # ---- files --------------------------------------------------------------------------------------
    def save(self, path: str) -> None:
        with open(path, "w") as f:
            for versions in self.entries.values():
                for e in versions:
                    if e.status == "admitted" and e is versions[-1] and registered_entry(e.name) is not None:
                        reg = registered_entry(e.name)
                        reg.meta = {**reg.meta, "library": e.record()}
                        d = skillkit.to_dict(e.name)
                        d["meta"]["library"]["proposal"] = e.proposal.to_dict()
                    else:
                        d = {"kind": "library_entry", "proposal": e.proposal.to_dict(), "library": e.record()}
                    f.write(json.dumps(d, default=float) + "\n")

    @staticmethod
    def load(path: str, register: bool = True) -> SkillLibrary:
        """Read a library file; admitted skills are registered (unless register=False), composites after the skills
        of the file they use."""
        lib = SkillLibrary()
        admitted = []
        with open(path) as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                rec = d["library"] if d["kind"] == "library_entry" else d["meta"]["library"]
                prop = SkillProposal.from_dict(d["proposal"] if d["kind"] == "library_entry" else rec["proposal"])
                e = Entry(prop, rec["version"], rec["status"], rec.get("evals", []), rec.get("usage", {}), rec.get("notes", []))
                lib.entries.setdefault(prop.name, []).append(e)
                if register and e.status == "admitted":
                    admitted.append(e)
        for e in skillkit.dependency_order(admitted, _definition):
            e.proposal.register(meta={"library": e.record()})
        return lib

    def export_skills(self, path: str, kinds: tuple = ("playbook",), statuses: tuple | None = ("admitted", "candidate")
                      ) -> list[str]:
        """Write the current version of each skill of these kinds (all: KINDS) and statuses (None: all) as an Agent
        Skills folder under `path` (murmind.skilllearn.skillmd); returns the folders."""
        from pathlib import Path

        from murmind.skilllearn.skillmd import export_entry

        Path(path).mkdir(parents=True, exist_ok=True)
        out = []
        for e in self:
            if e.proposal.kind in kinds and (statuses is None or e.status in statuses):
                out.append(str(export_entry(e.proposal, e.record(), path)))
        return out

    def import_skills(self, path: str, keep_status: bool = True, **validate_kw) -> list[Entry]:
        """Read Agent Skills folders (a folder of them, one folder, or a SKILL.md file), also hand-written ones.
        Skills exported as admitted come back admitted and registered (with keep_status); every other skill is
        added as a new proposal and validated (candidate or rejected)."""
        from murmind.skilllearn.skillmd import read_entry, skill_folders

        out = []
        read = [read_entry(f) for f in skill_folders(path)]
        read.sort(key=lambda x: not (keep_status and x[1] and x[1].get("status") == "admitted"))  # admitted first
        read = skillkit.dependency_order(read, lambda x: _definition(x[0]))  # composites after the skills they use
        for prop, rec, notes in read:
            if keep_status and rec and rec.get("status") == "admitted":
                e = Entry(prop, rec.get("version", 1), "admitted", rec.get("evals", []), rec.get("usage", {}),
                          rec.get("notes", []) + notes)
                if registered_entry(prop.name) is not None:
                    skillkit.unregister(prop.name, force=True)  # replaced right away
                prop.register(meta={"library": e.record()})
                self.entries.setdefault(prop.name, []).append(e)
            else:
                e = self.add(prop, **validate_kw)
                e.notes += notes
            out.append(e)
        return out

    def table(self) -> list[dict]:
        """One row per skill (current version): status, version, scene, evaluations, usage."""
        return [{"name": e.name, "kind": e.proposal.kind, "version": e.version, "status": e.status, "scene": e.proposal.scene,
                 "admitted_in": e.admitted_scenes(), "evals": len(e.evals), "calls": e.usage.get("calls", 0)} for e in self]


def _definition(x) -> dict:
    """An entry's or proposal's name, kind and steps, for skillkit.dependency_order."""
    p = x.proposal if isinstance(x, Entry) else x
    return {"name": p.name, "kind": p.kind, "steps": (p.definition or {}).get("steps", []) if p.kind == "composite" else []}


def default_retirement(min_calls: int = 1, after_sweeps: int = 2, max_failure: float = 0.5) -> Callable[[Entry], str | None]:
    """Retire a skill that failed more than `max_failure` of its decided calls, or that has had fewer than
    `min_calls` calls by the `after_sweeps`-th sweep since its admission, or whose latest evaluation no
    longer admits it."""
    seen: dict[tuple, int] = {}

    def policy(e: Entry) -> str | None:
        k = (e.name, e.version)
        seen[k] = seen.get(k, 0) + 1
        u = e.usage
        decided = u.get("successes", 0) + u.get("failures", 0)
        if decided and u.get("failures", 0) / decided > max_failure:
            return f"failed {u['failures']} of {decided} calls"
        if seen[k] >= after_sweeps and u.get("calls", 0) < min_calls:
            return f"{u.get('calls', 0)} calls in {seen[k]} sweeps"
        if e.evals and e.evals[-1].get("admitted") is False and e.evals[-1].get("scene") in e.admitted_scenes():
            return "latest evaluation in a scene where it was admitted did not admit it"
        return None

    return policy
