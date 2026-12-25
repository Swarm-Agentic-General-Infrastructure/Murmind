"""Skills as Agent Skills folders (SKILL.md), for sharing, review and editing by hand.

One folder per skill, named like the skill (Agent Skills names: lowercase letters, digits and single
hyphens, at most 64 characters; Murmind's underscores become hyphens):

    relay-the-goal/
        SKILL.md               YAML frontmatter (name, description, metadata) and a markdown body
        assets/murmind.json    the Murmind proposal and library record (kind, definition, provenance,
                               scene, evaluations, usage), for an exact round trip

The body of a playbook is its instructions. A preset or composite gets a short body describing its
definition; the definition itself is in assets/murmind.json. Murmind's metadata goes under the spec's
`metadata` map (string values) with keys prefixed "murmind.": kind, name, version, status, uses,
scene, provenance, eval.

A hand-written SKILL.md (no assets/murmind.json) is read as a playbook: the body is its
instructions, `murmind.uses` (space-separated) or else the registered tools it names are its uses.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from murmind import skillkit
from murmind.skilllearn.proposals import SkillProposal

MAX_NAME, MAX_DESCRIPTION = 64, 1024  # Agent Skills limits
PREFIX = "murmind."
SPEC_NAME = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")


def spec_name(name: str) -> str:
    """Murmind name -> Agent Skills name (lowercase, hyphens, no doubles, at most 64 characters)."""
    s = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return s[:MAX_NAME].rstrip("-") or "skill"


def murmind_name(name: str) -> str:
    """Agent Skills name -> Murmind name (hyphens become underscores)."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


# ---- frontmatter ----------------------------------------------------------------------------------
_PLAIN = re.compile(r"^[a-z][a-z0-9_.\-]*$")
_YAML_WORDS = {"true", "false", "yes", "no", "on", "off", "null", "y", "n"}


def _q(s) -> str:
    s = str(s)
    if _PLAIN.match(s) and s not in _YAML_WORDS:
        return s
    return json.dumps(s, ensure_ascii=False)  # a JSON string is a valid YAML double-quoted scalar


def write_frontmatter(fields: dict) -> str:
    lines = ["---"]
    for k, v in fields.items():
        if isinstance(v, dict):
            lines.append(f"{k}:")
            lines += [f"  {kk}: {_q(vv)}" for kk, vv in v.items()]
        else:
            lines.append(f"{k}: {_q(v)}")
    return "\n".join(lines + ["---", ""])


def _scalar(v: str):
    v = v.strip()
    if not v:
        return ""
    if v[0] == '"':
        return json.loads(v)
    if v[0] == "'" and v.endswith("'"):
        return v[1:-1].replace("''", "'")
    return v


def _parse_yaml(text: str) -> dict:
    """The frontmatter: PyYAML if installed, else a small reader for flat keys, one level of nested maps
    and folded or literal block scalars (what SKILL.md files use)."""
    try:
        import yaml

        d = yaml.safe_load(text)
        return d if isinstance(d, dict) else {}
    except ImportError:
        pass
    out: dict = {}
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i]
        i += 1
        if not ln.strip() or ln.lstrip().startswith("#") or ln.startswith((" ", "\t")):
            continue
        key, _, rest = ln.partition(":")
        key, rest = key.strip(), rest.strip()
        if rest in ("|", ">", "|-", ">-", "|+", ">+"):
            block = []
            while i < len(lines) and (lines[i].startswith((" ", "\t")) or not lines[i].strip()):
                block.append(lines[i].strip())
                i += 1
            out[key] = ("\n" if rest[0] == "|" else " ").join(block).strip()
        elif rest:
            out[key] = _scalar(rest)
        else:
            sub = {}
            while i < len(lines) and lines[i].startswith((" ", "\t")):
                k2, _, v2 = lines[i].strip().partition(":")
                if k2:
                    sub[k2.strip()] = _scalar(v2)
                i += 1
            out[key] = sub
    return out


def read_skill_md(path: str | Path) -> tuple[dict, str]:
    """(frontmatter, body) of a SKILL.md file."""
    text = Path(path).read_text()
    m = re.match(r"^---\s*\n(.*?)\n---\s*(?:\n|$)(.*)$", text, re.S)
    if not m:
        raise ValueError(f"{path}: no YAML frontmatter")
    return _parse_yaml(m.group(1)), m.group(2).strip()


# ---- export ---------------------------------------------------------------------------------------
def _eval_summary(evals: list) -> str:
    parts = []
    for e in evals:
        b, c = e.get("baseline", {}), e.get("candidate", {})
        parts.append(f"{e.get('metric')} {b.get('mean')} -> {c.get('mean')} "
                     f"({'admitted' if e.get('admitted') else 'not admitted'}) in {json.dumps(e.get('scene', {}))}")
    return "; ".join(parts)


def _body(p: SkillProposal) -> str:
    d = p.definition
    if p.kind == "playbook":
        return d.get("instructions", "").strip()
    if p.kind == "preset":
        vals = ", ".join(f"{k} = {v}" for k, v in d.get("values", {}).items())
        return (f"{p.description}\n\nA preset of the skill `{d.get('base')}`: {vals or 'its defaults'}."
                + (f" Models may set {', '.join(d['expose'])}." if d.get("expose") else "")
                + "\n\nThe definition is in [assets/murmind.json](assets/murmind.json).")
    if p.kind == "composite":
        steps = "\n".join(f"{n + 1}. `{s['skill']}` {json.dumps(s.get('args', {}))}"
                          + (f", at most {s['timeout']} s, then {s.get('on_timeout', 'wake')}" if s.get("timeout") else "")
                          for n, s in enumerate(d.get("steps", [])))
        params = ", ".join(f"`{k}`" for k in d.get("params", {}))
        loop = ""
        if d.get("loop") is not None:
            from murmind.genes import loop_text

            loop = f"These steps run as one cycle, again and again:{loop_text(d['loop'])}.\n\n"
        return (f"{p.description}\n\nRuns these skills one after another:\n\n{steps}\n\n" + loop
                + (f"Parameters: {params}.\n\n" if params else "")
                + "The definition is in [assets/murmind.json](assets/murmind.json).")
    return f"{p.description}\n\nThe definition is in [assets/murmind.json](assets/murmind.json)."


def export_entry(p: SkillProposal, record: dict | None, root: str | Path) -> Path:
    """Write one skill folder under `root`; returns its path."""
    record = record or {}
    name = spec_name(p.name)
    desc = p.description.strip() or p.name
    if len(desc) > MAX_DESCRIPTION:
        desc = desc[: MAX_DESCRIPTION - 3].rstrip() + "..."
    meta = {f"{PREFIX}kind": p.kind, f"{PREFIX}name": p.name}
    for k in ("version", "status"):
        if k in record:
            meta[PREFIX + k] = str(record[k])
    if p.kind == "playbook" and p.definition.get("uses"):
        meta[f"{PREFIX}uses"] = " ".join(p.definition["uses"])
    if p.scene:
        meta[f"{PREFIX}scene"] = json.dumps(p.scene, default=float)
    if p.provenance:
        prov = {k: v for k, v in p.provenance.items() if k in ("summarizer", "model", "version", "time") and v is not None}
        meta[f"{PREFIX}provenance"] = json.dumps(prov, default=float)
    if record.get("evals"):
        meta[f"{PREFIX}eval"] = _eval_summary(record["evals"])
    folder = Path(root) / name
    (folder / "assets").mkdir(parents=True, exist_ok=True)
    (folder / "SKILL.md").write_text(write_frontmatter({"name": name, "description": desc, "metadata": meta})
                                     + "\n" + _body(p) + "\n")
    (folder / "assets" / "murmind.json").write_text(
        json.dumps({"proposal": p.to_dict(), "library": record}, indent=1, default=float) + "\n")
    return folder


# ---- import ---------------------------------------------------------------------------------------
def skill_folders(path: str | Path) -> list[Path]:
    """Skill folders at `path`: the folder itself if it holds a SKILL.md (or the file's folder), else its subfolders."""
    p = Path(path)
    if p.is_file():
        return [p.parent]
    if (p / "SKILL.md").exists():
        return [p]
    return sorted(q for q in p.iterdir() if (q / "SKILL.md").exists())


def read_entry(folder: str | Path) -> tuple[SkillProposal, dict | None, list[str]]:
    """(proposal, library record or None, notes) from one skill folder. The SKILL.md name, description and
    (for a playbook) body take precedence over assets/murmind.json, so edits by hand are kept."""
    folder = Path(folder)
    fm, body = read_skill_md(folder / "SKILL.md")
    meta = {str(k): v for k, v in (fm.get("metadata") or {}).items()} if isinstance(fm.get("metadata"), dict) else {}
    notes = []
    name = str(fm.get("name", "")).strip()
    if not SPEC_NAME.match(name) or len(name) > MAX_NAME:
        notes.append(f"name {name!r} does not follow the Agent Skills format")
    if name != folder.name:
        notes.append(f"name {name!r} differs from its folder {folder.name!r}")
    desc = str(fm.get("description", "")).strip()
    extra = folder / "assets" / "murmind.json"
    record = None
    if extra.exists():
        d = json.loads(extra.read_text())
        prop = SkillProposal.from_dict(d["proposal"])
        record = d.get("library") or None
        prop.description = desc or prop.description
        if prop.kind == "playbook":
            prop.definition["instructions"] = body
            if f"{PREFIX}uses" in meta:
                prop.definition["uses"] = str(meta[f"{PREFIX}uses"]).split()
        return prop, record, notes
    kind = str(meta.get(f"{PREFIX}kind", "playbook"))
    if kind != "playbook":
        raise ValueError(f"{folder}: a {kind} needs assets/murmind.json with its definition")
    mname = str(meta.get(f"{PREFIX}name") or murmind_name(name or folder.name))
    if f"{PREFIX}uses" in meta:
        uses = str(meta[f"{PREFIX}uses"]).split()
    else:  # the registered tools it names
        uses = [s.tool for s in skillkit.tools() if s.tool and re.search(rf"\b{re.escape(s.tool)}\b", body)]
    scene = json.loads(meta[f"{PREFIX}scene"]) if f"{PREFIX}scene" in meta else {}
    prov = {"summarizer": "skill_md", "sources": [str(folder / "SKILL.md")]}
    return SkillProposal("playbook", mname, desc, {"instructions": body, "uses": uses}, prov, scene), None, notes
