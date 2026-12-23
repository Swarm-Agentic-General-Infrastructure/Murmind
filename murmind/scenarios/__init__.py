"""Scenario files that ship with Murmind, so that `murmind run flocking` works without the repository.

    murmind scenarios                 # names and descriptions
    murmind run flocking --set vars.n=2000 --device cpu

A name is looked up here only when no file of that name exists, so paths always mean what they say.
"""

from __future__ import annotations

from pathlib import Path

DIR = Path(__file__).resolve().parent
SUFFIXES = (".yaml", ".yml", ".json")


def names() -> list[str]:
    """Names of the bundled scenarios."""
    return sorted(p.stem for p in DIR.iterdir() if p.suffix in SUFFIXES)


def find(name: str) -> Path | None:
    """The bundled scenario file called `name` (with or without its suffix), or None."""
    if not name or "/" in name or "\\" in name:
        return None
    for p in (DIR / name, *(DIR / f"{name}{s}" for s in SUFFIXES)):
        if p.suffix in SUFFIXES and p.is_file():
            return p
    return None


def describe(name: str) -> str:
    """The `description:` line of a bundled scenario (read without a YAML parser)."""
    p = find(name)
    for line in (p.read_text().splitlines() if p else []):
        if line.startswith("description:"):
            return line.partition(":")[2].strip()
    return ""
