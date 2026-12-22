"""Retrieval by scene: which skills a model-controlled agent is offered when it decides.

A retriever is any callable `offer(agent, obs, event) -> list[str]` of tool names; give it to
`Cognition(..., offer=retriever)`. The agent's observation then lists the offered skills
(`obs.skills`), the parser's schema or tool definitions for that request cover only them, and the
agent's calls are validated against them (composite skills bring their steps along). Without a
retriever every registered tool is offered, as before.

`SceneRetriever` is the default: the scene descriptor (fixed for the run, or computed from the
agent's own observation, never from global state) is matched against the scenes where each
admitted library skill was summarized and admitted; the top k are offered, together with the
skills the library does not manage (the built-in tools) or an explicit `always` list.

Playbooks are ranked the same way but separately (top `k_playbooks`); their names in the returned
list go to the observation as guidance (obs.playbooks), not to the tools. Registered playbooks the
library does not manage are offered always, like the built-in tools.
"""

from __future__ import annotations

from typing import Callable

from murmind import skillkit
from murmind.skilllearn.library import Entry, SkillLibrary, registered_entry


def value_similarity(a, b) -> float:
    """1 for equal values; numbers by relative difference (0 and 60 -> 0.33, 60 and 600 -> 0.55); else 0."""
    if a == b:
        return 1.0
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        rel = abs(a - b) / (abs(a) + abs(b) + 1e-12)
        return 1.0 / (1.0 + 2.0 * rel)
    return 0.0


def scene_similarity(a: dict, b: dict) -> float:
    """Mean similarity over the keys both scenes have; "tags" lists count by overlap."""
    keys = [k for k in a if k in b]
    if not keys:
        return 0.0
    s = 0.0
    for k in keys:
        if k == "tags":
            ta, tb = set(a[k]), set(b[k])
            s += len(ta & tb) / max(1, len(ta | tb))
        else:
            s += value_similarity(a[k], b[k])
    return s / len(keys)


def default_score(entry: Entry, scene: dict) -> float:
    """Best match among the scenes where the skill was admitted (counted twice) and the one it came from."""
    admitted = [scene_similarity(s, scene) for s in entry.admitted_scenes()]
    origin = scene_similarity(entry.proposal.scene, scene)
    if entry.proposal.tags and "tags" in scene:
        origin = max(origin, scene_similarity({"tags": entry.proposal.tags}, {"tags": scene["tags"]}))
    return max([2.0 * a for a in admitted] + [origin])


class SceneRetriever:
    """Offer the top `k` admitted library skills for the scene, plus the base tools.

    scene: a dict (the run's scene descriptor) or `scene(agent, obs) -> dict` from the agent's own observation.
    scorer(entry, scene) -> float ranks skills (default `default_score`); skills scoring at most `min_score`
    are not offered. always: tool (and playbook) names always offered (default: every tool and playbook the
    library does not manage). k_playbooks: how many library playbooks (None: k).
    """

    def __init__(self, library: SkillLibrary, scene: dict | Callable = None, k: int = 3, scorer: Callable | None = None,
                 always: list[str] | None = None, min_score: float = 0.0, k_playbooks: int | None = None):
        self.library, self.scene, self.k, self.scorer = library, scene or {}, k, scorer or default_score
        self.always, self.min_score, self.k_playbooks = always, min_score, k_playbooks
        self.offered_counts: dict[str, int] = {}

    def rank(self, scene: dict, playbooks: bool = False) -> list[tuple[str, float]]:
        out = [(e.tool, float(self.scorer(e, scene))) for e in self.library.with_status("admitted")
               if registered_entry(e.name) is not None and (e.proposal.kind == "playbook") == playbooks]
        out = [x for x in out if x[1] > self.min_score]
        return sorted(out, key=lambda x: -x[1])

    def base(self) -> list[str]:
        if self.always is not None:
            return list(self.always)
        managed = {e.name for v in self.library.entries.values() for e in v}
        return [s.tool for s in skillkit.tools() if s.name not in managed] + \
            [p.name for p in skillkit.playbooks() if p.name not in managed]

    def __call__(self, agent: int, obs=None, event=None) -> list[str]:
        sc = self.scene(agent, obs) if callable(self.scene) else self.scene
        top = [t for t, _ in self.rank(sc)[: self.k]]
        top += [t for t, _ in self.rank(sc, True)[: self.k if self.k_playbooks is None else self.k_playbooks]]
        for t in top:
            self.offered_counts[t] = self.offered_counts.get(t, 0) + 1
        base = self.base()
        return base + [t for t in top if t not in base]

