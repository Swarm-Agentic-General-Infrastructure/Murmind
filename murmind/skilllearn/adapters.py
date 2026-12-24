"""Model adapters bound to skill-library versions: skills and model weights evolve together.

A library version is the set of learned skills an agent holds, named by its fingerprint (a hash of
the skills' names, kinds and definitions) or by a label the user gives it. A fine-tuned adapter
(e.g. a LoRA adapter served by vLLM next to the base model) is bound to a version; every request of
an agent then goes to the adapter bound to that agent's own library, and to the controller's model
when none is bound or the backend does not serve it. Each request still carries one agent.

    bound = LibraryAdapters(libs)
    v = bound.version(agent)                                  # the fingerprint of the agent's library now
    ... fine-tune on the decisions of the agents holding v ...
    bound.bind(v, "forager-v3", path="/ckpt/lora-v3", gateway=backend)    # loads it into the servers
    ctrl = ModelController(backend, fmt, parse=parser, route=bound)       # the request's model: the bound adapter

`version=` replaces the fingerprint by the user's own version key, fn(agent) -> str (e.g. the
generation the library comes from). `name(label, skills)` names a fingerprint, so bindings and
records can use the label.
"""

from __future__ import annotations

import hashlib
import json
from typing import Callable

from murmind import skillkit


def _definition(libs, name: str):
    if libs is not None:
        from murmind.skilllearn.transfer import _spec

        sp = _spec(libs, name)
        return [sp[0], sp[1]] if sp is not None else None
    try:
        r = dict(skillkit.to_dict(name))
    except (skillkit.SkillError, KeyError):
        return None
    kind = r.pop("kind")
    for k in ("name", "tool", "meta", "description"):
        r.pop(k, None)
    return [kind, r]


def fingerprint(skills, libs=None, length: int = 12) -> str:
    """A library version's fingerprint: a hash of its skills' names, kinds and definitions (the order does not count).
    `libs`: SkillLibraries whose pool holds the definitions (else the skill registry)."""
    rows = sorted([s, _definition(libs, s)] for s in set(skills))
    return hashlib.sha1(json.dumps(rows, sort_keys=True, default=str).encode()).hexdigest()[:length]


class LibraryAdapters:
    """Bindings from library versions to model adapters, and the route of each agent's requests (see the module text).

    libs: the SkillLibraries whose per-agent libraries are versioned. version: fn(agent) -> key, instead of the
    fingerprint. Called with an agent, it returns the adapter bound to the agent's library version, or None.
    """

    def __init__(self, libs=None, version: Callable[[int], str] | None = None):
        if libs is None and version is None:
            raise ValueError("give the libraries or a version function")
        self.libs, self.key = libs, version
        self.labels: dict[str, str] = {}  # fingerprint -> label
        self.bindings: dict[str, dict] = {}  # version (label or fingerprint) -> {"adapter", "path", "base"}

    def fingerprint(self, agent: int) -> str:
        return fingerprint(self.libs.libs[agent], self.libs)

    def version(self, agent: int) -> str:
        """The agent's library version: the user's key, else the label of its fingerprint, else the fingerprint."""
        if self.key is not None:
            return str(self.key(agent))
        fp = self.fingerprint(agent)
        return self.labels.get(fp, fp)

    def name(self, label: str, skills) -> str:
        """Name the version made of these skills; returns its fingerprint. A binding under the fingerprint moves to
        the label."""
        fp = fingerprint(skills, self.libs)
        self.labels[fp] = label
        if fp in self.bindings:
            self.bindings.setdefault(label, self.bindings.pop(fp))
        return fp

    def bind(self, version: str, adapter: str, path: str | None = None, gateway=None, base: str | None = None) -> None:
        """Bind an adapter (the model name requests carry) to a version (label, fingerprint or key). With a path and a
        gateway that loads adapters (RemoteGateway.load_adapter), the adapter is loaded first."""
        if path is not None and gateway is not None:
            gateway.load_adapter(adapter, path, base)
        self.bindings[self.labels.get(version, version)] = {"adapter": adapter, "path": path, "base": base}

    def unbind(self, version: str, gateway=None) -> None:
        b = self.bindings.pop(self.labels.get(version, version), None)
        if b is not None and gateway is not None and b["path"] is not None:
            gateway.unload_adapter(b["adapter"])

    def adapter(self, agent: int) -> str | None:
        b = self.bindings.get(self.version(agent))
        return b["adapter"] if b is not None else None

    __call__ = adapter

    def describe(self) -> dict:
        return {"versions": "fingerprint" if self.key is None else "key", "labels": dict(self.labels),
                "bindings": {k: dict(v) for k, v in self.bindings.items()}}

    def state_dict(self) -> dict:
        return {"labels": dict(self.labels), "bindings": {k: dict(v) for k, v in self.bindings.items()}}

    def load_state_dict(self, d: dict) -> None:
        self.labels = dict(d["labels"])
        self.bindings = {k: dict(v) for k, v in d["bindings"].items()}
