"""Model adapters bound to skill-library versions: fingerprints (order, definitions), labels, bindings, each agent's
request routed to the adapter of its own library with the library version in its decision record, fallback to the
controller's model, user version keys, a gateway that does not serve the adapter, state."""
import json

import numpy as np
import pytest

from murmind import AgentSpec, World, WorldConfig
from murmind.cognition import Cognition, CognitionConfig
from murmind.inference import RemoteGateway
from murmind.models import JsonFormatter, ModelController, make_backend
from murmind.records import DecisionLog
from murmind.skilllearn import LibraryAdapters, SkillLibraries, SkillProposal, fingerprint

BASE = ["stop", "flock"]


def preset(name, align):
    return SkillProposal("preset", name, f"flock, align {align}", {"base": "flock", "values": {"align": align * 5}})


def libraries(n):
    libs = SkillLibraries(n, BASE, operators=[], max_skills=3, seed=0)
    a, b = libs.adopt(preset("flock_a", 0.9), 0, "test"), libs.adopt(preset("flock_b", 0.6), 0, "test")
    for k in range(n):
        if k % 2 == 0:
            libs.add(k, a)
        if k % 4 == 0:
            libs.add(k, b)
    return libs, a, b


def test_fingerprint_labels_bindings():
    libs, a, b = libraries(4)
    assert fingerprint([a, b], libs) == fingerprint([b, a], libs) != fingerprint([a], libs)
    bound = LibraryAdapters(libs)
    assert bound.version(0) == fingerprint([a, b], libs) and bound.version(1) == fingerprint([], libs)
    bound.bind(bound.version(2), "lora-a")
    fp = bound.name("v-a", [a])  # the binding moves to the label
    assert bound.version(2) == "v-a" and bound.bindings == {"v-a": {"adapter": "lora-a", "path": None, "base": None}}
    assert [bound(k) for k in range(4)] == [None, None, "lora-a", None]
    assert fp == fingerprint([a], libs)
    libs.remove(2, a)
    assert bound(2) is None  # its library changed: another version
    st = json.loads(json.dumps(bound.state_dict()))
    b2 = LibraryAdapters(libs)
    b2.load_state_dict(st)
    assert b2.describe() == bound.describe()
    keyed = LibraryAdapters(version=lambda k: f"g{k % 2}")
    keyed.bind("g1", "lora-odd")
    assert [keyed(k) for k in range(3)] == [None, "lora-odd", None]
    with pytest.raises(ValueError):
        LibraryAdapters()


def test_requests_routed_per_agent():
    libs, a, b = libraries(8)
    bound = LibraryAdapters(libs)
    bound.bind(bound.version(0), "lora-ab")
    bound.bind(bound.version(2), "lora-a")
    seen = {}

    def respond(prompt):
        return json.dumps({"skill_calls": [{"skill": "stop"}]})

    backend = make_backend("mock", respond=respond)
    submit = backend.submit

    def spy(r):
        seen.setdefault(r.agent_id, set()).add(r.model)
        return submit(r)

    backend.submit = spy
    ctrl = ModelController(backend, JsonFormatter(), route=bound)
    w = World(WorldConfig(half_size=20, seed=0, device="cpu", cuda_graph=False),
              AgentSpec(pos=np.stack([np.arange(8.0) * 2 - 7, np.zeros(8)], 1), k_nearest=2, sense_radius=1.0))
    log = DecisionLog(None)
    cog = Cognition(w, [(np.arange(8), ctrl)], CognitionConfig(heartbeat=1.0), offer=libs.offer, log=log)
    w.step(int(2.5 * w.cfg.physics_hz))
    want = {k: {"lora-ab" if k % 4 == 0 else "lora-a" if k % 2 == 0 else None} for k in range(8)}
    assert seen == want, seen
    rows = [r for r in log.rows if r.get("type") is None]
    assert rows and all(r["model"] == (list(want[r["agent"]])[0] or "mock") and r["library"] == bound.version(r["agent"])
                        for r in rows)
    cog.close()


def test_fallback_when_not_served():
    gw = RemoteGateway("http://127.0.0.1:9", model="base", adapters=["lora-a"])
    try:
        ctrl = ModelController(gw, JsonFormatter(), route=lambda k: ["lora-a", "lora-missing", None][k])
        assert [ctrl._routed(k) for k in range(3)] == ["lora-a", None, None]
        ctrl.model = "base"
        assert [ctrl._routed(k) for k in range(3)] == ["lora-a", "base", "base"]
    finally:
        gw.close()
