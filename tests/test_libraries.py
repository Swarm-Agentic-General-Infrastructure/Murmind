"""Per-agent SkillLibraries: offer order, adopt (dedupe, rename), bound, forget, chain into nested composites, prune,
inherit, Lifecycle births, records, an LLMSummarizer as the Summarize operator."""
import json

import numpy as np

from murmind import AgentSpec, World, WorldConfig, foraging, skillkit  # noqa: F401  (foraging registers its skills)
from murmind.ecology import EcologyConfig, uniform_resources
from murmind.environment import Environment
from murmind.evolution import Lifecycle, forage_genome
from murmind.skilllearn import Chain, Forget, LLMSummarizer, SkillLibraries, SkillProposal, Summarize
from murmind.skills import Skill

BASE = ["explore", "search", "pick_up", "bring_home", "go_to_site"]


def comp(name, steps, params=None):
    return SkillProposal("composite", name, "test", {"steps": steps, "params": params or {}})


def rows_for(agent, seq, rid0=0, t0=0.0):
    """Decision + outcome rows: one decision per skill call, each done."""
    out = []
    for k, s in enumerate(seq):
        rid = rid0 + k
        out.append({"t": t0 + k, "agent": agent, "id": rid, "event": {"kind": "skill_done"},
                    "decision": {"skill_calls": [{"skill": s, "args": {}}]}})
        out.append({"type": "outcome", "id": rid, "agent": agent, "step": 0, "skill": s, "args": {}, "composite": None,
                    "runs": s, "params": None, "t0": t0 + k, "t": t0 + k + 1, "duration": 1.0, "status": "done", "delta": {}})
    return out


def adopt_two(libs):
    a = libs.adopt(comp("sp", [{"skill": "search", "timeout": 5, "on_timeout": "next"}, {"skill": "pick_up"}]), 0, "test")
    b = libs.adopt(comp("other_name", [{"skill": "search", "timeout": 5, "on_timeout": "next"}, {"skill": "pick_up"}]), 1, "test")
    c = libs.adopt(comp("sp", [{"skill": "search", "args": {"mu": 3.0}, "timeout": 9, "on_timeout": "next"},
                               {"skill": "pick_up"}]), 1, "test")
    return a, b, c


def test_adopt_offer_bound_inherit_forget_chain_prune(tmp_path):
    libs = SkillLibraries(4, BASE, operators=[], max_skills=2, seed=0, log_path=str(tmp_path / "g.jsonl"),
                          tree_path=str(tmp_path / "t.jsonl"))
    assert adopt_two(libs) == ("sp", "sp", "sp_2")  # same definition -> same name; a clash -> renamed
    assert libs.adopt(comp("bad", [{"skill": "no_such_skill"}]), 0, "test") is None
    libs.add(0, "sp_2"), libs.add(0, "sp")
    assert libs.offer(0) == BASE + ["sp", "sp_2"]
    assert libs.offer(1) == BASE
    # bound: a third skill evicts the one unused longest
    libs.idle[0]["sp"] = 5
    d = libs.adopt(comp("ph", [{"skill": "pick_up", "timeout": 5, "on_timeout": "next"}, {"skill": "bring_home"}]), 0, "test")
    libs.add(0, d)
    assert libs.libs[0] == ["sp_2", "ph"]
    # observe resets idle; inherit copies
    libs.observe(rows_for(0, ["sp_2", "bring_home", "search"]) + rows_for(1, ["search", "pick_up", "bring_home"], 100))
    assert libs.idle[0] == {"sp_2": 0, "ph": 1}
    libs.inherit([2, 3], [0, 0])
    assert libs.libs[2] == ["sp_2", "ph"] and libs.libs[2] is not libs.libs[0]
    assert len(libs.lineage[2]) == 1 and libs.lineage[2][0].traces[0].agent == 0
    libs.idle[2]["ph"] = 3
    assert Forget(after=3)(libs, 2, libs.rng) == [{"op": "forget", "agent": 2, "removed": "ph"}] and libs.libs[2] == ["sp_2"]
    # chain: a learned composite and a base skill used after it -> a new composite
    ev = Chain(p=1.0)(libs, 0, libs.rng)
    name = ev[0]["added"]
    assert isinstance(skillkit.get(name), skillkit.Composite)
    # prune: skills no library holds leave the registry; what a kept composite runs stays
    libs.libs = [[] for _ in range(4)]
    libs.libs[0] = [name]
    gone = libs.prune()
    assert name in libs.pool and all(n not in skillkit.REGISTRY for n in gone)
    for s in skillkit.get(name).steps:
        assert s.skill in skillkit.REGISTRY
    row = libs.record(metric={"delivered": 3})
    assert set(row) >= {"generation", "metric", "library", "spread", "extinct", "new", "operators", "pool"}
    libs.close()
    tree = [json.loads(x) for x in open(tmp_path / "t.jsonl")]
    assert any(t["operator"] == "chain" for t in tree)


def test_summarize_with_sequence_miner():
    libs = SkillLibraries(2, BASE, operators=[Summarize(p=1.0)], seed=1)
    rows = []
    for k in range(5):
        rows += rows_for(0, ["search", "pick_up", "bring_home"], 10 * k, 10.0 * k)
    libs.observe(rows)
    libs.vary([0, 1])
    assert libs.libs[0] and not libs.libs[1]


def test_next_generation_tournament():
    libs = SkillLibraries(6, BASE, operators=[], seed=0)
    for k in range(6):
        libs.libs[k] = [] if k else ["sp"]
    par = libs.next_generation(np.array([5.0, 0, 0, 0, 0, 0]))
    assert all(libs.libs[k] == (["sp"] if par[k] == 0 else []) for k in range(6))


def test_lifecycle_births_inherit_libraries():
    n = 60
    rng = np.random.default_rng(0)
    w = World(WorldConfig(half_size=10.0, seed=1, device="cpu", ecology=EcologyConfig(initial_energy=3.0)),
              AgentSpec(pos=rng.uniform(-8, 8, (n, 2))), env=Environment(resources=uniform_resources(10.0, 2000.0)))
    g = forage_genome()
    w.set_skill(slice(None), Skill.FORAGE, g.random(n, rng))
    alive = np.zeros(n, int)
    alive[:30] = 1
    w.alive.assign(alive)
    lc = Lifecycle(w, g, reproduce_at=3.5, seed=0)
    libs = SkillLibraries(n, BASE, operators=[], seed=0)
    adopt_two(libs)
    for k in range(30):
        libs.libs[k] = ["sp"] if k % 2 else ["sp_2"]
    libs.attach(lc, vary=False)
    log = []
    lc.on_birth.append(lambda ch, pa: log.extend(zip(ch.tolist(), pa.tolist())))
    w.step(int(20 * w.cfg.physics_hz))
    assert lc.births > 0
    assert all(libs.libs[c] == (["sp"] if p % 2 else ["sp_2"]) for c, p in log if p < 30)


def test_llm_summarizer_operator_and_playbook():
    ans = json.dumps({"skills": [
        {"kind": "composite", "name": "forage_once", "description": "Search, pick up, bring home.",
         "definition": {"steps": [{"skill": "search", "timeout": 30, "on_timeout": "next"},
                                  {"skill": "pick_up", "timeout": 5, "on_timeout": "next"}, {"skill": "bring_home"}],
                        "params": {}}},
        {"kind": "playbook", "name": "stay_near_finds", "description": "Search near the last pick-up.",
         "definition": {"instructions": "1. After a delivery go back to where you last picked up a seed and search there.",
                        "uses": ["go_to_site", "search"]}}]})
    libs = SkillLibraries(2, BASE, operators=[Summarize(LLMSummarizer(lambda prompt: ans, max_skills=2), p=1.0, per_call=2)],
                          seed=0)
    libs.observe(rows_for(0, ["search", "pick_up", "bring_home"]))
    libs.vary([0])
    assert libs.libs[0] == ["forage_once", "stay_near_finds"]
    assert libs.offer(0)[-2:] == ["forage_once", "stay_near_finds"]
    assert "stay_near_finds" in skillkit.PLAYBOOKS
