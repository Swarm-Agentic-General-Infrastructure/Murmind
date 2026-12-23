"""Nested composite skills: expansion, cycle rejection, runs in a world, SequenceMiner on composite units, save/load,
the skill library with versions."""
import json

import numpy as np
import pytest

from murmind import AgentSpec, World, WorldConfig, checkpoint, skillkit
from murmind.agents import Decision, RuleController, SkillCall
from murmind.cognition import Cognition, CognitionConfig, _Step
from murmind.records import DecisionLog
from murmind.skillkit import SkillError
from murmind.skilllearn import SequenceMiner, SkillLibrary, SkillProposal, from_log, validate
from murmind.skilllearn.evidence import Evidence, Step, Trace

WANT = [("navigate_to", {"x": 3.0, "y": 0.0, "tolerance": 0.3}, 30, "next", ((1, 40, "next"),)),
        ("navigate_to", {"x": 3.0, "y": 4.0, "tolerance": 0.3}, None, "wake", ((1, 40, "next"),)),
        ("navigate_to", {"x": 0.0, "y": 0.0, "tolerance": 0.3}, None, "wake", None),
        ("stop", {}, None, "wake", None)]


def register_leg_trip():
    skillkit.composite("leg_a", [{"skill": "navigate_to", "args": {"x": "$x", "y": 0.0, "tolerance": 0.3}, "timeout": 30,
                                  "on_timeout": "next"},
                                 {"skill": "navigate_to", "args": {"x": "$x", "y": "$y", "tolerance": 0.3}}],
                       {"x": (-10, 10, None), "y": (-10, 10, 2.0)}, "Two legs.")
    skillkit.composite("trip_b", [{"skill": "leg_a", "args": {"x": "$gx", "y": "$gy"}, "timeout": 40, "on_timeout": "next"},
                                  {"skill": "navigate_to", "args": {"x": "$hx", "y": "$hy", "tolerance": 0.3}},
                                  {"skill": "stop"}],
                       {"gx": (-10, 10, None), "gy": (-10, 10, None), "hx": (-10, 10, 0.0), "hy": (-10, 10, 0.0)},
                       "Leg A, then home, then stop.")


def register_far():
    skillkit.composite("far_b", [{"skill": "leg_a", "args": {"x": 9.0, "y": 9.0}, "timeout": 4, "on_timeout": "next"},
                                 {"skill": "navigate_to", "args": {"x": "$hx", "y": "$hy", "tolerance": 0.3}}],
                       {"hx": (-10, 10, 0.0), "hy": (-10, 10, 0.0)}, "Far leg with a short time.")


@pytest.fixture
def nested():
    register_leg_trip()


def expanded(calls):
    return [(c.skill, c.args, c.timeout, c.on_timeout, getattr(c, "units", None)) for c in skillkit.expand_calls(calls, _Step)]


def test_two_level_expansion(nested):
    assert expanded([SkillCall("trip_b", {"gx": 3.0, "gy": 4.0})]) == WANT
    one = skillkit.expand_calls([SkillCall("leg_a", {"x": 1.0})], _Step)
    assert [(c.args, getattr(c, "units", None)) for c in one] == [({"x": 1.0, "y": 0.0, "tolerance": 0.3}, None),
                                                                  ({"x": 1.0, "y": 2.0, "tolerance": 0.3}, None)]
    assert skillkit.with_steps(["trip_b"]) == ["trip_b", "navigate_to", "stop"]
    with pytest.raises(SkillError, match="out of range"):
        skillkit.expand_calls([SkillCall("trip_b", {"gx": 30.0, "gy": 0.0})], _Step)


def test_cycles_rejected(nested):
    for steps in ([{"skill": "trip_b", "args": {"gx": 1, "gy": 1}}], [{"skill": "leg_a", "args": {"x": 1}}]):
        with pytest.raises(SkillError, match="reach itself"):
            skillkit.composite("leg_a", steps, {}, "cycle")
    assert skillkit.REGISTRY["leg_a"].steps[0].skill == "navigate_to"
    with pytest.raises(SkillError, match="trip_b"):
        skillkit.unregister("leg_a")
    assert skillkit.dependents("leg_a") == ["trip_b"]
    p = SkillProposal("composite", "leg_a", "cyc", {"steps": [{"skill": "trip_b", "args": {"gx": "$gx", "gy": 1.0}}],
                                                      "params": {"gx": {"low": -10, "high": 10}}})
    c = validate(p, replace=True)
    assert not c.ok and any("reach itself" in x for x in c.errors)
    p2 = SkillProposal("composite", "trip_c", "B then flock.", {
        "steps": [{"skill": "trip_b", "args": {"gx": "$gx", "gy": 1.0}, "timeout": 50, "on_timeout": "next"}, {"skill": "flock"}],
        "params": {"gx": {"low": -10, "high": 10}}})
    c = validate(p2)
    assert c.ok, (c.errors, c.warnings)


def run_sim(path, plan, seconds=40.0):
    world = World(WorldConfig(half_size=12.0, seed=0, device="cpu"),
                  AgentSpec(pos=np.array([[0.0, 0.0], [-8.0, -8.0]]), heading=np.array([[1.0, 0.0], [1.0, 0.0]])))
    world.set_skill(slice(None), skillkit.get("stop"), [])
    asked = []

    def decide(i, ev, obs):
        asked.append((round(obs.time, 2), ev.kind.name))
        return Decision([SkillCall(*c) for c in plan]) if len(asked) == 1 else Decision()

    cog = Cognition(world, [(np.array([0]), RuleController(decide))], CognitionConfig(heartbeat=1000.0), max_speed=1.0,
                    log=DecisionLog(str(path)))
    track = []
    for _ in range(int(seconds * 10)):
        world.step(world.cfg.physics_hz // 10)
        track.append(world.pos.numpy()[0, :2].copy())
    cog.close()
    return np.array(track), asked, [json.loads(line) for line in open(path)]


def test_nested_plan_runs(nested, tmp_path):
    track, asked, rows = run_sim(tmp_path / "log.jsonl", [("trip_b", {"gx": 3.0, "gy": 4.0, "hx": -2.0, "hy": 1.0})])
    out = [r for r in rows if r.get("type") == "outcome"]
    assert [r["args"] for r in out] == [{"x": 3.0, "y": 0.0, "tolerance": 0.3}, {"x": 3.0, "y": 4.0, "tolerance": 0.3},
                                        {"x": -2.0, "y": 1.0, "tolerance": 0.3}, {}]
    assert [r["status"] for r in out[:3]] == ["done"] * 3
    assert all(r["composite"] == "trip_b" and r["call"] == 0 for r in out)
    assert np.hypot(*(track[-1] - [-2.0, 1.0])) < 0.5
    assert len(asked) == 1, asked
    ev = from_log(str(tmp_path / "log.jsonl"))
    s0 = ev.traces[0].steps[0]
    assert s0.composite == "trip_b" and s0.call == 0 and s0.composite_args == {"gx": 3.0, "gy": 4.0, "hx": -2.0, "hy": 1.0}


def test_unit_timeout_skips_rest_of_unit(nested, tmp_path):
    register_far()
    track, asked, rows = run_sim(tmp_path / "log2.jsonl", [("far_b", {"hx": -1.0, "hy": -1.0})], 25.0)
    out = [r for r in rows if r.get("type") == "outcome"]
    assert out[0]["status"] == "timeout" and abs(out[0]["duration"] - 4.0) < 0.2
    assert out[1]["args"] == {"x": -1.0, "y": -1.0, "tolerance": 0.3} and out[1]["step"] == 2 and out[1]["status"] == "done"
    assert np.hypot(*(track[-1] - [-1.0, -1.0])) < 0.5


def test_checkpoint_mid_nested_composite(nested, tmp_path):
    register_far()

    def build(path):
        world = World(WorldConfig(half_size=12.0, seed=0, device="cpu"),
                      AgentSpec(pos=np.array([[0.0, 0.0], [-8.0, -8.0]]), heading=np.array([[1.0, 0.0], [1.0, 0.0]])))
        world.set_skill(slice(None), skillkit.get("stop"), [])

        def decide(i, ev, obs):  # stateless, so that a restored run decides the same
            return Decision([SkillCall("far_b", {"hx": -1.0, "hy": -1.0})]) if ev.kind.name == "START" else Decision()

        cog = Cognition(world, [(np.array([0]), RuleController(decide))], CognitionConfig(heartbeat=1000.0), max_speed=1.0,
                        log=DecisionLog(str(path)))
        return world, cog

    w1, c1 = build(tmp_path / "c1.jsonl")
    w1.step(int(2.0 * w1.cfg.physics_hz))
    assert c1.units and c1.cut
    blob = checkpoint.snapshot(w1)
    w1.step(int(10.0 * w1.cfg.physics_hz))
    w2, c2 = build(tmp_path / "c2.jsonl")
    checkpoint.restore(w2, blob)
    assert c2.cut == {0: 1} and getattr(c2.plans[0][0][0], "units", None) == ((1, 4, "next"),)
    w2.step(int(10.0 * w2.cfg.physics_hz))
    assert np.array_equal(w1.pos.numpy(), w2.pos.numpy())
    c1.close()
    c2.close()
    for p in ("c1.jsonl", "c2.jsonl"):
        o = [json.loads(line) for line in open(tmp_path / p) if '"outcome"' in line]
        assert [(r["step"], r["status"]) for r in o] == [(0, "timeout"), (2, "done")]


def synthetic_evidence(reps=8):
    tr = Trace(0, "synthetic")
    t = 0.0
    for k in range(reps):
        rid = 10 * k
        for j, args in enumerate([{"x": 2.0, "y": 0.0, "tolerance": 0.3}, {"x": 2.0, "y": 1.0 + k, "tolerance": 0.3}]):
            tr.steps.append(Step("navigate_to", args, "done", True, 3.0 + j, {"x": 1.0}, "leg_a", rid, t, None, 0,
                                 {"x": 2.0, "y": 1.0 + k}))
            t += 3.0 + j
        tr.steps.append(Step("navigate_to", {"x": 0.0, "y": 0.0, "tolerance": 0.3}, "done", True, 5.0, {}, None, rid + 1, t))
        t += 5.0
        tr.steps.append(Step("flock", {}, "timeout", None, 10.0, {}, None, rid + 2, t))
        t += 10.0
    return Evidence(traces=[tr], sources=["synthetic"], scene={"task": "t"})


def test_sequence_miner_sees_composite_units(nested, tmp_path):
    props = SequenceMiner(lengths=(3,), min_support=5)(synthetic_evidence())
    assert props
    pr = props[0]
    st = pr.definition["steps"]
    assert [s["skill"] for s in st] == ["leg_a", "navigate_to", "flock"]
    assert st[0]["args"] == {"x": 2.0, "y": "$y"} and pr.definition["params"]["y"]["low"] == -10
    assert st[0]["timeout"] == round(7.0 * 1.5, 1) and st[0]["on_timeout"] == "next"
    assert validate(pr).ok
    plain = SequenceMiner(lengths=(2,), min_support=5)(synthetic_evidence())
    assert any(p.definition["steps"][0]["skill"] == "leg_a" for p in plain)

    # save / load with nested composites, file in reverse order
    pr.register()
    lib_path = str(tmp_path / "lib.jsonl")
    skillkit.save_library(lib_path, ["leg_a", "trip_b", pr.name])
    lines = [json.loads(line)["name"] for line in open(lib_path)]
    assert lines.index("leg_a") < lines.index(pr.name) and lines.index("leg_a") < lines.index("trip_b")
    saved = {n: skillkit.to_dict(n) for n in lines}
    with open(lib_path, "w") as f:
        for n in reversed(lines):
            f.write(json.dumps(saved[n]) + "\n")
    for n in (pr.name, "trip_b", "leg_a"):
        skillkit.unregister(n)
    assert "leg_a" not in skillkit.REGISTRY
    skillkit.load_library(lib_path)
    assert all(skillkit.to_dict(n) == saved[n] for n in lines)
    got = [(c.skill, c.args) for c in skillkit.expand_calls([SkillCall("trip_b", {"gx": 3.0, "gy": 4.0})], _Step)]
    assert got == [(g[0], g[1]) for g in WANT]


def test_library_versions_retire_sweep(tmp_path):
    lib = SkillLibrary()
    leg1 = SkillProposal("composite", "leg_a", "Two legs.", {
        "steps": [{"skill": "navigate_to", "args": {"x": "$x", "y": 0.0, "tolerance": 0.3}, "timeout": 30, "on_timeout": "next"},
                  {"skill": "navigate_to", "args": {"x": "$x", "y": "$y", "tolerance": 0.3}}],
        "params": {"x": {"low": -10, "high": 10}, "y": {"low": -10, "high": 10, "default": 2.0}}})
    trip = SkillProposal("composite", "trip_b", "Leg then stop.", {
        "steps": [{"skill": "leg_a", "args": {"x": "$gx", "y": 1.0}, "timeout": 40, "on_timeout": "next"}, {"skill": "stop"}],
        "params": {"gx": {"low": -10, "high": 10}}})
    for prop in (leg1, trip):
        e = lib.add(prop)
        assert e.status == "candidate", e.notes
        lib.add_eval({"proposal": prop.name, "scene": {}, "admitted": True})
        assert lib.admit(prop.name)
    assert not lib.retire("leg_a", "test") and lib.current("leg_a").status == "admitted"
    assert "kept: used by trip_b" in lib.current("leg_a").notes[-1]
    v2 = SkillProposal("composite", "leg_a", "Two legs, v2.", {
        "steps": [{"skill": "navigate_to", "args": {"x": "$x", "y": "$y", "tolerance": 0.2}}, {"skill": "stop"}],
        "params": {"x": {"low": -10, "high": 10}, "y": {"low": -10, "high": 10, "default": 2.0}}})
    e = lib.add(v2)
    lib.add_eval({"proposal": "leg_a", "scene": {}, "admitted": True})
    assert e.version == 2 and e.status == "candidate"
    assert lib.admit("leg_a")
    got = [(c.skill, c.args) for c in skillkit.expand_calls([SkillCall("trip_b", {"gx": 5.0})], _Step)][:1]
    assert got == [("navigate_to", {"x": 5.0, "y": 1.0, "tolerance": 0.2})]
    lp = tmp_path / "library.jsonl"
    lib.save(str(lp))
    for n in ("trip_b", "leg_a"):
        skillkit.unregister(n)
    rows = lp.read_text().splitlines(keepends=True)
    rows.sort(key=lambda line: json.loads(line).get("name") != "trip_b")  # trip_b first
    lp.write_text("".join(rows))
    SkillLibrary.load(str(lp))
    assert "trip_b" in skillkit.REGISTRY and skillkit.REGISTRY["leg_a"].description == "Two legs, v2."
    assert lib.sweep(lambda e: "unused") == ["trip_b"] and "leg_a" in skillkit.REGISTRY
    assert lib.sweep(lambda e: "unused") == ["leg_a"] and "leg_a" not in skillkit.REGISTRY
