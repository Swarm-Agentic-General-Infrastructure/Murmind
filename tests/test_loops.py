"""Whole-cycle loops: validation, a loop that runs until its condition, the time cap that wakes the controller, loop
edits under phase rules, summarize to loop, value per simulated second, a running loop through a checkpoint."""
import json

import numpy as np
import pytest

from murmind import AgentSpec, World, WorldConfig, checkpoint, dataset, foraging, genes, skillkit  # noqa: F401
from murmind.agents import Decision, RuleController, SkillCall
from murmind.cognition import Cognition, CognitionConfig
from murmind.records import DecisionLog
from murmind.skillkit import SkillError, Step
from murmind.skilllearn import SkillLibraries, SkillProposal, SkillValue, Summarize, validate
from murmind.skilllearn.edits import Edit, EditError, apply_edit, definition
from murmind.skilllearn.evidence import Evidence, Step as EvStep, Trace
from murmind.skilllearn.phases import PhaseRules, categories_of, start_phase, tag
from murmind.skilllearn.summarizers import LoopMiner

import test_gene_runs as gr  # noqa: F401  (registers gr_done, gr_fail, gr_right_of)

BASE = ["explore", "search", "pick_up", "bring_home", "follow"]
tag("environment", conditions=["seed_in_sight", "at_home"])


@pytest.fixture
def limits():
    prev = skillkit.set_limits()
    yield
    skillkit.set_limits(**prev)


def test_validation(limits):
    with pytest.raises(SkillError, match="needs an until condition or max_time"):
        skillkit.composite("lp_bad", [Step("gr_done")], loop={})
    with pytest.raises(SkillError, match="needs an until condition or max_time"):
        skillkit.composite("lp_bad", [Step("gr_done", repeat="inf")])
    with pytest.raises(SkillError, match="max_time"):
        skillkit.composite("lp_bad", [Step("gr_done")], loop={"max_time": 0})
    with pytest.raises(SkillError, match="a loop is"):
        skillkit.composite("lp_bad", [Step("gr_done")], loop={"every": 2, "max_time": 5})
    with pytest.raises(SkillError, match="repeat"):
        skillkit.composite("lp_bad", [Step("gr_done")], loop={"repeat": "forever", "max_time": 5})
    assert "lp_bad" not in skillkit.REGISTRY
    with pytest.raises(SkillError):
        skillkit.set_limits(max_loop_time=-1.0)
    skillkit.set_limits(max_loop_time=40.0)
    assert skillkit.loop_cap(None, True) == 40.0 and skillkit.loop_cap(100.0, True) == 40.0
    assert skillkit.loop_cap(None, False) == np.inf and skillkit.loop_cap(10.0, False) == 10.0
    try:
        c = skillkit.composite("lp_ok", [Step("navigate_to", {"x": 1.0, "y": 0.0}), Step("gr_done")],
                               loop={"until": ["gr_right_of(x=5) -> wake"], "max_time": 60})
        assert genes.structured("lp_ok") and genes.looped("lp_ok") and "gr_right_of" in genes.conditions_of("lp_ok")
        d = skillkit.to_dict("lp_ok")
        assert d["loop"] == {"repeat": "inf", "until": ["gr_right_of(x=5) -> wake"], "max_time": 60}
        assert "loop(" in genes.line("lp_ok") and "×∞" in genes.line("lp_ok")
        skillkit.unregister("lp_ok")
        skillkit.from_dict(d)  # the loop survives the library form
        assert skillkit.get("lp_ok").loop == c.loop
        d2 = skillkit.to_dict("lp_ok")
        assert d2["loop"] == d["loop"]
        # proposals: a loop is content (not a duplicate of the same steps without it), and is validated
        steps = [{"skill": "navigate_to", "args": {"x": 1.0, "y": 0.0}}, {"skill": "gr_done"}]
        skillkit.composite("lp_plain", steps)
        assert not validate(SkillProposal("composite", "lp_p1", "d", {"steps": steps})).ok  # same as lp_plain
        assert validate(SkillProposal("composite", "lp_p2", "d", {"steps": steps, "loop": {"max_time": 9}})).ok
        assert not validate(SkillProposal("composite", "lp_p3", "d", {"steps": steps, "loop": {}})).ok
        assert not validate(SkillProposal("composite", "lp_p4", "d", {"steps": steps, "loop": d["loop"]})).ok  # lp_ok
    finally:
        for k in ("lp_ok", "lp_plain"):
            if k in skillkit.REGISTRY:
                skillkit.unregister(k)
    assert "loop" not in skillkit.to_dict("bring_home")  # a composite without a loop is saved as before


def test_loop_runs_until_its_condition(tmp_path):
    skillkit.composite("lp_walk", [Step("navigate_to", {"x": 8.0, "y": 0.0}, timeout=1.0, on_timeout="next"),
                                   Step("gr_done")], {"line": (-10, 10, 0.0)},
                       loop={"until": ["gr_right_of(x=$line)"]})
    try:
        track, asked, rows, cog = gr.run(tmp_path / "w.jsonl", [("lp_walk", {})], 20.0)
        assert asked[1][1] == "SKILL_DONE"  # the loop's condition ended it: the skill is done
        x = track[int(round(asked[1][0] * 10)) - 1, 0]
        assert 0.0 < x < 1.0
        st = cog.genes.stats
        assert st["loops"] == 1 and st["loop_cycles"] >= 5
        ran = [r["skill"] for r in rows if r.get("type") == "outcome"]
        assert ran[:4] == ["navigate_to", "gr_done", "navigate_to", "gr_done"]
        # a count ends it before the condition
        skillkit.unregister("lp_walk")
        skillkit.composite("lp_walk", [Step("navigate_to", {"x": 8.0, "y": 0.0}, timeout=1.0, on_timeout="next"),
                                       Step("gr_done")], loop={"repeat": 3, "until": ["gr_right_of(x=50)"]})
        _, asked, _, cog = gr.run(tmp_path / "n.jsonl", [("lp_walk", {})], 10.0)
        assert asked[1][1] == "SKILL_DONE" and cog.genes.stats["loop_cycles"] == 3
    finally:
        skillkit.unregister("lp_walk")


def test_time_cap_wakes_the_model(tmp_path, limits):
    skillkit.composite("lp_cap", [Step("stop", timeout=0.5, on_timeout="next")],
                       loop={"until": ["gr_right_of(x=50)"], "max_time": 3.0})
    try:
        _, asked, _, cog = gr.run(tmp_path / "c.jsonl", [("lp_cap", {})], 10.0)
        kind, info = asked[1][1], asked[1][2]
        assert kind == "SKILL_ABORTED" and info["reason"] == "max_time" and info["skill"] == "lp_cap"
        assert 2.9 <= asked[1][0] - asked[0][0] <= 3.3 and cog.genes.stats["loop_capped"] == 1
    finally:
        skillkit.unregister("lp_cap")
    # a block that repeats without a count and has no max_time: the global cap ends it
    skillkit.set_limits(max_loop_time=2.0)
    skillkit.composite("lp_blk", [Step("gr_done", repeat="inf", until=["gr_right_of(x=50)"])])
    try:
        _, asked, _, cog = gr.run(tmp_path / "b.jsonl", [("lp_blk", {})], 6.0)
        assert asked[1][1] == "SKILL_ABORTED" and asked[1][2]["reason"] == "max_time"
        assert 1.9 <= asked[1][0] - asked[0][0] <= 2.3 and cog.genes.stats["leaves"] >= 7
    finally:
        skillkit.unregister("lp_blk")
    # a loop whose cycles take no time ends at the interpreter's bound
    skillkit.composite("lp_zero", [Step("gr_done", unless=["gr_right_of(x=-50)"])], loop={"max_time": 100.0})
    try:
        _, asked, _, _ = gr.run(tmp_path / "z.jsonl", [("lp_zero", {})], 3.0)
        assert asked[1][1] == "SKILL_ABORTED" and asked[1][2]["reason"] == "bound"
    finally:
        skillkit.unregister("lp_zero")


def test_loop_until_wake_and_nested_loop(tmp_path):
    skillkit.composite("lp_in", [Step("navigate_to", {"x": 8.0, "y": 0.0}, timeout=1.0, on_timeout="next")],
                       loop={"until": ["gr_right_of(x=-2) -> wake"], "max_time": 50.0})
    skillkit.composite("lp_out", [Step("lp_in"), Step("gr_done")])
    try:
        _, asked, _, _ = gr.run(tmp_path / "x.jsonl", [("lp_out", {})], 15.0)
        assert asked[1][1] == "SKILL_ABORTED" and asked[1][2]["reason"] == "until" and asked[1][2]["skill"] == "lp_in"
        assert genes.looped("lp_out") and genes.structured("lp_out")
    finally:
        skillkit.unregister("lp_out")
        skillkit.unregister("lp_in")


def prop(name, steps, loop=None):
    return SkillProposal("composite", name, "d", {"steps": steps, "params": {}, **({"loop": loop} if loop else {})})


def test_wrap_unwrap_and_max_time_edits():
    d = {"steps": [{"skill": "search"}, {"skill": "pick_up"}], "params": {}}
    w = apply_edit(d, {"op": "wrap_loop", "until": ["seed_in_sight"], "max_time": 90})
    assert w["loop"] == {"repeat": "inf", "until": ["seed_in_sight"], "max_time": 90}
    assert [s["skill"] for s in w["steps"]] == ["search", "pick_up"]
    with pytest.raises(EditError):
        apply_edit(w, {"op": "wrap_loop", "max_time": 10})
    t = apply_edit(w, {"op": "set_max_time", "max_time": 30})
    assert t["loop"]["max_time"] == 30
    b = apply_edit(w, {"op": "set_max_time", "at": 1, "max_time": 5})
    assert b["steps"][1]["max_time"] == 5
    c = apply_edit(w, {"op": "add_cond", "slot": "loop", "cond": "carrying -> wake"})
    assert c["loop"]["until"] == ["seed_in_sight", "carrying -> wake"]
    c = apply_edit(c, {"op": "remove_cond", "slot": "loop", "cond": "seed_in_sight"})
    assert c["loop"]["until"] == ["carrying -> wake"]
    u = apply_edit(w, {"op": "unwrap_loop"})
    assert "loop" not in u and u["steps"] == w["steps"]
    with pytest.raises(EditError):
        apply_edit(d, {"op": "unwrap_loop"})
    with pytest.raises(EditError):
        apply_edit(d, {"op": "set_max_time", "max_time": 4})


def test_loop_edits_follow_the_phase():
    group = PhaseRules(allowed={"environment", "social"})
    d = {"steps": [{"skill": "search"}, {"skill": "pick_up"}], "params": {}}
    assert group.permits(d, {"op": "wrap_loop", "until": ["seed_in_sight"], "max_time": 60})
    assert group.permits(d, {"op": "wrap_loop", "until": ["neighbors_at_least(k=2)"], "max_time": 60})
    assert not group.permits(d, {"op": "wrap_loop", "until": ["carrying"], "max_time": 60})  # core: not this phase's
    alone = PhaseRules(forbidden={"social"}, allowed={"core", "environment"})
    assert alone.permits(d, {"op": "wrap_loop", "until": ["carrying"], "max_time": 60})
    assert not alone.permits(d, {"op": "wrap_loop", "until": ["neighbors_at_least(k=2)"], "max_time": 60})
    assert not alone.permits(d, {"op": "add_cond", "slot": "loop", "cond": "neighbors_at_least(k=2)"})
    # a loop brought into the group phase keeps its conditions; one added in the phase may go again
    libs = SkillLibraries(1, BASE, operators=[], seed=0)
    g = libs.adopt(prop("lp_g", [{"skill": "search"}, {"skill": "pick_up"}], {"until": ["seed_in_sight"], "max_time": 60}))
    assert g is not None and libs.add(0, g)
    r = start_phase(libs, PhaseRules(allowed={"environment", "social"}))
    dg = definition(g, libs)
    assert dg["loop"]["until"] == ["seed_in_sight"]
    assert not r.permits(dg, {"op": "unwrap_loop"}) and not r.permits(
        dg, {"op": "remove_cond", "slot": "loop", "cond": "seed_in_sight"})
    d2 = apply_edit(dg, {"op": "add_cond", "slot": "loop", "cond": "neighbors_at_least(k=3)"})
    assert r.permits(d2, {"op": "remove_cond", "slot": "loop", "cond": "neighbors_at_least(k=3)"})
    # random loop edits of the Edit operator: core blocks stay, conditions only of allowed categories
    rng = np.random.default_rng(3)
    op = Edit(p=1.0, weights={"add_cond": 0.5}, loops=2.0)
    events = []
    for _ in range(40):
        events += op(libs, 0, rng)
    assert any(e["edit"]["op"] in ("set_max_time", "add_cond", "remove_cond") for e in events)
    for name in libs.libs[0]:
        c = skillkit.get(name)
        assert [s.skill for s in c.steps] == ["search", "pick_up"]
        assert c.loop is not None and "seed_in_sight" in c.loop["until"]
        assert "core" not in {x for u in c.loop["until"] for x in categories_of({"steps": [], "loop": {"until": [u]}})}
    libs.close()
    # the individual phase: a wrapped loop gets no social condition
    libs = SkillLibraries(1, BASE, operators=[], seed=0)
    g = libs.adopt(prop("lp_i", [{"skill": "search"}, {"skill": "bring_home"}]))
    libs.add(0, g)
    start_phase(libs, PhaseRules(forbidden={"social"}, allowed={"core", "environment"}, max_loop_time=45.0))
    try:
        assert skillkit.MAX_LOOP_TIME == 45.0
        op = Edit(p=1.0, weights={"wrap_loop": 1.0, "unwrap_loop": 1.0}, loops=0.0)
        rng = np.random.default_rng(0)
        wrapped = 0
        for _ in range(30):
            for e in op(libs, 0, rng):
                if e["edit"]["op"] == "wrap_loop":
                    wrapped += 1
                    assert e["edit"]["max_time"] == 45.0
                    assert "social" not in categories_of({"steps": [], "loop": e["edit"]})
        assert wrapped
        # a new loop above the phase's cap is refused
        assert libs.adopt(prop("lp_long", [{"skill": "search"}, {"skill": "pick_up"}], {"max_time": 100.0})) is None
    finally:
        skillkit.set_limits(max_loop_time=300.0)
        libs.close()


def ev_step(skill, t, ok=True, d=1.0):
    return EvStep(skill, {}, "done" if ok else "failed", ok, d, {}, None, int(t), float(t))


def test_summarize_to_loop():
    seq = ["explore", "search", "pick_up", "search", "pick_up", "search", "pick_up", "bring_home", "explore"]
    ev = Evidence(traces=[Trace(0, "t", [ev_step(s, k) for k, s in enumerate(seq)])])
    props = LoopMiner(until=("seed_in_sight",), max_time=80.0)(ev)
    assert len(props) == 1
    p = props[0]
    assert [s["skill"] for s in p.definition["steps"]] == ["search", "pick_up"]
    assert p.definition["loop"] == {"repeat": "inf", "until": ["seed_in_sight"], "max_time": 80.0}
    assert p.name.endswith("_loop") and validate(p).ok
    one = Evidence(traces=[Trace(0, "t", [ev_step(s, k) for k, s in enumerate(["explore", "search", "search", "search"])])])
    assert [s["skill"] for s in LoopMiner()(one)[0].definition["steps"]] == ["search"]
    assert LoopMiner()(Evidence(traces=[Trace(0, "t", [ev_step(s, k) for k, s in enumerate(["a", "b", "c"])])])) == []
    # the operator: with p_loop the robot's library gets the looped skill; the phase leaves out social conditions
    libs = SkillLibraries(1, BASE, operators=[], seed=0)
    start_phase(libs, PhaseRules(forbidden={"social"}, allowed={"core", "environment"}))
    libs.evidence = lambda a: ev
    op = Summarize(p=1.0, p_loop=1.0, loop_until=["neighbors_at_least(k=2)", "seed_in_sight"], loop_time=50.0)
    out = op(libs, 0, np.random.default_rng(0))
    assert out and out[0]["loop"] and out[0]["added"] in libs.libs[0]
    c = skillkit.get(out[0]["added"])
    assert c.loop == {"repeat": "inf", "until": ["seed_in_sight"], "max_time": 50.0}
    assert libs.pool[c.name]["definition"]["loop"] == c.loop
    libs.close()
    # off by default: no random draw, the usual summarizer
    a, b = np.random.default_rng(5), np.random.default_rng(5)
    libs = SkillLibraries(1, BASE, operators=[], seed=0)
    libs.evidence = lambda k: ev
    Summarize(p=1.0)(libs, 0, a)
    b.random()
    assert a.random() == b.random()
    assert all(skillkit.get(s).loop is None for s in libs.libs[0])
    libs.close()


def rows_of(agent, skill, times, born=None):
    return [{"t": float(t), "agent": agent, "id": 1000 * agent + k, "event": {}, "error": None, "born": born,
             "decision": {"skill_calls": [{"skill": skill, "args": {}}]}} for k, t in enumerate(times)]


def test_value_per_second():
    libs = SkillLibraries(2, BASE, operators=[], max_skills=3, seed=0)
    sp = libs.adopt(prop("lp_sp", [{"skill": "search", "timeout": 5, "on_timeout": "next"}, {"skill": "pick_up"}]), 0, "t")
    libs.add(0, sp)
    value = SkillValue(libs, min_calls=2, measure="per_second")
    later = dataset.Later(window=30.0)
    # agent 0: sp at 0 and 20, search at 50 (ends sp's second span); deliveries at 5, 12, 25, 60
    # agent 1: search at 0, 10, 40 (reference); deliveries at 15
    later.add([{"agent": 0, "t": x} for x in (5.0, 12.0, 25.0, 60.0)] + [{"agent": 1, "t": 15.0}], horizon=100.0)
    rows = rows_of(0, sp, [0, 20]) + rows_of(0, "search", [50]) + rows_of(1, "search", [0, 10, 40])
    value.update(rows, later)
    v = value.of(0, sp)
    assert v["successes"] == 3 and v["seconds_per_call"] == 25.0
    assert v["rate"] == pytest.approx(3 / 50)  # three deliveries in the 50 s from its calls to the next decisions
    assert v["reference"] is None  # agent 0 holds sp; its own search calls: one span not yet closed
    # spans wait for their events
    later2 = dataset.Later(window=30.0)
    later2.add([{"agent": 0, "t": 5.0}], horizon=10.0)
    value2 = SkillValue(libs, min_calls=1, measure="per_second")
    value2.update(rows_of(0, sp, [0]) + rows_of(0, "search", [20]), later2)
    assert value2.spans and value2.of(0, sp)["rate"] is None
    st = json.loads(json.dumps(value2.state_dict()))
    later2.add([{"agent": 0, "t": 18.0}], horizon=40.0)
    value2.update([], later2)
    assert value2.of(0, sp)["rate"] == pytest.approx(2 / 20)
    back = SkillValue(libs, min_calls=1, measure="per_second")
    back.load_state_dict(st)
    back.update([], later2)
    assert back.of(0, sp)["rate"] == pytest.approx(2 / 20)
    with pytest.raises(ValueError):
        SkillValue(libs, measure="per_hour")
    libs.close()


def test_checkpoint_of_a_running_loop(tmp_path):
    skillkit.composite("lp_ck", [Step("navigate_to", {"x": 8.0, "y": 0.0}, timeout=1.0, on_timeout="next"),
                                 Step("navigate_to", {"x": -8.0, "y": 0.0}, timeout=1.0, on_timeout="next")],
                       loop={"until": ["gr_right_of(x=50)"], "max_time": 9.0})

    def build(path):
        world = World(WorldConfig(half_size=12.0, seed=0, device="cpu"),
                      AgentSpec(pos=np.array([[-8.0, 0.0], [-8.0, -8.0]]), heading=np.array([[1.0, 0.0], [1.0, 0.0]])))
        world.set_skill(slice(None), skillkit.get("stop"), [])
        asked = []

        def decide(i, ev, obs):
            asked.append((round(obs.time, 2), ev.kind.name, dict(ev.info)))
            return Decision([SkillCall("lp_ck", {})]) if ev.kind.name == "START" else Decision()

        cog = Cognition(world, [(np.array([0]), RuleController(decide))], CognitionConfig(heartbeat=1000.0), max_speed=1.0,
                        log=DecisionLog(str(path)))
        return world, cog, asked

    try:
        w1, c1, a1 = build(tmp_path / "c1.jsonl")
        w1.step(int(4.3 * w1.cfg.physics_hz))
        f = c1.genes.stack[0][-1]
        assert f.it >= 1 and np.isfinite(f.lcap)
        blob = checkpoint.snapshot(w1)
        w1.step(int(10.0 * w1.cfg.physics_hz))
        w2, c2, a2 = build(tmp_path / "c2.jsonl")
        checkpoint.restore(w2, blob)
        w2.step(int(10.0 * w2.cfg.physics_hz))
        assert np.array_equal(w1.pos.numpy(), w2.pos.numpy())
        assert a1[-1][1] == "SKILL_ABORTED" and a1[-1][2]["reason"] == "max_time"
        assert a2[-1][:2] == a1[-1][:2] and a2[-1][2] == a1[-1][2]
        assert c1.genes.stats == c2.genes.stats
        c1.close()
        c2.close()
    finally:
        skillkit.unregister("lp_ck")
