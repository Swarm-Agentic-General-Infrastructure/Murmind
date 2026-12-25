"""Handlers of loops: a condition or a failed block runs a skill and the loop goes on; loop ends by cause in the
interpreter's records; the handler edits under phase rules; LoopEnds pairs ends with the model's next choice; Handle
turns the most frequent end into a handler; Edit's preference for handling."""
import json

import numpy as np
import pytest

from murmind import genes, skillkit
from murmind.skillkit import SkillError, Step
from murmind.skilllearn import Handle, LoopEnds, SkillLibraries, SkillProposal, validate
from murmind.skilllearn.edits import Edit, EditError, apply_edit, definition
from murmind.skilllearn.phases import PhaseRules, categories_of, start_phase, tag

import warp as wp

from murmind.skillkit import DONE, SkillContext, skill

import test_gene_runs as gr  # noqa: F401  (registers gr_done, gr_fail, gr_right_of)


@skill(name="hd_aside", description="Done at once (a social reaction in these tests).")
def hd_aside(i: int, ctx: SkillContext):
    return wp.vec3(0.0, 0.0, 0.0), DONE


tag("social", skills=["hd_aside"])
CROWD = "neighbors_at_least(k=2)"  # a social condition


@pytest.fixture
def record():
    prev = genes.RECORD_ENDS
    genes.RECORD_ENDS = True
    yield
    genes.RECORD_ENDS = prev


def test_validation_and_text():
    with pytest.raises(SkillError, match="a handler is"):
        skillkit.composite("hd_bad", [Step("gr_done")], loop={"max_time": 5, "handle": [{"skill": "gr_done"}]})
    with pytest.raises(SkillError, match="two handlers"):
        skillkit.composite("hd_bad", [Step("gr_done")], loop={"max_time": 5, "handle": [
            {"on": "fail", "skill": "gr_done"}, {"on": "fail", "skill": "stop"}]})
    with pytest.raises(SkillError):
        skillkit.composite("hd_bad", [Step("gr_done")], loop={"max_time": 5, "handle": [{"on": "nope", "skill": "stop"}]})
    skillkit.composite("hd_loop", [Step("gr_done")], loop={"max_time": 5})
    try:
        with pytest.raises(SkillError, match="without a loop"):
            skillkit.composite("hd_bad", [Step("gr_done")], loop={"max_time": 5, "handle": [{"on": "fail", "skill": "hd_loop"}]})
        assert "hd_bad" not in skillkit.REGISTRY
        c = skillkit.composite("hd_ok", [Step("gr_done")], loop={"max_time": 5, "handle": [
            {"on": "gr_right_of(x=3)", "skill": "navigate_to", "args": {"x": 0.0, "y": 0.0}}, {"on": "fail", "skill": "stop"}]})
        assert "on gr_right_of(x=3): navigate_to(x=0, y=0); on fail: stop" in genes.line("hd_ok")
        assert "gr_right_of" in genes.conditions_of("hd_ok")
        d = skillkit.to_dict("hd_ok")
        assert d["loop"]["handle"][1] == {"on": "fail", "skill": "stop"}
        skillkit.unregister("hd_ok")
        skillkit.from_dict(d)
        assert skillkit.get("hd_ok").loop == c.loop
        assert "hd_ok" in skillkit.dependents("stop")
        # a loop without handlers is saved as before; with them it is other content
        assert "handle" not in skillkit.to_dict("hd_loop")["loop"]
        steps = [{"skill": "gr_done"}]
        assert validate(SkillProposal("composite", "hd_p", "d", {"steps": steps, "loop": {"max_time": 5, "handle": [
            {"on": "fail", "skill": "gr_done"}]}})).ok
        assert not validate(SkillProposal("composite", "hd_p2", "d", {"steps": steps, "loop": {"max_time": 5}})).ok
    finally:
        for k in ("hd_ok", "hd_loop"):
            if k in skillkit.REGISTRY:
                skillkit.unregister(k)


def test_condition_handler_keeps_the_loop_going(tmp_path, record):
    walk = Step("navigate_to", {"x": 8.0, "y": 0.0}, timeout=1.0, on_timeout="next")
    skillkit.composite("hd_cut", [walk], loop={"until": ["gr_right_of(x=-2) -> wake"], "max_time": 20.0})
    skillkit.composite("hd_go", [walk], loop={"until": ["gr_right_of(x=-2) -> wake"], "max_time": 40.0, "handle": [
        {"on": "gr_right_of(x=-2)", "skill": "navigate_to", "args": {"x": -8.0, "y": 0.0}}]})
    try:
        _, asked, _, cog = gr.run(tmp_path / "a.jsonl", [("hd_cut", {})], 25.0)
        assert asked[1][1] == "SKILL_ABORTED" and asked[1][2]["reason"] == "until"
        ends = cog.genes.ends
        assert [(e["cause"], e["on"], e["loop"]) for e in ends] == [("until", "gr_right_of(x=-2)", "hd_cut")]
        track, asked, _, cog = gr.run(tmp_path / "b.jsonl", [("hd_go", {})], 45.0)
        # the handler walks back each time the line is crossed; the loop runs to its time cap
        assert asked[1][1] == "SKILL_ABORTED" and asked[1][2]["reason"] == "max_time"
        assert 39.5 <= asked[1][0] - asked[0][0] <= 40.5
        st = cog.genes.stats
        assert st["handled"] >= 2 and track[:, 0].max() < 0.0
        causes = [e["cause"] for e in cog.genes.ends]
        assert causes.count("handled") == st["handled"] and causes[-1] == "time_cap"
    finally:
        skillkit.unregister("hd_go")
        skillkit.unregister("hd_cut")


def test_a_handler_that_fails_waits_for_the_loop_to_move_on(tmp_path, record):
    # the line is crossed at once and stays crossed. A handler that fails runs once, and the until ends the loop. One
    # that ends done handles the occurrence: the until on the same condition waits, the handler runs again after each
    # block that ends done, and the loop runs to its time cap.
    walk = Step("navigate_to", {"x": 8.0, "y": 0.0}, timeout=1.0, on_timeout="next")
    skillkit.composite("hd_once", [walk], loop={"until": ["gr_right_of(x=-20) -> wake"], "max_time": 3.0,
                                                "handle": [{"on": "gr_right_of(x=-20)", "skill": "gr_fail"}]})
    skillkit.composite("hd_again", [walk], loop={"until": ["gr_right_of(x=-20) -> wake"], "max_time": 3.0,
                                                 "handle": [{"on": "gr_right_of(x=-20)", "skill": "gr_done"}]})
    try:
        _, asked, _, cog = gr.run(tmp_path / "o.jsonl", [("hd_once", {})], 5.0)
        assert asked[1][1] == "SKILL_ABORTED" and asked[1][2]["reason"] == "until"
        assert cog.genes.stats["handled"] == 1
        assert [e["cause"] for e in cog.genes.ends] == ["handled", "until"]
        _, asked, _, cog = gr.run(tmp_path / "a.jsonl", [("hd_again", {})], 5.0)
        assert asked[1][1] == "SKILL_ABORTED" and asked[1][2]["reason"] == "max_time"
        assert 2 <= cog.genes.stats["handled"] <= 4  # once per block (1 s) in 3 s
    finally:
        skillkit.unregister("hd_once")
        skillkit.unregister("hd_again")


def test_failure_handler_starts_the_cycle_over(tmp_path, record):
    walk = Step("navigate_to", {"x": 8.0, "y": 0.0}, timeout=0.5, on_timeout="next")
    skillkit.composite("hd_f0", [walk, Step("gr_fail")], loop={"max_time": 6.0})
    skillkit.composite("hd_f1", [walk, Step("gr_fail")], loop={"max_time": 6.0, "handle": [{"on": "fail", "skill": "gr_done"}]})
    skillkit.composite("hd_f2", [Step("gr_fail")], loop={"max_time": 6.0, "handle": [{"on": "fail", "skill": "gr_fail"}]})
    try:
        _, asked, _, cog = gr.run(tmp_path / "f0.jsonl", [("hd_f0", {})], 8.0)
        assert asked[1][1] == "SKILL_FAILED" and [(e["cause"], e["on"]) for e in cog.genes.ends] == [("failed", "gr_fail")]
        _, asked, _, cog = gr.run(tmp_path / "f1.jsonl", [("hd_f1", {})], 8.0)
        assert asked[1][1] == "SKILL_ABORTED" and asked[1][2]["reason"] == "max_time"
        assert cog.genes.stats["handled"] >= 5 and cog.genes.stats.get("loop_cycles", 0) == 0
        # the handler fails, nothing ran done before the next failure: that failure ends the loop
        _, asked, _, cog = gr.run(tmp_path / "f2.jsonl", [("hd_f2", {})], 3.0)
        assert asked[1][1] == "SKILL_FAILED" and cog.genes.stats["handled"] == 1
    finally:
        for k in ("hd_f0", "hd_f1", "hd_f2"):
            skillkit.unregister(k)


def test_records_off_by_default(tmp_path):
    assert not genes.RECORD_ENDS
    skillkit.composite("hd_q", [Step("gr_fail")], loop={"max_time": 6.0})
    try:
        _, _, _, cog = gr.run(tmp_path / "q.jsonl", [("hd_q", {})], 2.0)
        assert cog.genes.ends == [] and "handled" not in cog.genes.stats
    finally:
        skillkit.unregister("hd_q")


def test_handler_through_a_checkpoint(tmp_path):
    skillkit.composite("hd_ck", [Step("navigate_to", {"x": 8.0, "y": 0.0}, timeout=1.0, on_timeout="next")],
                       loop={"max_time": 30.0, "handle": [{"on": "gr_right_of(x=-6)", "skill": "navigate_to",
                                                           "args": {"x": -8.0, "y": 8.0}}]})
    try:
        _, _, _, cog = gr.run(tmp_path / "c.jsonl", [("hd_ck", {})], 4.0)
        f = next(x for x in cog.genes.stack[0] if x.gene.name == "hd_ck")
        assert f.h == 0 and f.fired == 1
        st = cog.genes.save_state()
        json.dumps(st, default=float)
        cog.genes.load_state(json.loads(json.dumps(st, default=float)))
        g = next(x for x in cog.genes.stack[0] if x.gene.name == "hd_ck")
        assert (g.h, g.fired, g.gene.name) == (0, 1, "hd_ck")
    finally:
        skillkit.unregister("hd_ck")


# ---- edits and phases -----------------------------------------------------------------------------------
def test_handler_edits_and_phase_rules():
    skillkit.composite("hd_e", [Step("gr_done")], loop={"until": [CROWD], "max_time": 30.0})
    try:
        d = definition("hd_e")
        d1 = apply_edit(d, {"op": "add_handler", "on": CROWD, "skill": "hd_aside"})
        assert d1["loop"]["handle"] == [{"on": CROWD, "skill": "hd_aside"}]
        assert d1["loop"]["until"] == [CROWD] and d1["steps"] == d["steps"]
        with pytest.raises(EditError, match="already"):
            apply_edit(d1, {"op": "add_handler", "on": CROWD, "skill": "stop"})
        assert apply_edit(d1, {"op": "remove_handler", "index": 0})["loop"] == d["loop"]
        with pytest.raises(EditError, match="looped"):
            apply_edit({"steps": d["steps"], "params": {}}, {"op": "add_handler", "on": "fail", "skill": "stop"})
        assert "social" in categories_of(d1)
        # a group phase: social handlers enter; core ones do not; handlers brought in stay
        group = PhaseRules(allowed={"environment", "social"})
        assert group.permits(d, {"op": "add_handler", "on": CROWD, "skill": "hd_aside"})
        assert group.permits(d, {"op": "add_handler", "on": "fail", "skill": "hd_aside"})
        assert not group.permits(d, {"op": "add_handler", "on": "fail", "skill": "stop"})
        alone = PhaseRules(forbidden={"social"}, allowed={"core", "environment"})
        assert not alone.permits(d, {"op": "add_handler", "on": CROWD, "skill": "stop"})
        assert alone.permits(d, {"op": "add_handler", "on": "fail", "skill": "stop"})
        libs = SkillLibraries(1, ["stop", "hd_aside"], operators=[])
        p = SkillProposal("composite", "hd_e2", "d", d1)
        name = libs.adopt(p, 0, "test")
        assert name is not None
        start_phase(libs, PhaseRules(allowed={"environment", "social"}))
        assert not libs.rules.permits(definition(name, libs), {"op": "remove_handler", "index": 0})
        assert not libs.rules.permits(definition(name, libs), {"op": "unwrap_loop"})
        libs.libs[0] = [name]
        assert name in libs.held()
    finally:
        for k in ("hd_e2", "hd_e"):
            if k in skillkit.REGISTRY:
                skillkit.unregister(k)


def test_edit_prefers_handling():
    skillkit.composite("hd_pref", [Step("gr_done")], loop={"max_time": 30.0})
    try:
        conds = [CROWD, "neighbors_at_least(k=4)"]
        e0 = Edit(p=1.0, weights={"loop_until": 1.0}, conditions=conds, skills=lambda libs, a: ["hd_aside", "stop"])
        e1 = Edit(p=1.0, weights={"loop_until": 1.0}, conditions=conds, skills=lambda libs, a: ["hd_aside", "stop"],
                  prefer_handle=1e9)
        d = definition("hd_pref")
        libs = SkillLibraries(1, ["stop", "hd_aside"], operators=[])
        rng = np.random.default_rng(0)
        assert e0.propose(d, libs, 0, rng)["op"] == "add_cond"
        got = [e1.propose(d, libs, 0, np.random.default_rng(k)) for k in range(20)]
        assert all(e["op"] == "add_handler" and e["on"] in conds for e in got)
        full = apply_edit(apply_edit(d, got[0]), {"op": "add_handler", "on": "fail", "skill": "stop"})
        assert e1.propose(full, libs, 0, rng) is None  # max_handlers 2
        # no preference: the same random draws as before
        a, b = np.random.default_rng(3), np.random.default_rng(3)
        Edit(p=1.0, weights={"loop_until": 1.0}, conditions=conds).propose(d, libs, 0, a)
        Edit(p=1.0, weights={"loop_until": 1.0}, conditions=conds, prefer_handle=0.0).propose(d, libs, 0, b)
        assert a.random() == b.random()
    finally:
        skillkit.unregister("hd_pref")


# ---- mining ------------------------------------------------------------------------------------------------
def _end(t, a, cause, on, loop="hd_m"):
    return {"t": t, "agent": a, "loop": loop, "block": 0, "cause": cause, "on": on}


def _dec(t, a, skill):
    return {"t": t, "agent": a, "decision": {"skill_calls": [{"skill": skill, "args": {}}]}, "error": None}


def test_loop_ends_pair_ends_with_the_next_choice():
    libs = SkillLibraries(3, ["stop", "hd_aside"], operators=[], memory=2)
    try:
        le = LoopEnds(libs)
        assert genes.RECORD_ENDS and libs.loop_ends is le
        ends = [_end(1.0, 0, "until", CROWD), _end(5.0, 0, "until", CROWD),
                _end(9.0, 0, "failed", "gr_fail"), _end(2.0, 1, "time_cap", None),
                {**_end(3.0, 1, "handled", "fail"), "skill": "stop"}, _end(4.0, 1, "cut", None)]
        rows = [_dec(1.5, 0, "hd_aside"), _dec(6.0, 0, "hd_aside"), _dec(7.0, 0, "stop"), _dec(2.5, 1, "stop"),
                {"type": "outcome", "agent": 0, "t": 1.2}]
        le.observe(ends, rows)
        t = le.tally(0)
        assert t[f"hd_m|until|{CROWD}"] == (2, {"hd_aside": 2})
        assert t["hd_m|failed|gr_fail"][0] == 1 and le.waiting[0] == "hd_m|failed|gr_fail"
        assert le.tally(1) == {}  # time caps, handler runs and cuts are counted, not mined
        rec = le.record()
        assert (rec["abort"], rec["time_cap"], rec["handled"], rec["cut"]) == (3, 1, 1, 1)
        assert rec["causes"][f"until:{CROWD}"] == 2 and rec["causes"]["handled:fail->stop"] == 1
        le.observe([], [_dec(10.0, 0, "hd_aside")])  # the waiting end meets its decision in the next window
        assert le.tally(0)["hd_m|failed|gr_fail"] == (1, {"hd_aside": 1})
        le.observe([], [])
        le.observe([], [])
        assert le.tally(0) == {}  # memory: 2 windows
        le.lineage[0] = [{"hd_m|failed|gr_fail": [4, {"hd_aside": 3}]}]
        libs.inherit([2], [0])
        assert le.tally(2) == le.tally(0)
        st = json.loads(json.dumps(libs.state_dict(), default=float))
        le.lineage = [[] for _ in range(3)]
        libs.load_state_dict(st)
        assert le.tally(2)["hd_m|failed|gr_fail"][0] == 4
    finally:
        genes.RECORD_ENDS = False


def test_handle_makes_the_most_frequent_end_a_handler():
    skillkit.composite("hd_m", [Step("navigate_to", {"x": 1.0, "y": 0.0}), Step("gr_fail")],
                       loop={"until": [f"{CROWD} -> wake"], "max_time": 30.0})
    libs = SkillLibraries(2, ["stop", "hd_aside", "navigate_to"], operators=[])
    try:
        libs._enter("hd_m", "composite", "carried", -1, definition("hd_m"), "d", True)
        libs.libs[0], libs.libs[1] = ["hd_m"], ["hd_m"]
        le = LoopEnds(libs)
        le.lineage[0] = [{f"hd_m|until|{CROWD}": [5, {"hd_aside": 3, "stop": 4, "navigate_to": 5}],
                          "hd_m|failed|gr_fail": [2, {"stop": 2}]}]
        start_phase(libs, PhaseRules(allowed={"environment", "social"}))
        out = Handle(p=1.0, fallback=False)(libs, 0, np.random.default_rng(0))
        # navigate_to needs arguments and stop is core: hd_aside, the allowed choice, handles the condition
        assert len(out) == 1 and out[0]["mined"] and out[0]["cause"] == f"until:{CROWD}"
        child = out[0]["added"]
        assert libs.libs[0] == [child] and libs.libs[1] == ["hd_m"]
        lp = skillkit.get(child).loop
        assert lp["handle"] == [{"on": CROWD, "skill": "hd_aside"}] and lp["until"] == [f"{CROWD} -> wake"]
        assert [s.to_dict() for s in skillkit.get(child).steps] == [s.to_dict() for s in skillkit.get("hd_m").steps]
        # the failure's only choice (stop) is core: no handler without fallback, hd_aside with it
        le.lineage[0] = [{f"{child}|failed|gr_fail": [2, {"stop": 2}]}]
        assert Handle(p=1.0, fallback=False)(libs, 0, np.random.default_rng(0)) == []
        out = Handle(p=1.0)(libs, 0, np.random.default_rng(0))
        assert out and not out[0]["mined"] and skillkit.get(out[0]["added"]).loop["handle"][1] == {"on": "fail", "skill": "hd_aside"}
        g = out[0]["added"]
        # the cap: max_handlers per loop
        le.lineage[0] = [{f"{g}|until|neighbors_at_least(k=4)": [9, {"hd_aside": 9}]}]
        assert Handle(p=1.0, max_handlers=2)(libs, 0, np.random.default_rng(0)) == []
        # records: handlers added and kept
        libs.events += out
        rec = le.record()
        assert rec["handlers"] == {"added": 1, "skills": 1, "kept": 2}
        assert Handle(p=0.0)(libs, 0, np.random.default_rng(0)) == []
    finally:
        genes.RECORD_ENDS = False
        for k in list(libs.pool)[::-1] + ["hd_m"]:
            if k in skillkit.REGISTRY:
                skillkit.unregister(k)
