"""Adjustable skill lengths and bounds, room for social blocks in a full gene, and the cost of model calls."""
import json

import numpy as np
import pytest

from murmind import foraging, genes, skillkit  # noqa: F401  (foraging registers its skills and conditions)
from murmind.evolution import best_of, deliberation, tournament_parent
from murmind.skilllearn import SkillLibraries, SkillProposal, SkillValue, Tournament
from murmind.skilllearn.edits import Edit, EditError, Revise, compress, definition, fit_edit
from murmind.skilllearn.phases import PhaseRules, length_of, skill_categories, start_phase
from murmind.stages import Stages, StageError

BASE = ["explore", "search", "pick_up", "bring_home", "follow"]


def prop(name, steps, params=None):
    return SkillProposal("composite", name, "d", {"steps": steps, "params": params or {}})


def leaves(name):
    out = []
    for st in skillkit.get(name).steps:
        c = skillkit.REGISTRY.get(st.skill)
        out += leaves(st.skill) if isinstance(c, skillkit.Composite) else [st.skill]
    return out


def test_global_limits_are_adjustable():
    prev = skillkit.set_limits(max_blocks=3)
    try:
        with pytest.raises(skillkit.SkillError):
            genes.check_blocks([skillkit.Step("search", inno=i) for i in range(4)], {})
        genes.check_blocks([skillkit.Step("search", inno=i) for i in range(3)], {})
    finally:
        skillkit.set_limits(**prev)
    assert skillkit.MAX_BLOCKS == 16 and prev["max_blocks"] == 16
    with pytest.raises(skillkit.SkillError):
        skillkit.set_limits(max_repeat=0)


def test_lengths_and_phase_bounds():
    d = {"steps": [{"skill": "search", "repeat": 3}, {"skill": "bring_home"}], "params": {}}
    assert length_of(d) == 2 and length_of(d, "primitives") == 3 + 2  # bring_home: carry_home, release
    r = PhaseRules(max_blocks=2, max_repeat=2, max_length=4, length="primitives")
    assert any("repeat" in e for e in r.over_caps("composite", d)) and any("length" in e for e in r.over_caps("composite", d))
    libs = SkillLibraries(1, BASE, operators=[], seed=0, limits={"max_blocks": 2})
    assert libs.adopt(prop("ln_3", [{"skill": "search"}, {"skill": "pick_up"}, {"skill": "bring_home"}])) is None
    assert "bounds" in libs.events[-1]["errors"][0]
    assert libs.adopt(prop("ln_2", [{"skill": "search"}, {"skill": "pick_up"}])) is not None
    sd = libs.state_dict()
    assert sd["rules"]["max_blocks"] == 2
    libs.close()


def test_individual_cap_holds_for_edit_and_chain():
    libs = SkillLibraries(1, BASE, operators=[], seed=0)
    start_phase(libs, PhaseRules(forbidden={"social"}, allowed={"core", "environment"}, max_blocks=3))
    g = libs.adopt(prop("ln_cap", [{"skill": "search"}, {"skill": "pick_up"}, {"skill": "bring_home"}]))
    libs.add(0, g)
    rng = np.random.default_rng(0)
    for _ in range(30):
        Edit(p=1.0, weights={"insert": 1.0})(libs, 0, rng)
    assert all(len(skillkit.get(s).steps) <= 3 for s in libs.libs[0])
    from murmind.skilllearn import Chain

    ch = Chain(p=1.0, max_length=2, length="primitives")
    pairs = [("search", "pick_up"), ("search", "bring_home")]
    assert [k for k in pairs if length_of({"steps": [{"skill": s} for s in k]}, ch.length) <= ch.max_length] == pairs[:1]
    libs.close()


def test_group_phase_inserts_social_and_keeps_core():
    core = ["search", "pick_up", "bring_home", "search", "pick_up", "bring_home"]
    libs = SkillLibraries(1, BASE, operators=[], seed=0)
    g = libs.adopt(prop("ln_long", [{"skill": s} for s in core]))
    libs.add(0, g)
    core = leaves(g)
    r = start_phase(libs, PhaseRules(allowed={"environment", "social"}, max_blocks=16))
    d = definition(g, libs)
    ins = fit_edit(libs, 0, d, {"op": "insert", "at": 2, "block": {"skill": "follow"}}, r)
    assert [b["skill"] for b in ins["steps"]][:4] == ["search", "pick_up", "follow", "bring_home"]
    assert r.permits(d, {"op": "add_alt", "at": 0, "alt": {"skill": "follow"}})
    assert r.permits(d, {"op": "add_cond", "at": 1, "slot": "unless", "cond": "neighbors_at_least(k=3)"})
    rng = np.random.default_rng(2)
    for _ in range(40):
        Edit(p=1.0, compress_on_full=True)(libs, 0, rng)
    for name in libs.libs[0]:
        assert [s for s in leaves(name) if "social" not in skill_categories(s)] == core


def test_full_gene_compresses_or_refuses():
    run = [{"skill": "search"}, {"skill": "pick_up"}, {"skill": "bring_home"}]
    libs = SkillLibraries(1, BASE, operators=[], seed=0)
    g = libs.adopt(prop("ln_full", run + run))
    libs.add(0, g)
    r = start_phase(libs, PhaseRules(allowed={"environment", "social"}, max_blocks=6))
    d = definition(g, libs)
    e = {"op": "insert", "at": 3, "block": {"skill": "follow"}}
    with pytest.raises(EditError):
        fit_edit(libs, 0, d, e, r)  # full, compression off
    out = fit_edit(libs, 0, d, e, r, compress_on_full=True)
    assert len(out["steps"]) == 3 and out["steps"][1]["skill"] == "follow"
    sub = out["steps"][0]["skill"]
    assert [s.skill for s in skillkit.get(sub).steps] == ["search", "pick_up", "bring_home"] and out["steps"][2]["skill"] == sub
    libs.remove(0, g)
    plain = libs.adopt(prop("ln_norep", [{"skill": s} for s in ["search", "pick_up", "bring_home", "explore", "pick_up",
                                                                  "search"]]))
    with pytest.raises(EditError):
        fit_edit(libs, 0, definition(plain, libs), e, r, compress_on_full=True)  # nothing repeats: refused
    assert compress(libs, 0, definition(plain, libs)) is None
    libs.close()


def test_stage_bounds_only_grow():
    base = {"scenario": "x.yaml", "stages": [{"name": "i", "agents": 2, "isolated": True, "max_blocks": 10},
                                             {"name": "g", "agents": 2, "max_blocks": 8}]}
    with pytest.raises(StageError):
        Stages(base)
    base["stages"][1]["max_blocks"] = 16
    s = Stages(base)
    assert s._rules(s.spec["stages"][0]).max_blocks == 10 and s._rules(s.spec["stages"][1]).max_blocks == 16


def test_seconds_per_call_and_value_measures():
    libs = SkillLibraries(1, BASE, operators=[], seed=0)
    g = libs.adopt(prop("ln_val", [{"skill": "search"}, {"skill": "pick_up"}]))
    libs.add(0, g)
    rows = []
    for k in range(6):  # the gene: 20 s per call, a hit every time; its reference (search): 5 s per call, a hit
        rows += [{"t": 40.0 * k, "agent": 0, "decision": {"skill_calls": [{"skill": g}]}},
                 {"t": 40.0 * k + 20, "agent": 0, "decision": {"skill_calls": [{"skill": "search"}]}},
                 {"t": 40.0 * k + 25, "agent": 0, "decision": {"skill_calls": [{"skill": "explore"}]}}]
    for measure, worse in (("rate", False), ("per_time", True)):
        v = SkillValue(libs, min_calls=3, measure=measure)
        v.update(rows, lambda r: r["decision"]["skill_calls"][0]["skill"] != "explore")
        o = v.of(0, g)
        assert o["seconds_per_call"] == 20.0 and v.worse(0, g) == worse
    assert SkillValue(libs, call_cost=0.5).call_cost == 0.5
    libs.close()


def test_selection_with_a_deliberation_cost():
    scores, calls = np.array([10.0, 9.5, 5.0]), np.array([40.0, 10.0, 1.0])
    draw = np.array([[0, 1, 2]])
    assert best_of(draw, scores)[0] == 0
    assert best_of(draw, scores, calls, lexicographic=0.1)[0] == 1  # within 10% of the best: fewer calls
    assert np.allclose(deliberation(scores, calls, 0.1), [6.0, 8.5, 4.9])
    t = Tournament(k=3, lexicographic=0.1)
    rng = np.random.default_rng(0)
    picks = t(scores, rng, calls=calls)
    assert set(picks.tolist()) <= {0, 1, 2} and 1 in picks
    assert (Tournament(k=3)(scores, np.random.default_rng(0)) == Tournament(k=3, lexicographic=0.1)(
        scores, np.random.default_rng(0))).all()  # without calls: unchanged

    class W:
        pass

    rule = tournament_parent(lambda w: scores, k=3, calls=lambda w: calls, lexicographic=0.1)
    out = rule(W(), np.arange(3), np.arange(50), np.random.default_rng(0))
    assert 0 not in set(out.tolist()) or 1 in set(out.tolist())


def test_revise_is_rate_limited_and_counted():
    libs = SkillLibraries(1, BASE, operators=[], seed=0)
    g = libs.adopt(prop("ln_rev", [{"skill": "search"}, {"skill": "pick_up"}]))
    libs.add(0, g)
    ans = json.dumps({"edits": [{"op": "set_repeat", "at": 0, "repeat": 2}]})
    rev = Revise(lambda p: ans, always=True, every=2)
    rng = np.random.default_rng(0)
    (e,) = rev(libs, 0, rng)
    libs.events.append(e)
    assert e["model_calls"] == 1 and rev(libs, 0, rng) == []  # too soon
    row = libs.record()
    assert row["operators"]["revise"]["model_calls"] == 1
    libs.record()
    assert rev(libs, 0, rng) and rev.calls == 2
    libs.close()


def test_an_inserted_social_block_adds_no_wake(tmp_path):
    import test_gene_runs as gr

    plain = skillkit.composite("ln_wake0", [skillkit.Step("gr_done", inno=1), skillkit.Step("gr_done", inno=2)])
    social = skillkit.composite("ln_wake1", [skillkit.Step("gr_done", inno=1),
                                             skillkit.Step("follow", when=["neighbors_at_least(k=1)"], inno=3),
                                             skillkit.Step("gr_done", inno=2, until=["neighbors_at_least(k=5) -> wake"])])
    try:
        _, a0, _, _ = gr.run(tmp_path / "a.jsonl", [(plain.name, {})], seconds=3.0)
        _, a1, _, _ = gr.run(tmp_path / "b.jsonl", [(social.name, {})], seconds=3.0)
        assert [k for _, k, _ in a1] == [k for _, k, _ in a0]  # the start, then the gene's end: no extra wake
    finally:
        skillkit.unregister("ln_wake1")
        skillkit.unregister("ln_wake0")
