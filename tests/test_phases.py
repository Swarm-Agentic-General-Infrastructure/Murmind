"""Categories of skills and conditions; phase rules: forbidden content, allowed edits, kept conditions."""
import json

import numpy as np

from murmind import foraging, skillkit  # noqa: F401  (foraging registers its skills and conditions)
from murmind.skilllearn import SkillLibraries, SkillProposal
from murmind.skilllearn.edits import Edit, Revise, apply_edit
from murmind.skilllearn.phases import PhaseRules, categories_of, condition_category, skill_category, start_phase, tag

BASE = ["explore", "search", "pick_up", "bring_home", "follow"]
tag("environment", conditions=["seed_in_sight", "at_home"])


def prop(name, steps):
    return SkillProposal("composite", name, "d", {"steps": steps, "params": {}})


def test_categories():
    assert skill_category("follow") == "social" and skill_category("search") == "core"  # follow reads neighbors
    assert condition_category("neighbors_at_least(k=3)") == "social" and condition_category("carrying") == "core"
    assert condition_category("seed_in_sight -> wake") == "environment"
    d = {"steps": [{"skill": "search", "until": ["seed_in_sight"]}, {"skill": "pick_up", "alts": [{"skill": "follow"}]}]}
    assert categories_of(d) == {"core", "environment", "social"}
    assert categories_of({"steps": [{"skill": "bring_home"}]}) == {"core"}


def test_individual_phase_refuses_social_content():
    libs = SkillLibraries(2, BASE, operators=[], seed=0)
    start_phase(libs, PhaseRules(forbidden={"social"}, allowed={"core", "environment"}))
    assert libs.adopt(prop("ph_s1", [{"skill": "search"}, {"skill": "follow"}])) is None
    assert "forbids social" in libs.events[-1]["errors"][0]
    assert libs.adopt(prop("ph_s2", [{"skill": "search", "when": ["neighbors_at_least(k=2)"]}, {"skill": "pick_up"}])) is None
    ok = libs.adopt(prop("ph_s3", [{"skill": "search", "until": ["seed_in_sight"]}, {"skill": "pick_up"}]))
    assert ok is not None and libs.add(0, ok)
    libs.rules = None
    social = libs.adopt(prop("ph_s4", [{"skill": "follow"}, {"skill": "pick_up"}]))
    start_phase(libs, PhaseRules(forbidden={"social"}))
    assert not libs.add(1, social)  # a transfer or a copy cannot bring it in either
    rng = np.random.default_rng(0)
    for _ in range(30):  # random edits never bring social skills or conditions
        Edit(p=1.0)(libs, 0, rng)
        for g in libs.libs[0]:
            assert "social" not in categories_of({"steps": [s.to_dict() for s in skillkit.get(g).steps]})
    libs.close()


def test_group_phase_keeps_core_blocks_and_old_conditions():
    libs = SkillLibraries(1, BASE, operators=[], seed=0)
    g = libs.adopt(prop("ph_g", [{"skill": "search", "until": ["seed_in_sight"]}, {"skill": "pick_up"}]))
    libs.add(0, g)
    r = start_phase(libs, PhaseRules(allowed={"environment", "social"}))
    d = {"steps": [s.to_dict() for s in skillkit.get(g).steps], "params": {}}
    assert not r.permits(d, {"op": "delete", "at": 0}) and not r.permits(d, {"op": "replace", "at": 1, "block": {"skill": "follow"}})
    assert r.permits(d, {"op": "insert", "at": 1, "block": {"skill": "follow"}})
    assert not r.permits(d, {"op": "insert", "at": 1, "block": {"skill": "explore"}})  # core: not this phase's
    assert not r.permits(d, {"op": "remove_cond", "at": 0, "slot": "until", "cond": "seed_in_sight"})  # brought along
    d2 = apply_edit(d, {"op": "add_cond", "at": 1, "slot": "unless", "cond": "neighbors_at_least(k=3)"})
    assert r.permits(d2, {"op": "remove_cond", "at": 1, "slot": "unless", "cond": "neighbors_at_least(k=3)"})
    assert r.permits(d2, {"op": "add_alt", "at": 1, "alt": {"skill": "follow", "when": ["at_home"]}})
    rng = np.random.default_rng(1)
    for _ in range(40):
        Edit(p=1.0)(libs, 0, rng)
    for name in libs.libs[0]:
        steps = [s.to_dict() for s in skillkit.get(name).steps]
        core = [s["skill"] for s in steps if skill_category(s["skill"]) == "core"]
        assert core == ["search", "pick_up"] and "seed_in_sight" in steps[[s["skill"] for s in steps].index("search")]["until"]
    # the rules survive a checkpoint
    back = SkillLibraries(1, BASE, operators=[], seed=0)
    back.load_state_dict(json.loads(json.dumps(libs.state_dict(), default=lambda o: o.tolist())))
    assert back.rules.allowed == {"environment", "social"} and back.rules.frozen == libs.rules.frozen
    libs.close(), back.close()


def test_edit_allowed_and_revise_follow_the_phase():
    libs = SkillLibraries(1, BASE, operators=[], seed=0)
    g = libs.adopt(prop("ph_r", [{"skill": "search"}, {"skill": "pick_up"}]))
    libs.add(0, g)
    op = Edit(p=1.0, allowed={"environment"}, weights={"insert": 1.0, "delete": 1.0, "add_cond": 1.0})
    rng = np.random.default_rng(0)
    for _ in range(20):
        for e in op(libs, 0, rng):
            assert e["edit"]["op"] == "add_cond" and condition_category(e["edit"]["cond"]) == "environment"
    start_phase(libs, PhaseRules(forbidden={"social"}, allowed={"core", "environment"}))
    prompts = []
    ans = {"edits": [{"op": "insert", "at": 0, "block": {"skill": "follow"}}, {"op": "set_repeat", "at": 0, "repeat": 2}]}
    (e,) = Revise(lambda p: prompts.append(p) or json.dumps(ans), always=True)(libs, 0, rng)
    assert [x["op"] for x in e["edits"]] == ["set_repeat"]
    assert "follow" not in prompts[0] and "neighbors_at_least" not in prompts[0] and "message_received" not in prompts[0]
    libs.close()
