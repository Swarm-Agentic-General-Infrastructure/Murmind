"""Editing genes: list edits of blocks, crossover at homologous blocks, the operators and a model's revisions."""
import json

import numpy as np
import pytest

from murmind import foraging, skillkit  # noqa: F401  (foraging registers its skills and conditions)
from murmind.skilllearn import SkillLibraries, SkillProposal
from murmind.skilllearn.edits import (Crossover, Edit, EditError, Extract, Mutate, Revise, apply_edit, crossover,
                                      definition, homology)

BASE = ["explore", "search", "pick_up", "bring_home", "go_to_site"]


def gene(libs, name, steps, params=None, agents=()):
    n = libs.adopt(SkillProposal("composite", name, "d", {"steps": steps, "params": params or {}}))
    assert n is not None
    for a in agents:
        assert libs.add(a, n)
    return n


def test_apply_edit_list_operations_and_innovation_numbers():
    d = {"steps": [{"skill": "search"}, {"skill": "pick_up"}], "params": {}}
    inno = iter(range(10, 20))
    e = apply_edit(d, {"op": "insert", "at": 2, "block": {"skill": "bring_home"}}, lambda: next(inno))
    assert [s["skill"] for s in e["steps"]] == ["search", "pick_up", "bring_home"] and e["steps"][2]["inno"] == 10
    assert d["steps"][-1]["skill"] == "pick_up"  # the input is not changed
    e = apply_edit(e, {"op": "add_cond", "at": 0, "slot": "until", "cond": "seed_in_sight"})
    e = apply_edit(e, {"op": "set_repeat", "at": 0, "repeat": 4})
    e = apply_edit(e, {"op": "add_alt", "at": 1, "alt": {"skill": "explore", "when": ["carrying"]}})
    assert e["steps"][0]["until"] == ["seed_in_sight"] and e["steps"][0]["repeat"] == 4
    assert e["steps"][1]["alts"] == [{"skill": "explore", "when": ["carrying"]}]
    e = apply_edit(e, {"op": "add_cond", "at": 1, "alt": 1, "slot": "unless", "cond": "at_home"})
    assert e["steps"][1]["alts"][0]["unless"] == ["at_home"]
    e = apply_edit(e, {"op": "remove_alt", "at": 1, "index": 1})
    e = apply_edit(e, {"op": "set_repeat", "at": 0, "repeat": 1})
    e = apply_edit(e, {"op": "remove_cond", "at": 0, "slot": "until", "cond": "seed_in_sight"})
    e = apply_edit(e, {"op": "delete", "at": 2})
    assert e["steps"] == [skillkit.Step(**s).to_dict() for s in d["steps"]]  # defaults dropped again: the start
    r = apply_edit(d, {"op": "replace", "at": 0, "block": {"skill": "explore"}}, lambda: 99)
    assert r["steps"][0]["skill"] == "explore" and r["steps"][0]["inno"] == 99
    for bad in ({"op": "delete", "at": 5}, {"op": "remove_cond", "at": 0, "slot": "when", "cond": "carrying"},
                {"op": "remove_alt", "at": 0, "index": 1}, {"op": "fly"}, {"op": "add_cond", "at": 0, "slot": "x", "cond": "c"}):
        with pytest.raises(EditError):
            apply_edit(d, bad)
    with pytest.raises(EditError):
        apply_edit({"steps": [{"skill": "search"}], "params": {}}, {"op": "delete", "at": 0})


def test_crossover_cuts_at_a_shared_block():
    a = {"steps": [{"skill": "search", "inno": 1}, {"skill": "pick_up", "inno": 2}, {"skill": "bring_home"}], "params": {}}
    b = {"steps": [{"skill": "explore", "inno": 5}, {"skill": "pick_up", "inno": 2, "repeat": 2}, {"skill": "search"}],
         "params": {}}
    rng = np.random.default_rng(0)
    kids = {json.dumps(c, sort_keys=True) for c in (crossover(a, b, rng) for _ in range(20)) if c is not None}
    assert kids == {json.dumps({"steps": [a["steps"][0]] + b["steps"][1:], "params": {}}, sort_keys=True)}
    assert homology({"skill": "search"}) == homology({"skill": "search", "repeat": 3})  # coding part
    assert crossover(a, {"steps": [{"skill": "explore", "inno": 9}], "params": {}}, rng) is None


def test_edit_operator_replaces_the_parent_and_duplicate_keeps_it():
    libs = SkillLibraries(2, BASE, operators=[], seed=0)
    g = gene(libs, "ed_a", [{"skill": "search"}, {"skill": "pick_up"}], agents=[0, 1])
    rng = np.random.default_rng(1)
    op = Edit(p=1.0)
    ev = []
    for _ in range(5):
        ev += op(libs, 0, rng)
    assert ev and all(e["op"] == "edit" for e in ev)
    assert g not in libs.libs[0] and len([s for s in libs.libs[0] if s.startswith("ed_a")]) == 1
    child = libs.libs[0][0]
    assert skillkit.get(child).steps and child in libs.pool and libs.libs[1] == [g]
    dup = Edit(p=1.0, keep=True)
    ev = []
    for _ in range(5):
        ev = dup(libs, 1, rng)
        if ev:
            break
    assert ev and ev[0]["op"] == "duplicate" and g in libs.libs[1] and len(libs.libs[1]) == 2
    assert libs.inno >= 0 and libs.edits >= 2
    libs.close()


def test_mutate_changes_an_allele_within_bounds():
    libs = SkillLibraries(1, BASE, operators=[], seed=0)
    g = gene(libs, "ed_rep", [{"skill": "search", "repeat": "$n"}, {"skill": "pick_up"}],
             {"n": {"low": 1, "high": 8, "default": 2, "kind": "int"}}, agents=[0])
    rng = np.random.default_rng(0)
    seen = set()
    for _ in range(20):
        (e,) = Mutate(p=1.0, sigma=0.5)(libs, 0, rng)
        assert e["gene"] == g and e["param"] == "n" and 1 <= e["value"] <= 8 and isinstance(e["value"], int)
        seen.add(e["value"])
    assert len(seen) > 1 and libs.libs[0] == [g]  # no new skill
    libs.close()


def test_crossover_operator_and_swap():
    libs = SkillLibraries(2, BASE, operators=[], seed=0)
    gene(libs, "ed_x", [{"skill": "search", "timeout": 4, "on_timeout": "next"}, {"skill": "pick_up"}, {"skill": "bring_home"}], agents=[0])
    gene(libs, "ed_y", [{"skill": "explore"}, {"skill": "pick_up"}, {"skill": "search"}], agents=[1])
    rng = np.random.default_rng(0)
    ev = []
    for _ in range(10):
        ev = Crossover(p=1.0)(libs, 0, rng)
        if ev:
            break
    assert ev and ev[0]["mate"] == 1 and ev[0]["from"] == ["ed_x", "ed_y"]
    kid = skillkit.get(ev[0]["added"])
    x, y = ["search", "pick_up", "bring_home"], ["explore", "pick_up", "search"]
    cuts = [p[:i] + q[j:] for p, q in ((x, y), (y, x)) for i in range(3) for j in range(3) if p[i] == q[j]]
    assert [s.skill for s in kid.steps] in cuts
    other = SkillLibraries(2, BASE, operators=[], seed=0)
    gene(other, "ed_z", [{"skill": "explore"}, {"skill": "search"}], agents=[0])
    gene(other, "ed_w", [{"skill": "pick_up"}, {"skill": "bring_home"}], agents=[1])
    assert Crossover(p=1.0)(other, 0, rng) == []  # nothing homologous, no swap
    (e,) = Crossover(p=1.0, swap=1.0)(other, 0, rng)
    assert e["added"] == "ed_w" and "ed_w" in other.libs[0]
    libs.close(), other.close()


def test_extract_makes_a_shared_gene():
    libs = SkillLibraries(1, BASE, operators=[], seed=0, max_skills=8)
    run = [{"skill": "search", "timeout": 4, "on_timeout": "next"}, {"skill": "pick_up"}]
    gene(libs, "ed_p", run + [{"skill": "bring_home"}], agents=[0])
    gene(libs, "ed_q", [{"skill": "explore"}] + run, agents=[0])
    ev = Extract(p=1.0, hold=True)(libs, 0, np.random.default_rng(0))
    assert len(ev) == 3
    shared = ev[0]["added"]
    assert [s.skill for s in skillkit.get(shared).steps] == ["search", "pick_up"] and shared in libs.libs[0]
    for e in ev[1:]:
        assert shared in [s.skill for s in skillkit.get(e["added"]).steps]
    libs.close()


def test_revise_applies_a_models_edits_and_drops_bad_ones():
    libs = SkillLibraries(1, BASE, operators=[], seed=0)
    g = gene(libs, "ed_r", [{"skill": "search"}, {"skill": "pick_up"}], agents=[0])
    answer = {"edits": [{"op": "add_cond", "at": 0, "slot": "until", "cond": "seed_in_sight"},
                        {"op": "delete", "at": 7},
                        {"op": "set_repeat", "at": 0, "repeat": 3}]}
    prompts = []
    rev = Revise(lambda p: prompts.append(p) or "sure: " + json.dumps(answer), always=True)
    (e,) = rev(libs, 0, np.random.default_rng(0))
    assert e["from"] == g and len(e["edits"]) == 2 and rev.calls == 1
    assert "0: search" in prompts[0] and "seed_in_sight" in prompts[0] and "no record yet" in prompts[0]
    st = skillkit.get(e["added"]).steps[0]
    assert st.until and st.repeat == 3 and libs.libs[0] == [e["added"]]
    assert Revise(lambda p: "no idea", always=True)(libs, 0, np.random.default_rng(0))[0]["error"] == "no edits"
    # without always, only genes worse than their reference are revised (no SkillValue: none)
    assert Revise(lambda p: json.dumps(answer))(libs, 0, np.random.default_rng(0)) == []
    assert rev.state_dict() == {"calls": 1}
    libs.close()


def test_definition_and_counters_survive_a_checkpoint():
    libs = SkillLibraries(1, BASE, operators=[], seed=0)
    g = gene(libs, "ed_s", [{"skill": "search"}, {"skill": "pick_up"}], agents=[0])
    assert [s["skill"] for s in definition(g, libs)["steps"]] == ["search", "pick_up"]
    for _ in range(5):
        Edit(p=1.0, weights={"insert": 1.0})(libs, 0, np.random.default_rng(3))
    sd = libs.state_dict()
    assert sd["genes"] == {"inno": libs.inno, "edits": libs.edits} and libs.inno > 0
    back = SkillLibraries(1, BASE, operators=[], seed=0)
    back.load_state_dict(sd)
    assert (back.inno, back.edits) == (libs.inno, libs.edits)
    fresh = SkillLibraries(1, BASE, operators=[], seed=0)
    assert "genes" not in fresh.state_dict()
    libs.close(), back.close(), fresh.close()
