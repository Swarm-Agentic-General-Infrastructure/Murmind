"""Skill genes: blocks with conditions, alternatives and repeats; conditions evaluated for all agents; text form;
validation; alleles; legacy composites unchanged."""
import numpy as np
import pytest
import warp as wp

from murmind import AgentSpec, World, WorldConfig, foraging, genes, skillkit  # noqa: F401  (foraging registers its skills)
from murmind.conditions import PREDICATES, Conditions, parse_cond, parse_until, predicate
from murmind.skillkit import Param, SkillContext, SkillError, Step
from murmind.skilllearn import SkillLibraries, SkillProposal, diversity, validate


@predicate(name="t_left_half", params={"x": Param(-100.0, 100.0, 0.0)}, description="x below a value")
def t_left_half(i: int, ctx: SkillContext, q: skillkit.Params):
    return ctx.pos[i][0] < q.x


@pytest.fixture
def world():
    x = np.array([-5, -1, 0.5, 2, 4, 8], float)
    w = World(WorldConfig(half_size=10.0, seed=1, device="cpu"), AgentSpec(pos=np.stack([x, np.zeros(6)], 1)))
    w.set_skill(slice(None), skillkit.get("stop"), [])
    w.step()
    return w


def test_parse_conditions():
    c = parse_cond("t_left_half(x=2)")
    assert c.name == "t_left_half" and c.args == (("x", 2.0),) and c.text() == "t_left_half(x=2)"
    assert parse_cond("t_left_half( x = $thr )").args == (("x", "$thr"),)
    assert parse_until("neighbors_at_least(k=2) -> wake")[1] == "wake"
    assert parse_until("t_left_half")[1] == "done"
    for bad in ("nope", "t_left_half(y=1)", "t_left_half(x=1000)", "t_left_half(x=a)", "t_left_half -> later"):
        with pytest.raises(SkillError):
            parse_until(bad)


def test_conditions_table_on_device_with_per_agent_values(world):
    cond = Conditions(world)
    a = cond.column(parse_cond("t_left_half(x=1)"))
    b = cond.column(parse_cond("t_left_half(x=$thr)"))
    cond.set_values(parse_cond("t_left_half(x=$thr)"), 5, {"x": 9.0})
    t = cond.evaluate()
    assert t.shape == (6, 2)
    assert t[:, a].tolist() == [True, True, True, False, False, False]
    assert t[:, b].tolist() == [True, True, False, False, False, True]  # default 0, agent 5 at 9
    assert "neighbors_at_least" in PREDICATES and "message_received" in PREDICATES


def test_blocks_validate_and_text_form():
    g = skillkit.composite("g_fetch", [
        Step("go_to_site", {"x": "$x", "y": "$y"}, unless=["t_left_half(x=$thr)"]),
        Step("pick_up", alts=[{"skill": "search", "when": ["t_left_half"]}], repeat=4, until=["neighbors_at_least(k=3)"]),
        Step("bring_home", timeout=20, on_timeout="next", on_fail="next")],
        params={"x": (-10, 10, None), "y": (-10, 10, None), "thr": (-10, 10, 0.0)})
    try:
        assert genes.structured("g_fetch") and not genes.structured("explore")
        assert genes.line("g_fetch") == ("g_fetch(x, y, thr): go_to_site(x=$x, y=$y) [!t_left_half(x=$thr)] → "
                                         "(pick_up | search [t_left_half]) ×4 [until neighbors_at_least(k=3)] → "
                                         "bring_home [≤20s; on fail next]")
        assert genes.conditions_of("g_fetch") == ["t_left_half", "neighbors_at_least"]
        d = skillkit.to_dict("g_fetch")
        assert d["steps"][1]["repeat"] == 4 and "repeat" not in d["steps"][0] and "inno" not in d["steps"][0]
    finally:
        skillkit.unregister("g_fetch")
    bad = [([Step("explore", repeat=0)], "repeat"), ([Step("explore", on_fail="maybe")], "on_fail"),
           ([Step("explore", when=["t_left_half(x=$nope)"])], "parameter"), ([Step("explore", when=["unknown"])], "unknown"),
           ([Step("explore", alts=[{"skill": "search", "foo": 1}])], "alternative"),
           ([Step("explore", until=["a", "b", "c", "d"])], "at most"), ([Step("explore", when=["t_left_half"])] * 17, "blocks")]
    for steps, msg in bad:
        with pytest.raises(SkillError, match=msg):
            skillkit.composite("g_bad", steps)


def test_legacy_composite_serializes_as_before():
    skillkit.composite("g_old", [Step("explore", timeout=5, on_timeout="next"), Step("pick_up")])
    try:
        assert skillkit.to_dict("g_old")["steps"] == [
            {"skill": "explore", "args": {}, "timeout": 5, "on_timeout": "next"},
            {"skill": "pick_up", "args": {}, "timeout": None, "on_timeout": "wake"}]
        assert not genes.structured("g_old")
    finally:
        skillkit.unregister("g_old")


def test_proposals_with_blocks_and_duplicates():
    steps = [{"skill": "search", "until": ["neighbors_at_least(k=2)"], "repeat": 3}, {"skill": "pick_up"}]
    p = SkillProposal("composite", "g_prop", "d", {"steps": steps, "params": {}})
    assert validate(p).ok
    p.register()
    try:
        plain = SkillProposal("composite", "g_prop2", "d", {"steps": [{"skill": "search"}, {"skill": "pick_up"}], "params": {}})
        assert validate(plain).ok  # same skills, other regulation: not a duplicate
        same = SkillProposal("composite", "g_prop3", "d", {"steps": [dict(s, inno=7) for s in steps], "params": {}})
        assert any("duplicate" in e for e in validate(same).errors)
        wrong = SkillProposal("composite", "g_prop4", "d", {"steps": [{"skill": "search", "repeat": 99}], "params": {}})
        assert any("repeat" in e for e in validate(wrong).errors)
    finally:
        skillkit.unregister("g_prop")


def test_alleles_inherit_and_count_in_diversity():
    libs = SkillLibraries(3, ["explore", "search", "pick_up"], operators=[], seed=0)
    name = libs.adopt(SkillProposal("composite", "g_al", "d", {
        "steps": [{"skill": "search", "repeat": "$n"}, {"skill": "pick_up"}],
        "params": {"n": {"low": 1, "high": 8, "default": 2, "kind": "int"}}}))
    for a in range(3):
        libs.add(a, name)
    assert diversity(libs)["genotypes"] == 1
    assert libs.set_allele(0, name, {"n": 5.4}) == {"n": 5}
    assert libs.set_allele(1, name, {"n": 99}) == {"n": 8}
    assert libs.set_allele(2, name, {"n": 2}) == {}  # the default: no allele
    d = diversity(libs)
    assert d["genotypes"] == 3 and d["allele_spread"] > 0
    libs.inherit([2], [0])
    assert libs.allele(2, name) == {"n": 5}
    st = libs.state_dict()
    libs.alleles = [{} for _ in range(3)]
    libs.load_state_dict(st)
    assert libs.allele(1, name) == {"n": 8}
    libs.remove(1, name)
    assert libs.allele(1, name) == {}
    with pytest.raises(SkillError):
        libs.set_allele(1, name, {"n": 3})
    libs.close()


def test_foraging_conditions_compile_and_hold():
    from murmind.bench.foraging import Foraging, build_scene

    p = dict(Foraging.defaults, n=6, seeds=40, half_size=6.0, cuda_graph=False)
    sc = build_scene(p, 0, "cpu")
    w = sc.world
    w.set_skill(slice(None), skillkit.get("stop"), [])
    w.step(10)
    cond = Conditions(w)
    cols = [cond.column(parse_cond(t)) for t in ("carrying", "seed_in_sight(sense=100)", "at_home(tolerance=50)",
                                                  "seed_in_sight(sense=0)")]
    t = cond.evaluate()
    assert not t[:, cols[0]].any() and t[:, cols[1]].all() and t[:, cols[2]].all() and not t[:, cols[3]].any()
