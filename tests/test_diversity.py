"""Diversity of skill libraries: content fingerprints, genotypes, block distance, use entropy, division of labour."""
import numpy as np

from murmind import foraging, skillkit  # noqa: F401  (foraging registers its skills)
from murmind.skilllearn import SkillLibraries, SkillProposal, content_fingerprint, diversity, division_of_labour

BASE = ["explore", "search", "pick_up", "bring_home", "go_to_site"]


def comp(name, steps):
    return SkillProposal("composite", name, "test", {"steps": steps, "params": {}})


def test_content_fingerprint_ignores_names_and_sees_content():
    libs = SkillLibraries(2, BASE, operators=[], seed=0)
    a = libs.adopt(comp("dv_a", [{"skill": "search", "timeout": 5, "on_timeout": "next"}, {"skill": "pick_up"}]))
    b = libs.adopt(comp("dv_b", [{"skill": "explore", "timeout": 5, "on_timeout": "next"}, {"skill": "pick_up"}]))
    assert b == "dv_b"
    outer1 = libs.adopt(comp("dv_o1", [{"skill": a}, {"skill": "bring_home"}]))
    assert content_fingerprint(a, libs) != content_fingerprint(b, libs)
    # the same content under another name (registered directly, not through adopt's dedupe) is the same gene
    skillkit.composite("dv_a_copy", [skillkit.Step("search", {}, 5, "next"), skillkit.Step("pick_up")])
    skillkit.composite("dv_o2", [skillkit.Step("dv_a_copy"), skillkit.Step("bring_home")])
    try:
        assert content_fingerprint("dv_a_copy") == content_fingerprint(a, libs)
        assert content_fingerprint("dv_o2") == content_fingerprint(outer1, libs)
    finally:
        skillkit.unregister("dv_o2")
        skillkit.unregister("dv_a_copy")
    libs.close()


def test_diversity_counts_genotypes_and_distances():
    libs = SkillLibraries(4, BASE, operators=[], seed=0)
    a = libs.adopt(comp("dv_c", [{"skill": "search", "timeout": 5, "on_timeout": "next"}, {"skill": "pick_up"}]))
    b = libs.adopt(comp("dv_d", [{"skill": "pick_up", "timeout": 5, "on_timeout": "next"}, {"skill": "bring_home"}]))
    d = diversity(libs)
    assert d["genotypes"] == 1 and d["effective_genotypes"] == 1.0 and d["block_distance"] == 0.0 and d["largest_genotype"] == 1.0
    libs.add(0, a), libs.add(1, a), libs.add(2, b)
    d = diversity(libs)
    assert d["genotypes"] == 3 and d["genes"] == 2 and d["largest_genotype"] == 0.5
    assert 0.0 < d["block_distance"] < 1.0 and d["pairs"] == 6
    assert diversity(libs, alive=np.array([1, 1, 0, 0]))["genotypes"] == 1
    # plain lists work, and the measurement is deterministic
    assert diversity([[a], [a], [b], []], seed=0) == diversity([[a], [a], [b], []], seed=0)
    libs.close()


def test_use_entropy_and_division_of_labour():
    assert division_of_labour(np.array([[5, 5], [5, 5]])) == 0.0
    assert division_of_labour(np.array([[10, 0], [0, 10]])) == 1.0
    d = diversity([[], []], usage=[{"search": 4, "pick_up": 4}, {"search": 8}])
    assert d["primitives"] == {"pick_up": 4, "search": 12}
    assert 0.0 < d["dol"] < 1.0 and d["use_entropy"] > 0.0


def test_record_writes_diversity_and_can_be_switched_off():
    libs = SkillLibraries(3, BASE, operators=[], seed=0)
    assert "diversity" in libs.record()
    libs.close()
    off = SkillLibraries(3, BASE, operators=[], seed=0, diversity=False)
    assert "diversity" not in off.record()
    off.close()
