"""Keeping libraries diverse: self-adapted mutation scales, species and fitness sharing, protection, rare skills, archive."""
from types import SimpleNamespace

import numpy as np

from murmind import foraging, skillkit  # noqa: F401  (foraging registers its skills)
from murmind.skilllearn import (Archive, Edit, Forget, FromArchive, Rare, SelfAdapt, SharedFitness, SkillLibraries,
                                SkillProposal, species)

BASE = ["explore", "search", "pick_up", "bring_home", "go_to_site"]


def gene(libs, name, steps, agents=()):
    n = libs.adopt(SkillProposal("composite", name, "d", {"steps": steps, "params": {}}))
    assert n is not None
    for a in agents:
        libs.add(a, n)
    return n


def two_kinds(n=6):
    libs = SkillLibraries(n, BASE, operators=[], seed=0)
    a = gene(libs, "mt_a", [{"skill": "search", "timeout": 3, "on_timeout": "next"}, {"skill": "pick_up"}], range(n // 2))
    b = gene(libs, "mt_b", [{"skill": "explore", "timeout": 3, "on_timeout": "next"}, {"skill": "bring_home"}], range(n // 2, n))
    return libs, a, b


def test_self_adapt_scales_are_inherited_and_scale_edit_rates():
    libs, a, _ = two_kinds()
    op = SelfAdapt(tau=0.5)
    rng = np.random.default_rng(0)
    for k in range(6):
        op(libs, k, rng)
    assert libs.mutation_scale is not None and len(set(libs.mutation_scale.round(6))) == 6
    libs.inherit([5], [0])
    assert libs.mutation_scale[5] == libs.mutation_scale[0]
    libs.mutation_scale[:] = 0.0  # a zero scale never edits
    assert all(Edit(p=1.0)(libs, k, rng) == [] for k in range(6))
    assert "maintenance" in libs.record() and libs.record()["maintenance"]["mutation_scale"]["max"] == 0.0
    sd = libs.state_dict()
    back = SkillLibraries(6, BASE, operators=[], seed=0)
    back.load_state_dict(sd)
    assert np.array_equal(back.mutation_scale, libs.mutation_scale)
    libs.close(), back.close()


def test_species_and_fitness_sharing():
    libs, a, b = two_kinds(6)
    libs.libs[5] = []  # a third, empty library
    sp, reps = species(libs, threshold=0.3)
    assert sp.tolist() == [0, 0, 0, 1, 1, 2] and len(reps) == 3
    sp2, _ = species(libs, 0.3, alive=np.array([0, 0, 0, 1, 1, 1]))
    assert sp2.tolist() == [-1, -1, -1, 0, 0, 1]
    # the lone agent's share is larger than any member's of a big species with the same score
    picks = []

    def record(shared, rng, alive):
        picks.append(shared)
        return np.arange(6)

    sel = SharedFitness(libs, threshold=0.3, select=record)
    sel(np.ones(6), np.random.default_rng(0))
    assert picks[0][5] > picks[0][3] > picks[0][0]
    assert libs.record()["maintenance"]["species"] == 3
    libs.close()


def test_protection_keeps_new_skills_from_forgetting():
    libs, a, _ = two_kinds(2)
    libs.protect = 2
    g = gene(libs, "mt_new", [{"skill": "pick_up", "timeout": 2, "on_timeout": "next"}, {"skill": "bring_home"}], [0])
    libs.idle[0] = {s: 9 for s in libs.libs[0]}
    out = Forget(after=1)(libs, 0, np.random.default_rng(0))
    assert [e["removed"] for e in out] == [a] and libs.libs[0] == [g]  # mt_a was born before protect was set
    libs.record(), libs.record()
    assert not libs.protected(g)
    assert [e["removed"] for e in Forget(after=1)(libs, 0, np.random.default_rng(0))] == [g]
    libs.close()


def test_rare_accepts_skills_few_hold():
    libs, a, b = two_kinds(6)
    lone = gene(libs, "mt_c", [{"skill": "pick_up", "timeout": 2, "on_timeout": "next"}, {"skill": "explore"}], [0])
    tr = SimpleNamespace(libs=libs, alive=np.ones(6, bool))
    rng = np.random.default_rng(0)
    assert Rare(share=0.3)(tr, 4, {"skill": lone}, rng)
    assert not Rare(share=0.3)(tr, 4, {"skill": a}, rng)  # half of them hold it
    assert not Rare(share=0.3, then=lambda *x: False)(tr, 4, {"skill": lone}, rng)
    assert Rare(share=0.3, common=1.0)(tr, 4, {"skill": a}, rng)
    libs.close()


def test_archive_keeps_elites_registered_and_seeds_libraries():
    libs, a, b = two_kinds(4)
    arc = Archive(libs, bins=(2, 2))
    assert arc.update(np.array([1.0, 2.0, 0.5, 3.0])) >= 1
    assert [e["score"] for e in arc.cells.values()] == [3.0]  # one gene of two blocks each: the same cell
    for k in range(4):
        libs.remove(k, a), libs.remove(k, b)
    libs.prune()
    assert b in skillkit.REGISTRY and a not in skillkit.REGISTRY  # the elite's skill is held by the archive
    (e,) = FromArchive(arc, p=1.0)(libs, 0, np.random.default_rng(0))
    assert e["added"] and libs.libs[0] == [b]
    r = libs.record()["maintenance"]["archive"]
    assert r["cells"] == len(arc.cells) and r["best"] == 3.0
    sd = libs.state_dict()
    back = SkillLibraries(4, BASE, operators=[], seed=0)
    Archive(back, bins=(2, 2))
    back.load_state_dict(sd)
    assert back.archive.cells == arc.cells
    libs.close(), back.close()


def test_default_libraries_have_no_maintenance_state():
    libs, a, b = two_kinds(4)
    assert "maintenance" not in libs.record() and "maintain" not in libs.state_dict() and not libs.protected(a)
    libs.close()
