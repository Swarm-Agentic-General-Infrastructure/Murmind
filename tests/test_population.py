"""Population policies of a Lifecycle: fixed, floor, cap and logistic under deaths, the parent rules of refills,
refills that inherit skill libraries, checkpoints, and the scenario keys."""
import json

import numpy as np
import pytest
import warp as wp

from _util import ROOT
from murmind import AgentSpec, Skill, World, WorldConfig, registry, scenario
from murmind.ecology import EcologyConfig, uniform_resources
from murmind.environment import Environment
from murmind.evolution import Genome, Lifecycle, PopulationPolicy, forage_genome
from murmind.scenario import ScenarioError


def world(n=300, alive=100, seed=0):
    rng = np.random.default_rng(seed)
    w = World(WorldConfig(half_size=12.0, seed=seed, device="cpu"), AgentSpec(pos=rng.uniform(-10, 10, (n, 2))))
    w.set_skill(slice(None), Skill.FLOCK)
    if alive < n:
        w.kill(np.arange(alive, n))
    return w


def lifecycle(w, population, ready=lambda w: np.zeros(w.n, bool), **kw):
    return Lifecycle(w, Genome([], [], [], []), skill="flock", ready=ready, population=population, seed=0, **kw)


def test_fixed_keeps_the_target_under_heavy_death(tmp_path):
    w = world()
    lc = lifecycle(w, "fixed", log_path=str(tmp_path / "births.jsonl"))
    assert lc.target == 100
    rng = np.random.default_rng(1)
    for _ in range(30):
        a = np.flatnonzero(w.alive.numpy())
        w.kill(rng.choice(a, int(0.6 * len(a)), replace=False))  # 60% die between two birth rounds
        w.step(lc.every)
        assert w.n_alive == 100
    assert lc.refills == lc.births == lc.deaths_seen > 1000
    lc.close()
    rows = [json.loads(x) for x in open(tmp_path / "births.jsonl")]
    assert len(rows) == lc.births and all(r["refill"] is True for r in rows)


def test_fixed_earned_births_first_then_refills(tmp_path):
    w = world()
    ready = np.zeros(w.n, bool)
    ready[:10] = True
    lc = lifecycle(w, {"mode": "fixed", "size": 120}, ready=lambda w: ready, log_path=str(tmp_path / "b.jsonl"))
    w.step(lc.every)
    assert w.n_alive == 120 and lc.births == 20 and lc.refills == 10
    lc.close()
    rows = [json.loads(x) for x in open(tmp_path / "b.jsonl")]
    earned = [r for r in rows if "refill" not in r]
    assert len(earned) == 10 and {r["parent"] for r in earned} == set(range(10))


def test_floor_cap_logistic():
    rng = np.random.default_rng(2)
    w = world()
    lc = lifecycle(w, {"mode": "floor", "size": 80})
    for _ in range(10):
        a = np.flatnonzero(w.alive.numpy())
        w.kill(rng.choice(a, len(a) // 2, replace=False))
        n = w.n_alive
        w.step(lc.every)
        assert w.n_alive == max(n, 80)
    lc.close()

    w = world()
    lc = lifecycle(w, {"mode": "cap", "size": 130}, ready=lambda w: np.ones(w.n, bool))
    w.step(lc.every)
    assert w.n_alive == 130 and lc.refills == 0
    w.step(5 * lc.every)
    assert w.n_alive == 130
    lc.close()

    w = world(alive=10)
    r, K = 0.5, 200
    lc = lifecycle(w, {"mode": "logistic", "size": K, "growth": r})
    dt = lc.every / w.cfg.physics_hz
    n, carry, seen = 10, 0.0, []
    for _ in range(80):
        carry += r * n * (1 - n / K) * dt
        n, carry = min(K, n + int(carry)), carry - int(carry)
        w.step(lc.every)
        seen.append(w.n_alive)
        assert w.n_alive == n
    assert seen == sorted(seen) and seen[-1] > 0.9 * K and max(seen) <= K


def rule_draws(name, n_draws=20000, **opts):
    w = world(n=400, alive=400)
    w.kill(np.arange(300, 400))
    living = np.flatnonzero(w.alive.numpy())
    rule = registry.get("parent", name)(**opts)
    return w, living, rule(w, living, np.full(n_draws, 350), np.random.default_rng(7))


def test_parent_uniform():
    _, living, p = rule_draws("uniform")
    assert np.isin(p, living).all()
    c = np.bincount(p, minlength=300)
    assert abs(c.mean() - 20000 / 300) < 1e-9 and c.std() / c.mean() < 0.2  # Poisson: ~0.12


def test_parent_fitness():
    s = np.zeros(400)
    s[:300] = np.arange(300) % 10  # 0..9; zero scores never chosen
    _, living, p = rule_draws("fitness", score=lambda w: s)
    assert (s[p] > 0).all()
    expect = (np.arange(10) ** 2).sum() / np.arange(10).sum()  # E[s] under p ~ s
    assert abs(s[p].mean() - expect) < 0.05
    _, _, q = rule_draws("fitness", score=lambda w: np.zeros(400))  # all zero: uniform
    assert len(np.unique(q)) > 280


@pytest.mark.parametrize("k", [1, 3, 6])
def test_parent_tournament(k):
    s = np.arange(400, dtype=float)
    _, living, p = rule_draws("tournament", score=lambda w: s, k=k)
    q = (p + 0.5) / 300  # rank quantile among the living (the score is the index)
    assert abs(q.mean() - k / (k + 1)) < 0.01  # mean of the max of k uniforms


def test_parent_tournament_by_attribute():
    w = world(n=50, alive=50)
    w.add_attribute("energy", wp.float32, 0.0)
    e = np.zeros(50, np.float32)
    e[7] = 5.0
    w.attr["energy"].assign(e)
    rule = registry.get("parent", "tournament")(score="energy", k=50)
    p = rule(w, np.arange(50), np.arange(2000), np.random.default_rng(0))
    assert (p == 7).mean() > 0.6  # 1 - (49/50)^50


def test_parent_local():
    w = world(n=400, alive=400, seed=3)
    pos = w.pos.numpy()[:, :2]
    w.kill(np.arange(300, 400))
    living = np.arange(300)
    rule = registry.get("parent", "local")(radius=2.0)
    slots = np.repeat(np.arange(300, 400), 50)
    p = rule(w, living, slots, np.random.default_rng(0))
    d = np.linalg.norm(pos[p] - pos[slots], axis=1)
    near = np.array([np.linalg.norm(pos[living] - pos[j], axis=1).min() <= 2.0 for j in slots])
    assert (d[near] <= 2.0).all()
    nearest = np.array([living[np.linalg.norm(pos[living] - pos[j], axis=1).argmin()] for j in slots])
    assert (p[~near] == nearest[~near]).all()
    for j in np.unique(slots[near])[:20]:  # uniform among the neighbors: most of them drawn
        cand = np.flatnonzero(np.linalg.norm(pos[living] - pos[j], axis=1) <= 2.0)
        if len(cand) <= 4:
            assert set(p[slots == j]) == set(cand)


def test_refills_inherit_libraries(tmp_path):
    from murmind.skilllearn import SkillLibraries

    from test_libraries import BASE, adopt_two

    n = 60
    w = world(n=n, alive=30)
    lc = lifecycle(w, "fixed", log_path=str(tmp_path / "b.jsonl"))
    libs = SkillLibraries(n, BASE, operators=[], seed=0)
    adopt_two(libs)
    for k in range(30):
        libs.libs[k] = ["sp"] if k % 2 else ["sp_2"]
    libs.attach(lc, vary=False)
    seen = []
    lc.on_birth.append(lambda ch, pa, refill: seen.append((ch.copy(), pa.copy(), refill.copy())))
    w.kill(np.arange(0, 30, 3))
    w.step(lc.every)
    assert w.n_alive == 30
    ch, pa, rf = seen[0]
    assert rf.all() and len(ch) == 10
    assert all(libs.libs[c] == libs.libs[p] for c, p in zip(ch, pa))
    assert (lc.generation[ch] == lc.generation[pa] + 1).all()


def build_ckpt():
    rng = np.random.default_rng(0)
    g = forage_genome(0.05)
    w = World(WorldConfig(half_size=12, seed=0, device="cpu", ecology=EcologyConfig(initial_energy=2.0)),
              AgentSpec(pos=rng.uniform(-11, 11, (200, 2))), Environment(resources=uniform_resources(12, 300.0)))
    p = np.zeros((200, 8), np.float32)
    p[:80] = g.random(80, rng)
    w.assign_skills(np.full(200, int(Skill.FORAGE)), p)
    w.kill(np.arange(80, 200))
    lc = Lifecycle(w, g, seed=0, reproduce_at=3.0,
                   population={"mode": "logistic", "size": 150, "growth": 0.03,
                               "parent": {"type": "tournament", "score": "energy", "k": 3}})
    return w, lc


def test_checkpoint_round_trip(tmp_path):
    a, la = build_ckpt()
    a.step(1500)
    ck = tmp_path / "half.mckpt"
    a.save(ck)
    a.step(1500)
    b, lb = build_ckpt()
    b.restore(ck)
    b.step(1500)
    assert la.refills > 0 and la.births > la.refills
    assert la.stats() == lb.stats() and la._carry == lb._carry and la.target == lb.target
    for k, v in a.agent_state().items():
        assert np.array_equal(v, b.agent_state()[k]), k


def test_policy_and_scenario_validation():
    with pytest.raises(ValueError, match="mode"):
        PopulationPolicy("fixd")
    with pytest.raises(ValueError, match="needs a size"):
        PopulationPolicy("floor")
    base = {"vars.n_max": 300, "vars.n0": 100, "vars.half": 12.0, "duration": 2, "world.device": "cpu",
            "record": None}
    path = ROOT / "examples" / "scenarios" / "evolution_field.yaml"
    for bad, msg in [("fixd", "did you mean 'fixed'"), ({"mode": "cap"}, "needs a size"),
                     ({"mode": "fixed", "sise": 3}, "did you mean 'size'"),
                     ({"mode": "logistic", "size": 9, "growth": 0}, "growth: must be positive"),
                     ({"mode": "fixed", "parent": "tournamnt"}, "did you mean 'tournament'"),
                     ({"mode": "fixed", "parent": {"type": "tournament", "score": "energy", "kk": 2}}, "did you mean 'k'"),
                     ({"mode": "fixed", "parent": {"type": "fitness", "score": {"type": "delivries"}}},
                      "did you mean 'deliveries'")]:
        with pytest.raises(ScenarioError, match=msg):
            scenario.load(path, overrides={**base, "lifecycle.population": bad})
    run = scenario.load(path, overrides={**base, "lifecycle.population": {
        "mode": "fixed", "parent": {"type": "fitness", "score": {"type": "attribute", "name": "energy"}}}}).build(write=False)
    assert run.lifecycle.population.mode == "fixed" and run.lifecycle.target == 100
    run.world.kill(np.arange(50))
    run.world.step(run.lifecycle.every)
    assert run.world.n_alive == 100 and run.lifecycle.refills > 0
    run.close()
    assert "#### lifecycle.population" in scenario.reference()
