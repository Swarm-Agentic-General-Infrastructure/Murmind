"""Learned skills (policy features, in-kernel and batch executors, termination), proposals of learned skills, the RL
interface (features, spaces, skill choice), admission rules that count usage, and ab_test call counts."""
import json

import numpy as np
import pytest

from _util import ROOT, run_python
from murmind import AgentSpec, Skill, World, WorldConfig, skillkit
from murmind.learned import BatchExecutor, Features, Policy, learned_skill
from murmind.rl import Choices, ParallelSwarmEnv, SwarmEnv
from murmind.sensors import Neighbors
from murmind.skillkit import Param

KEYS = ["neighbors:3", "self:nbr_count", "self:vel_body", "param:count", "sensor:neighbors.count"]
PARAMS = {"speed": Param(0.1, "max_speed", 0.5, "speed"), "count": Param(1, 8, 3, "int")}
TERM = [{"when": "self:nbr_count", "op": ">=", "value": "$count"}]


def build(seed=0, n=60):
    rng = np.random.default_rng(seed)
    w = World(WorldConfig(half_size=10, seed=seed, device="cpu"),
              AgentSpec(pos=rng.uniform(-8, 8, (n, 2)), k_nearest=7, sense_radius=3.0))
    w.set_skill(slice(None), Skill.FLOCK)
    w.add_sensor(Neighbors())
    return w


def policy(w, seed=1):
    return Policy.init(KEYS, w, hidden=(8,), seed=seed)


def register(w, name="gather", executor="warp", seed=1):
    return learned_skill(name, policy(w, seed), PARAMS, "Move toward robots until you see count of them.", scale="$speed",
                         termination=TERM, executor=executor)


@pytest.fixture
def gather():
    return register(build())


def body_action(pol, obs, speed=0.5):
    a = pol.forward(obs) * speed
    nrm = np.linalg.norm(a, axis=1, keepdims=True)
    return a * np.minimum(1.0, speed / np.maximum(nrm, 1e-9))


def test_features_match_numpy():
    w = build()
    w.step(20)
    x = Features(["self:vel_body", "self:nbr_count", "neighbors:2"]).bind(w).read(w)
    v, h = w.vel.numpy(), w.heading.numpy()
    ref = np.stack([v[:, 0] * h[:, 0] + v[:, 1] * h[:, 1], -v[:, 0] * h[:, 1] + v[:, 1] * h[:, 0]], 1)
    assert np.allclose(x[:, :2], ref, atol=1e-6)
    assert np.array_equal(x[:, 2], w.nbr_count.numpy())
    cap = w.cfg.neighbor_capacity
    i = int(np.argmax(w.nbr_count.numpy()))
    j = w.nbr.numpy()[i * cap]
    d = w.pos.numpy()[j] - w.pos.numpy()[i]
    assert np.allclose(x[i, 3:5], [d[0] * h[i, 0] + d[1] * h[i, 1], -d[0] * h[i, 1] + d[1] * h[i, 0]], atol=1e-5)
    lonely = np.nonzero(w.nbr_count.numpy() == 0)[0]
    assert np.all(x[lonely, 3:] == 0)


def test_registered_learned_skill(gather):
    assert gather.kind == "learned" and gather.tool == "gather"
    assert any(s["name"] == "gather" and set(s["parameters"]["properties"]) == {"speed", "count"}
               for s in skillkit.skill_schemas())
    ctx = type("C", (), {"refs": {}, "visible": set(), "max_speed": 0.8, "half_size": 10.0, "defaults": None})()
    sid, row = skillkit.validate_call("gather", {"speed": 0.79, "count": 4}, ctx)
    assert sid == gather.id and np.allclose(row, [0.79, 4.0])


def test_kernel_policy_matches_numpy(gather):
    ids = np.arange(20)
    w = build(3)
    w.step(10)
    w.set_skill(ids, "gather", {"speed": 0.5, "count": 8})
    w._sense_and_act()
    assert np.all(w.status.numpy()[ids][w.nbr_count.numpy()[ids] < 8] == 0), "RUNNING below count"
    w3 = build(3)
    w3.step(10)
    w3.turn_rate.assign(np.full(w3.n, 1e6, np.float32))  # no turn limit: v_des is the command
    w3.set_skill(ids, "gather", {"speed": 0.5, "count": 8})
    h0 = w3.heading.numpy().copy()
    w3._sense_and_act()  # fresh neighbor lists, skills run, heading turned
    w3.heading.assign(h0)  # the heading the kernel saw
    obs = gather.learned.features.read(w3, ids, np.tile([0.5, 8.0], (20, 1)))
    a = body_action(gather.learned.policy, obs)
    sp = np.linalg.norm(w3.v_des.numpy()[ids, :2], axis=1)
    want = np.linalg.norm(a, axis=1) * np.maximum(0.0, np.cos(np.arctan2(a[:, 1], a[:, 0])))  # the body slows while turning
    assert np.allclose(sp, want, atol=1e-5)


def test_termination(gather):
    w = build(4)
    w.step(10)
    w.set_skill(np.arange(w.n), "gather", {"speed": 0.5, "count": 1})
    w.step(w.ticks_per_skill)
    st, c = w.status.numpy(), w.nbr_count.numpy()
    assert np.all(st[c >= 1] == 1) and np.all(st[c < 1] == 0)


def test_batch_executor_equals_policy():
    spec = register(build(), "gather_b", "batch")
    ids = np.arange(20)
    w = build(5)
    w.step(10)
    w.turn_rate.assign(np.full(w.n, 1e6, np.float32))
    ex = BatchExecutor(w, "gather_b")
    w.attach(ex)
    w.set_skill(ids, "gather_b", {"speed": 0.5, "count": 8})
    ex.on_tick(w)
    act = w.attr["policy_act_gather_b"].numpy()[ids]
    obs = spec.learned.features.read(w, ids, np.tile([0.5, 8.0], (20, 1)))
    assert np.allclose(act, spec.learned.policy.forward(obs), atol=1e-6)
    w.step(w.ticks_per_skill)
    assert ex.calls >= 2


def test_library_and_policy_file(gather, tmp_path):
    skillkit.preset("gather_fast", "gather", {"speed": 0.9}, "Gather quickly.", expose=["count"])
    lib = tmp_path / "lib.jsonl"
    skillkit.save_library(str(lib), ["gather", "gather_fast"])
    assert [json.loads(line)["kind"] for line in open(lib)] == ["learned", "preset"]
    pfile = tmp_path / "gather.policy.json"
    gather.learned.policy.save(str(pfile))
    assert Policy.load(str(pfile)).to_dict() == gather.learned.policy.to_dict()


def test_learned_proposals(gather):
    from murmind.skilllearn import SkillProposal, validate

    d = {k: v for k, v in skillkit.to_dict("gather").items() if k in ("policy", "params", "scale", "termination", "executor")}
    c = validate(SkillProposal("learned", "gather2", "Gather (copy).", d))
    assert not c.ok and "duplicate of learned skill 'gather'" in c.errors[0]
    d2 = dict(d, policy=policy(build(), 7).to_dict())
    assert validate(SkillProposal("learned", "gather2", "Gather (other).", d2)).ok
    assert SkillProposal("learned", "gather2", "Gather (other).", d2).register().kind == "learned"
    bad = dict(d2, policy=dict(d2["policy"], obs=["self:pos", *d2["policy"]["obs"][1:]]))
    c = validate(SkillProposal("learned", "gather3", "x", bad))
    assert not c.ok and "unknown observation feature 'self:pos'" in c.errors[0]
    assert not validate(SkillProposal("learned", "gather3", "x", dict(d2, termination=[{"when": "self:vel_body", "value": 1}]))).ok
    c = validate(SkillProposal("code", "foo", "x", {}))
    assert not c.ok and "unknown kind 'code'" in c.errors[0]
    c = validate(SkillProposal("preset", "release2", "x", {"base": "stop", "values": {}}))
    assert not c.ok and "no parameters" in c.errors[0]
    skillkit.unregister("gather2")
    assert "gather2" not in skillkit.REGISTRY


def test_rl_features_spaces_skill_choice(gather):
    from murmind.fields import FieldGrid

    skillkit.preset("gather_fast", "gather", {"speed": 0.9}, "Gather quickly.", expose=["count"])
    w6 = build(6)
    g = FieldGrid.arena(10, 1.0)
    yy, xx = np.mgrid[0:g.shape[0], 0:g.shape[1]]
    w6.add_field("heat", g, init=(xx * 1.0).astype(np.float32))
    w6.add_objects(np.array([[0.0, 0.0], [3.0, 0.0]]), radius=0.3)
    env = SwarmEnv(lambda: w6, agents=np.arange(10), obs=["field:heat", "field_grad:heat", "objects:2:50", "skill:gather"],
                   action=Choices(["flock", "stop", "gather_fast", ("gather", {"count": 2})]), horizon=5)
    o = env.reset(seed=1)
    assert o.shape == (10, 1 + 2 + 6 + gather.learned.features.dim)
    p = w6.pos.numpy()[:10]
    col = np.clip(((p[:, 0] + 10) / 1.0).astype(int), 0, g.shape[1] - 1)
    assert np.allclose(o[:, 0], col)
    assert np.all(o[:, 5] == 1) and np.all(o[:, 8] == 1)
    sp = env.action_space
    assert (sp["n"] if isinstance(sp, dict) else sp.n) == 4
    osp = env.observation_space
    assert (osp["shape"] if isinstance(osp, dict) else list(osp.shape)) == [o.shape[1]]
    env.step(np.array([0, 1, 2, 3, 0, 1, 2, 3, 0, 1]))
    sk = w6.skill.numpy()[:10]
    assert list(sk[:4]) == [int(Skill.FLOCK), int(Skill.STOP), gather.id, gather.id]
    assert np.isclose(w6.params.numpy()[2, 0], 0.9) and w6.params.numpy()[3, 1] == 2.0
    pz = ParallelSwarmEnv(env)
    pz.reset(seed=2)
    pz.step({"agent_0": 1})
    assert pz.action_space("agent_0") == env.action_space or isinstance(env.action_space, dict)
    assert w6.skill.numpy()[0] == int(Skill.STOP)
    # a composite choice advances on DONE
    skillkit.composite("go_then_stop", [{"skill": "gather", "args": {"count": 1}}, {"skill": "stop"}], description="x")
    w7 = build(7)
    env7 = SwarmEnv(lambda: w7, agents=np.arange(30), obs=["self:nbr_count"], action="skill_choice:go_then_stop,flock")
    env7.reset(seed=0)
    env7.step(np.zeros(30, int))
    env7.step(np.zeros(30, int))
    st = w7.skill.numpy()[:30]
    assert np.any(st == int(Skill.STOP)) and np.all(np.isin(st, [int(Skill.STOP), gather.id]))


def test_admission_rules_count_usage():
    from murmind.cognition import CALLS
    from murmind.skilllearn import ABResult, Arm, BetterThanBaseline, UsedAtLeast

    r = ABResult("x", {}, "m", True, [1, 2], Arm("baseline", [], [1.0, 1.1]), Arm("x", [], [5.0, 5.1], calls=[0, 1]))
    assert BetterThanBaseline()(r)
    assert not BetterThanBaseline(min_calls=3)(r)
    assert UsedAtLeast(1, then=BetterThanBaseline())(r) and not UsedAtLeast(1, per_seed=True)(r)
    assert "calls" not in Arm("b", [], [1.0]).to_dict()
    assert isinstance(CALLS, dict)


def test_ab_test_records_calls():
    from murmind.bench.core import Episode
    from murmind.cognition import Cognition, CognitionConfig
    from murmind.inference import Gateway, MockBackend, ModelController, ServerModel, default_prompt
    from murmind.skilllearn import BetterThanBaseline, SkillProposal, UsedAtLeast, ab_test

    def make(scene, skills, seed, device):
        rng = np.random.default_rng(seed)
        w = World(WorldConfig(half_size=10, seed=seed, device="cpu"), AgentSpec(pos=rng.uniform(-8, 8, (20, 2))))
        w.set_skill(slice(None), Skill.STOP)

        def respond(prompt):
            use = "slow_flock" if ("slow_flock" in skills and scene.get("use", True)) else "flock"
            return json.dumps({"skill_calls": [{"skill": use}]})

        gw = Gateway(MockBackend(respond, ServerModel()))
        ctrl = ModelController(gw, lambda i, e, o: default_prompt(i, e, o, ""))
        Cognition(w, [(np.arange(20), ctrl)], CognitionConfig(heartbeat=2.0), gateway=gw,
                  offer=lambda a, o, e: list(skills) + ["flock"])
        return Episode(w, 6.0, lambda: {"speed": float(np.linalg.norm(w.vel.numpy()[:, :2], axis=1).mean())},
                       lambda s: {"speed": s[-1]["speed"]})

    p = SkillProposal("preset", "slow_flock", "Flock slowly.", {"base": "flock", "values": {"speed": 0.2}})
    r0 = ab_test(p, make, {}, [1, 2], "speed", higher=False, device="cpu")
    assert r0.candidate.calls == [] and "calls" not in r0.to_dict()["candidate"]
    r1 = ab_test(p, make, {}, [1, 2], "speed", higher=False, device="cpu", rule=UsedAtLeast(5, then=BetterThanBaseline(margin=0.0)))
    assert len(r1.candidate.calls) == 2 and min(r1.candidate.calls) >= 20 and r1.candidate.values == r0.candidate.values
    r2 = ab_test(p, make, {"use": False}, [1, 2], "speed", higher=False, device="cpu",
                 rule=BetterThanBaseline(margin=-1.0, min_calls=1))
    assert r2.candidate.calls == [0, 0] and r2.admitted is False


@pytest.mark.slow
def test_learned_skill_checkpoint_in_fresh_process(tmp_path):
    script = ROOT / "tests" / "scripts" / "learned_checkpoint.py"
    run_python([script, "save", tmp_path], tmp_path)
    out = json.loads(run_python([script, "restore", tmp_path], tmp_path).strip().splitlines()[-1])
    assert out == {"bitwise": True, "restored_kind": "learned", "loaded_kinds": ["learned", "preset"], "registered": ["learned", "preset"]}
