"""Genes in a running world: plain composites run in the interpreter exactly as in plans; until, unless, alternatives,
repeats, on_fail, timeouts, alleles, records and checkpoints."""
import json

import numpy as np
import pytest
import warp as wp

from murmind import AgentSpec, World, WorldConfig, checkpoint, genes, skillkit
from murmind.agents import Decision, EventKind, RuleController, SkillCall
from murmind.cognition import Cognition, CognitionConfig
from murmind.conditions import predicate
from murmind.records import DecisionLog
from murmind.skillkit import DONE, FAILED, Param, SkillContext, Step, skill

import test_composites as tc


@predicate(name="gr_right_of", params={"x": Param(-100.0, 100.0, 0.0)}, description="x above a value")
def gr_right_of(i: int, ctx: SkillContext, q: skillkit.Params):
    return ctx.pos[i][0] > q.x


@skill(name="gr_done", description="Done at once.")
def gr_done(i: int, ctx: SkillContext):
    return wp.vec3(0.0, 0.0, 0.0), DONE


@skill(name="gr_fail", description="Fails at once.")
def gr_fail(i: int, ctx: SkillContext):
    return wp.vec3(0.0, 0.0, 0.0), FAILED


def run(path, calls, seconds=20.0, alleles=None, decide_more=None):
    world = World(WorldConfig(half_size=12.0, seed=0, device="cpu"),
                  AgentSpec(pos=np.array([[-8.0, 0.0], [-8.0, -8.0]]), heading=np.array([[1.0, 0.0], [1.0, 0.0]])))
    world.set_skill(slice(None), skillkit.get("stop"), [])
    asked = []

    def decide(i, ev, obs):
        asked.append((round(obs.time, 2), ev.kind.name, dict(ev.info)))
        return Decision([SkillCall(*c) for c in calls]) if len(asked) == 1 else Decision()

    cog = Cognition(world, [(np.array([0]), RuleController(decide))], CognitionConfig(heartbeat=1000.0), max_speed=1.0,
                    log=DecisionLog(str(path)), alleles=alleles)
    track = []
    for _ in range(int(seconds * 10)):
        world.step(world.cfg.physics_hz // 10)
        track.append(world.pos.numpy()[0, :2].copy())
    cog.close()
    return np.array(track), asked, [json.loads(line) for line in open(path)], cog


@pytest.fixture
def nested():
    tc.register_leg_trip()
    tc.register_far()


@pytest.mark.parametrize("plan", [[("trip_b", {"gx": 3.0, "gy": 4.0, "hx": -2.0, "hy": 1.0})],
                                  [("far_b", {"hx": -1.0, "hy": -1.0})],
                                  [("navigate_to", {"x": 2.0, "y": 1.0}, 5.0), ("leg_a", {"x": 1.0})]])
def test_plain_composites_run_the_same_in_the_interpreter(nested, tmp_path, plan):
    a = run(tmp_path / "a.jsonl", plan, 30.0)
    genes.FORCE = True
    try:
        b = run(tmp_path / "b.jsonl", plan, 30.0)
    finally:
        genes.FORCE = False
    assert np.array_equal(a[0], b[0])
    assert [x[:2] for x in a[1]] == [x[:2] for x in b[1]]
    oa = [(r["args"], r["status"]) for r in a[2] if r.get("type") == "outcome"]
    ob = [(r["args"], r["status"]) for r in b[2] if r.get("type") == "outcome"]
    assert oa == ob


def test_until_ends_a_block_and_wakes_when_the_gene_ends(tmp_path):
    skillkit.composite("gr_cross", [Step("navigate_to", {"x": 8.0, "y": 0.0}, until=["gr_right_of(x=$line)"])],
                       {"line": (-10, 10, 0.0)}, "Go right until past a line.")
    try:
        track, asked, rows, cog = run(tmp_path / "u.jsonl", [("gr_cross", {})], 20.0)
        assert asked[1][1] == "SKILL_DONE"
        t_done = asked[1][0]
        x_at = track[int(round(t_done * 10)) - 1, 0]
        assert 0.0 < x_at < 1.0  # stopped being driven right after crossing x = 0
        out = [r for r in rows if r.get("type") == "outcome"]
        assert out[0]["composite"] == "gr_cross" and out[0]["block"] == 0
        # an allele moves the line
        track2, asked2, _, _ = run(tmp_path / "u2.jsonl", [("gr_cross", {})], 20.0,
                                   alleles=lambda a, g: {"line": -4.0} if g == "gr_cross" else None)
        assert asked2[1][0] < t_done
        assert -4.0 < track2[int(round(asked2[1][0] * 10)) - 1, 0] < -3.0
    finally:
        skillkit.unregister("gr_cross")


def test_unless_alternatives_repeat_and_failure(tmp_path):
    skillkit.composite("gr_mix", [
        Step("navigate_to", {"x": 5.0, "y": 0.0}, unless=["gr_right_of(x=-20)"]),  # always held back: skipped
        Step("gr_fail", alts=[{"skill": "gr_done"}], repeat=3),  # fails, the alternative is done, three times
        Step("gr_fail", on_fail="next"),
        Step("gr_fail")])
    try:
        _, asked, rows, cog = run(tmp_path / "m.jsonl", [("gr_mix", {})], 5.0)
        assert asked[1][1] == "SKILL_FAILED"
        assert cog.genes.stats["skipped"] == 1
        ran = [r["skill"] for r in rows if r.get("type") == "outcome"]
        assert ran == ["gr_fail", "gr_done"] * 3 + ["gr_fail", "gr_fail"]
    finally:
        skillkit.unregister("gr_mix")
    skillkit.composite("gr_abort", [Step("gr_done", until=["gr_right_of(x=-20) -> wake"]), Step("gr_done")])
    try:
        _, asked, _, _ = run(tmp_path / "w.jsonl", [("gr_abort", {})], 3.0)
        assert asked[1][1] == "SKILL_ABORTED" and asked[1][2]["reason"] == "until"
    finally:
        skillkit.unregister("gr_abort")


def test_sub_gene_failure_falls_back_and_timeout_moves_on(tmp_path):
    skillkit.composite("gr_inner", [Step("gr_done"), Step("gr_fail")])
    skillkit.composite("gr_outer", [Step("gr_inner", alts=[{"skill": "gr_done"}], until=["gr_right_of(x=50)"]),
                                    Step("navigate_to", {"x": 8.0, "y": 0.0}, timeout=3.0, on_timeout="next",
                                         until=["gr_right_of(x=50)"]),
                                    Step("stop", timeout=1.0, on_timeout="wake", repeat=2)])
    try:
        track, asked, rows, _ = run(tmp_path / "s.jsonl", [("gr_outer", {})], 10.0)
        ran = [(r["skill"], r["status"]) for r in rows if r.get("type") == "outcome"]
        assert ran[:4] == [("gr_done", "done"), ("gr_fail", "failed"), ("gr_done", "done"), ("navigate_to", "timeout")]
        assert asked[1][1] == "TIMEOUT" and 3.9 < asked[1][0] < 4.7
    finally:
        skillkit.unregister("gr_outer")
        skillkit.unregister("gr_inner")


def test_checkpoint_mid_gene(tmp_path):
    skillkit.composite("gr_ck", [Step("navigate_to", {"x": 8.0, "y": 0.0}, until=["gr_right_of(x=$line)"]),
                                 Step("navigate_to", {"x": 0.0, "y": 6.0}, repeat=2)], {"line": (-10, 10, 2.0)}, "ck")

    def build(path):
        world = World(WorldConfig(half_size=12.0, seed=0, device="cpu"),
                      AgentSpec(pos=np.array([[-8.0, 0.0], [-8.0, -8.0]]), heading=np.array([[1.0, 0.0], [1.0, 0.0]])))
        world.set_skill(slice(None), skillkit.get("stop"), [])

        def decide(i, ev, obs):
            return Decision([SkillCall("gr_ck", {})]) if ev.kind.name == "START" else Decision()

        cog = Cognition(world, [(np.array([0]), RuleController(decide))], CognitionConfig(heartbeat=1000.0), max_speed=1.0,
                        log=DecisionLog(str(path)))
        return world, cog

    try:
        w1, c1 = build(tmp_path / "c1.jsonl")
        w1.step(int(3.0 * w1.cfg.physics_hz))
        assert c1.genes.stack
        blob = checkpoint.snapshot(w1)
        w1.step(int(15.0 * w1.cfg.physics_hz))
        w2, c2 = build(tmp_path / "c2.jsonl")
        checkpoint.restore(w2, blob)
        w2.step(int(15.0 * w2.cfg.physics_hz))
        assert np.array_equal(w1.pos.numpy(), w2.pos.numpy())
        c1.close()
        c2.close()
        rows = [[(r["step"], r["status"], r.get("block")) for r in map(json.loads, open(tmp_path / p)) if r.get("type") == "outcome"]
                for p in ("c1.jsonl", "c2.jsonl")]
        assert rows[0] == rows[1] and [b for _, _, b in rows[0]][:2] == [0, 1]
    finally:
        skillkit.unregister("gr_ck")
