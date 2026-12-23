"""SkillTransfer: skills sent between neighbors over the local channel. Channel (send_skill, loss, separate inbox,
state), model shares (share_skill, invalid shares, observation fields), periodic rule spreading over several hops,
acceptance rules (lru eviction by last use, evict=False, higher_score, probability), already held, rebuild from the
definition after the pool lost the skill, dead receivers, newborns, records, cooldown and size limits, parsers."""
import json

import numpy as np
import pytest

from _util import EXAMPLES

from murmind import AgentSpec, World, WorldConfig, skillkit
from murmind.agents import Decision, OutgoingSkill, RuleController, SkillCall
from murmind.cognition import Cognition, CognitionConfig
from murmind.comm import ChannelConfig, LocalChannel
from murmind.models import JsonParser, ToolCallParser
from murmind.skilllearn import (HigherScore, LeastRecentlyUsed, ModelShares, Periodic, Probability, SkillLibraries,
                                SkillProposal, SkillTransfer)

BASE = ["stop", "flock"]


def preset(name, align):
    return SkillProposal("preset", name, f"flock, align {align}", {"base": "flock", "values": {"align": align * 5}})


# ---- channel ---------------------------------------------------------------------------------------------------
def test_channel_carries_skills():
    ch = LocalChannel(4, ChannelConfig(range=3.0, delay=0.5, drop=0.0), seed=0)
    tok = ch.send_skill(0.0, 1, {"skill": "x", "kind": "preset", "definition": {"base": "flock"}}, np.array([0, 2]))
    ch.send(0.0, 1, "hello", np.array([0]))
    assert tok > 0 and ch.stats["skill_messages"] == 1 and ch.stats["messages"] == 1
    assert len(ch.deliver(0.4)) == 0 and not ch.skill_inbox
    got = ch.deliver(0.5)
    assert got.tolist() == [0], got  # only text wakes
    assert sorted(ch.skill_inbox) == [0, 2] and ch.stats["skill_deliveries"] == 2 and ch.stats["deliveries"] == 1
    st = json.loads(json.dumps(ch.state_dict()))
    ch2 = LocalChannel(4, ch.cfg, seed=9)
    ch2.load_state_dict(st)
    assert [m.skill for m in ch2.take_skills()] == [m.skill for m in ch.take_skills()] and not ch2.skill_inbox
    lossy = LocalChannel(4, ChannelConfig(drop=1.0), seed=0)
    lossy.send_skill(0.0, 0, {"skill": "x"}, np.array([1, 2, 3]))
    assert lossy.stats["skill_dropped"] == 3 and not lossy.in_transit


# ---- a small world -----------------------------------------------------------------------------------------------
def world(n=12, spacing=1.0, seed=0):
    xs = (np.arange(n) * spacing - (n - 1) * spacing / 2)
    pos = np.stack([xs, np.zeros(n)], 1)
    return World(WorldConfig(half_size=20, seed=seed, device="cpu", cuda_graph=False),
                 AgentSpec(pos=pos, k_nearest=4, sense_radius=2.5))


def run(w, seconds):
    w.step(int(round(seconds * w.cfg.physics_hz)))


SEEN = {}


def ctrl_fn(share_from=(0,), bad=False):
    def fn(a, ev, obs):
        SEEN.setdefault(a, []).append({"shareable": obs.shareable, "received": obs.skills_received, "skills": obs.skills})
        d = Decision([SkillCall("stop")])
        if a in share_from and obs.shareable:
            d.share = [OutgoingSkill(obs.shareable[0])]
        if bad and a == 1:
            d.share = [OutgoingSkill("not_mine")]
        return d
    return fn


def test_model_shares(tmp_path):
    # model shares: agent 0 sends its skill to its neighbors in range (1 m apart, range 1.5: agents 1 only, 0 is at an end)
    w = world()
    libs = SkillLibraries(w.n, BASE, operators=[], max_skills=2, seed=0, tree_path=str(tmp_path / "tree.jsonl"),
                          log_path=str(tmp_path / "g.jsonl"))
    name = libs.adopt(preset("flock_a", 0.9), 0, "test")
    libs.add(0, name)
    tr = SkillTransfer(libs, triggers=[ModelShares()])
    ch = LocalChannel(w.n, ChannelConfig(range=1.5, delay=0.2), seed=0)
    cog = Cognition(w, [(np.arange(w.n), RuleController(ctrl_fn(bad=True)))], CognitionConfig(heartbeat=1.0, cooldown=0.5),
                    channel=ch, offer=libs.offer, transfer=tr)
    SEEN.clear()
    run(w, 3.0)
    assert SEEN[0][0]["shareable"] == ["flock_a"], SEEN[0][0]
    assert SEEN[3][0]["shareable"] is None  # nothing of its own to share
    assert libs.libs[1] == ["flock_a"] and libs.libs[2] == [], libs.libs[:3]  # only the neighbor in range
    assert any(r["received"] == [{"skill": "flock_a", "from": "neighbor:0"}] or
               (r["received"] and r["received"][0]["skill"] == "flock_a") for r in SEEN[1]), SEEN[1]
    assert any(s["skills"] and "flock_a" in s["skills"] for s in SEEN[1])  # offered at its next wake
    assert cog.stats["invalid"] >= 1  # agent 1 shares a skill it does not have
    ev = [e for e in libs.transfers if e["event"] == "accepted"]
    assert ev and ev[0]["sender"] == 0 and ev[0]["receiver"] == 1 and ev[0]["skill"] == "flock_a"
    row = libs.record()
    t = row["transfers"]
    assert t["accepted"] >= 1 and t["by"].get("model", 0) >= 1 and t["had"] >= 1, t
    assert row["operators"]["transfer"]["added"] >= 1
    tree = [json.loads(x) for x in open(tmp_path / "tree.jsonl")]
    assert [t["name"] for t in tree if t.get("event") == "transfer"][:1] == ["flock_a"]
    assert libs.record()["transfers"]["accepted"] == 0  # counted once
    cog.close()


def test_periodic_newest_hops():
    # periodic rule: the newest skill hops along the line, one neighbor per period
    w = world()
    libs = SkillLibraries(w.n, BASE, operators=[], max_skills=2, seed=0)
    libs.add(0, libs.adopt(preset("flock_a", 0.9), 0, "test"))
    tr = SkillTransfer(libs, triggers=[Periodic(every=1.0, pick="newest")])
    cog = Cognition(w, [(np.arange(w.n), RuleController(ctrl_fn(share_from=())))], CognitionConfig(heartbeat=5.0),
                    channel=LocalChannel(w.n, ChannelConfig(range=1.5, delay=0.1), seed=0), offer=libs.offer, transfer=tr)
    run(w, 4.5)
    held = [a for a in range(w.n) if "flock_a" in libs.libs[a]]
    assert held == [0, 1, 2, 3, 4], held  # 4 hops in 4.5 s
    assert all(e.get("via") == "periodic" for e in libs.transfers if e["event"] == "sent")
    cog.close()


def test_periodic_most_used():
    # most_used: only skills the agent called
    w = world()
    libs = SkillLibraries(w.n, BASE, operators=[], max_skills=2, seed=0)
    libs.add(0, libs.adopt(preset("flock_a", 0.9), 0, "test"))
    tr = SkillTransfer(libs, triggers=[Periodic(every=1.0)])
    cog = Cognition(w, [(np.arange(w.n), RuleController(ctrl_fn(share_from=())))], CognitionConfig(heartbeat=5.0),
                    channel=LocalChannel(w.n, ChannelConfig(range=1.5), seed=0), offer=libs.offer, transfer=tr)
    run(w, 2.5)
    assert not any(e["event"] == "sent" for e in libs.transfers)  # never called
    tr.used(0, ["flock_a"], w.time)
    run(w, 1.0)
    assert "flock_a" in libs.libs[1]
    cog.close()


# ---- acceptance rules, held, rebuild, dead, newborn (driven through the channel by hand) ------------------------------
def make(accept, score=None, n=12):
    w = world(n)
    libs = SkillLibraries(w.n, BASE, operators=[], max_skills=2, seed=0)
    tr = SkillTransfer(libs, triggers=[], accept=accept, score=score)
    cog = Cognition(w, [(np.arange(w.n), RuleController(ctrl_fn(share_from=())))], CognitionConfig(heartbeat=50.0),
                    channel=LocalChannel(w.n, ChannelConfig(range=1.5, delay=0.1), seed=0), offer=libs.offer, transfer=tr)
    run(w, 0.5)
    return w, libs, tr, cog


def last(libs, k=1):
    return [e["event"] for e in libs.transfers if e["event"] not in ("sent", "not_sent")][-k:]


def test_lru_evicts_least_recently_used():
    w, libs, tr, cog = make(LeastRecentlyUsed())
    a, b, c = (libs.adopt(preset(f"flock_{x}", v), 0, "test") for x, v in (("a", 0.9), ("b", 0.6), ("c", 0.3)))
    libs.add(0, c)
    libs.add(1, a), libs.add(1, b)
    tr.used(1, [a], 1.0), tr.used(1, [b], 2.0), tr.used(1, [a], 3.0)  # b is the least recently used
    assert tr.send(w.time, 0, c, np.array([1]), "test") == "sent"
    run(w, 0.3)
    assert libs.libs[1] == [a, c], libs.libs[1]
    assert {"op": "transfer", "agent": 1, "removed": b} in libs.events
    assert tr.send(w.time, 0, c, np.array([1]), "test") == "sent"  # already held
    run(w, 0.3)
    assert last(libs) == ["had"]
    assert tr.send(w.time, 0, "flock", np.array([1]), "test") == "not_own"
    cog.close()


def test_lru_without_eviction_refuses():
    w, libs, tr, cog = make(LeastRecentlyUsed(evict=False))
    a, b, c = (libs.adopt(preset(f"flock_{x}", v), 0, "test") for x, v in (("a", 0.9), ("b", 0.6), ("c", 0.3)))
    libs.add(0, c), libs.add(1, a), libs.add(1, b)
    tr.send(w.time, 0, c, np.array([1]), "test")
    run(w, 0.3)
    assert libs.libs[1] == [a, b] and last(libs) == ["refused"]
    cog.close()


def test_higher_score():
    scores = np.zeros(12)
    w, libs, tr, cog = make(HigherScore(margin=0.5), score=lambda i: scores[i])
    a = libs.adopt(preset("flock_a", 0.9), 0, "test")
    libs.add(0, a)
    scores[0], scores[1], scores[2] = 1.0, 0.8, 0.0  # 1: not better by the margin; 2: better
    tr.send(w.time, 0, a, np.array([1, 2]), "test")
    run(w, 0.3)
    assert libs.libs[1] == [] and libs.libs[2] == [a] and sorted(last(libs, 2)) == ["accepted", "refused"]
    cog.close()
    with pytest.raises(ValueError):
        SkillTransfer(SkillLibraries(2, BASE), accept=HigherScore())


def test_probability():
    w, libs, tr, cog = make(Probability(0.5))
    a = libs.adopt(preset("flock_a", 0.9), 0, "test")
    libs.add(5, a)
    tr.send(w.time, 5, a, np.array([4, 6]), "test")
    run(w, 0.3)
    outs = last(libs, 2)
    assert set(outs) <= {"accepted", "refused"} and len(outs) == 2
    cog.close()


def test_rebuild_invalid_dead_newborn():
    # rebuild: the pool lost the skill while it was in transit (no library holds it, pruned): the receiver registers it again
    w, libs, tr, cog = make(LeastRecentlyUsed())
    a = libs.adopt(preset("flock_r", 0.3), 0, "test")
    libs.add(0, a)
    tr.send(w.time, 0, a, np.array([1]), "test")
    libs.remove(0, a)
    assert libs.prune() == [a] and a not in skillkit.REGISTRY
    run(w, 0.3)
    assert last(libs) == ["accepted"] and libs.transfers[-1].get("rebuilt") and a in skillkit.REGISTRY, libs.transfers[-1]
    assert libs.libs[1] == [a] and libs.pool[a]["operator"] == "transfer"
    # an invalid definition is not taken
    cog.channel.send_skill(w.time, 2, {"skill": "junk", "kind": "preset", "definition": {"base": "no_such_skill"}}, np.array([3]))
    run(w, 0.3)
    assert last(libs) == ["invalid"] and libs.libs[3] == []
    # dead receiver: nothing joins; a newborn starts with empty transfer state
    libs.add(5, a)
    tr.used(4, [a], w.time)
    tr.received[4] = [[a, 5]]
    tr.send(w.time, 5, a, np.array([4]), "test")
    w.kill(np.array([4]))
    run(w, 0.3)
    assert last(libs) == ["dead"] and 4 not in tr.received and not tr.uses[4]
    w.spawn(np.array([4]), np.array([[w.pos.numpy()[4, 0], 0.0]]), skillkit.get("stop").id, np.zeros((1, 8), np.float32))
    run(w, 0.2)
    assert tr.start[4] > 0 and not tr.uses[4]
    cog.close()


def test_cooldown_and_size_limit():
    # cooldown and size limit
    w, libs, tr, cog = make(LeastRecentlyUsed())
    tr.cooldown, tr.max_tokens = 5.0, 10_000
    a = libs.adopt(preset("flock_a", 0.9), 0, "test")
    libs.add(0, a)
    assert tr.send(w.time, 0, a, np.array([1]), "test") == "sent"
    assert tr.send(w.time, 0, a, np.array([1]), "test") == "cooldown" and tr.shareable(0, w.time) == []
    tr.cooldown, tr.max_tokens = 0.0, 5
    assert tr.send(w.time, 0, a, np.array([1]), "test") == "too_large"
    cog.close()


# ---- parsers ---------------------------------------------------------------------------------------------------
def test_parsers_offer_share_skill():
    jp = JsonParser(schema=True).restrict(["stop", "flock"], shareable=["flock_a"])
    sch = jp.schema["properties"]["share_skill"]
    assert sch["items"]["properties"]["skill"]["enum"] == ["flock_a"]
    assert "share_skill" not in JsonParser(schema=True).restrict(["stop", "flock"]).schema["properties"]
    d = jp('{"skill_calls": [{"skill": "stop"}], "share_skill": [{"skill": "flock_a", "to": "neighbor:1"}]}')
    assert d.share == [OutgoingSkill("flock_a", "neighbor:1")]
    tp = ToolCallParser().restrict(["stop"], shareable=["flock_a"])
    assert any(t["function"]["name"] == "share_skill" for t in tp.tools)
    assert not any(t["function"]["name"] == "share_skill" for t in ToolCallParser().restrict(["stop"]).tools)
    d = tp('{"tool_calls": [{"name": "stop", "arguments": {}}, {"name": "share_skill", "arguments": {"skill": "flock_a"}}]}')
    assert d.share == [OutgoingSkill("flock_a", None)] and d.skill_calls[0].skill == "stop"
    assert Decision.from_dict({"skill_calls": []}).share == []


# ---- scenario files: libraries.transfer -------------------------------------------------------------------------
SE_YAML = EXAMPLES / "scenarios" / "skill_evolution.yaml"
SMALL = {"vars.n": 50, "vars.half": 12.0, "vars.seeds": 300, "duration": 60, "generations.count": 3, "world.device": "cpu"}


@pytest.mark.parametrize("over,needle", [
    ({"libraries.transfer": {"triggers": ["nope"]}}, "no transfer_trigger named 'nope'"),
    ({"libraries.transfer": {"accept": {"type": "probability", "q": 1}}}, "has no option 'q'"),
    ({"libraries.transfer": {}, "cognition.channel": None}, "set cognition.channel"),
    ({"libraries.transfer": {"per_decision": 0}}, "at least 1")])
def test_scenario_transfer_rejected(over, needle):
    from murmind import scenario

    with pytest.raises(scenario.ScenarioError) as e:
        scenario.load(SE_YAML, overrides={**SMALL, **over})
    assert needle in str(e.value)


@pytest.mark.slow
def test_scenario_generations_with_transfer(tmp_path):
    from murmind import scenario

    tr = {"triggers": ["model", {"type": "periodic", "every": 10.0}], "accept": {"type": "lru", "evict": True}, "cooldown": 2.0}
    sc = scenario.load(SE_YAML, overrides={**SMALL, "libraries.transfer": tr, "agents.0.controller.formatter.share": True})
    sc.run_generations(out=tmp_path / "on", device="cpu")
    t = [json.loads(x)["transfers"] for x in open(tmp_path / "on" / "generations.jsonl")]
    assert sum(x["sent"] for x in t) > 0 and sum(x["accepted"] for x in t) > 0
    assert any("model" in x["by"] for x in t) and any("periodic" in x["by"] for x in t)
    assert any(json.loads(x).get("event") == "transfer" for x in open(tmp_path / "on" / "skills.jsonl"))
    # a disabled transfer section is the same as none
    for name, over in (("none", {}), ("disabled", {"libraries.transfer": {**tr, "enabled": False}})):
        scenario.load(SE_YAML, overrides={**SMALL, **over}).run_generations(out=tmp_path / name, device="cpu")

    def lines(d):
        return [{k: v for k, v in json.loads(x).items() if k != "wall_s"} for x in open(tmp_path / d / "generations.jsonl")]

    assert lines("none") == lines("disabled") and "transfers" not in lines("none")[0]
    assert (tmp_path / "none" / "skills.jsonl").read_text() == (tmp_path / "disabled" / "skills.jsonl").read_text()
