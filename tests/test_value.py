"""Skill value: tallies per origin shared by inherited and transferred copies (or copied), pending outcomes, decay,
forgetting below the first primitive or a fixed rate, the ValueForget operator, transfer by value (Periodic pick and
ValueAtLeast), checkpoints."""
import json

import numpy as np

from murmind import AgentSpec, World, WorldConfig, dataset, foraging, skillkit  # noqa: F401  (foraging registers its skills)
from murmind.agents import Decision, RuleController, SkillCall
from murmind.cognition import Cognition, CognitionConfig
from murmind.comm import ChannelConfig, LocalChannel
from murmind.skilllearn import (Periodic, SkillLibraries, SkillProposal, SkillTransfer, SkillValue, ValueAtLeast,
                                ValueForget, first_skill)

BASE = ["explore", "search", "pick_up", "bring_home", "go_to_site"]


def comp(name, steps):
    return SkillProposal("composite", name, "test", {"steps": steps, "params": {}})


def decisions(agent, skill, times):
    return [{"t": float(t), "agent": agent, "id": 1000 * agent + k, "event": {}, "error": None,
             "decision": {"skill_calls": [{"skill": skill, "args": {}}]}} for k, t in enumerate(times)]


def setup(n=4, **kw):
    libs = SkillLibraries(n, BASE, operators=[], max_skills=3, seed=0)
    sp = libs.adopt(comp("search_pick", [{"skill": "search", "timeout": 5, "on_timeout": "next"}, {"skill": "pick_up"}]),
                    0, "test")
    libs.add(0, sp)
    return libs, sp, SkillValue(libs, **kw)


def test_first_skill():
    libs, sp, _ = setup()
    assert first_skill(sp) == "search"
    pre = libs.adopt(SkillProposal("preset", "search_far", "t", {"base": "search", "values": {"mu": 3.0}}), 0, "test")
    assert first_skill(pre) == "search" and first_skill("explore") == "explore"


def test_shared_tally_forget_and_operator():
    libs, sp, value = setup(min_calls=4)
    libs.inherit([1, 2], [0, 0])  # copies share the origin of agent 0's copy
    o = value.origin[0][sp]
    assert value.origin[1][sp] == o == value.origin[2][sp]
    hits = {(0, 1.0), (1, 2.0), (2, 3.0)}  # (agent, decision time) followed by a hit
    out = lambda r: (r["agent"], r["t"]) in hits  # noqa: E731
    rows = decisions(0, sp, [1, 2]) + decisions(1, sp, [5, 6]) + decisions(2, "search", [3, 4, 7, 8])
    assert value.update(rows, out) == 8
    v = value.of(1, sp)
    assert v["calls"] == 4 and v["hits"] == 1 and v["rate"] == 0.25 and v["reference"] == 0.25
    assert not value.worse(1, sp)
    value.update(decisions(2, sp, [9]), out)  # 1 of 5 now; the reference stays 1 of 4
    assert value.worse(0, sp) and value.of(3, sp) is None
    ev = ValueForget()(libs, 1, np.random.default_rng(0))
    assert ev == [{"op": "value_forget", "agent": 1, "removed": sp, "rate": 0.2, "reference": 0.25}]
    assert libs.libs[1] == [] and libs.libs[0] == [sp] and not libs.events
    gone = value.forget()
    assert [e["agent"] for e in gone] == [0, 2] and libs.libs[0] == libs.libs[2] == []
    assert libs.record()["operators"]["value_forget"] == {"removed": 2}
    assert value.tally == {}  # no holder left: the tally goes


def test_pending_decay_fixed_rate_copies():
    libs, sp, value = setup(min_calls=2, decay=0.5, reference=0.6, shared=False)
    libs.inherit([1], [0])
    assert value.origin[1][sp] != value.origin[0][sp]  # a copy of the tally
    later = dataset.Later([{"agent": 0, "t": 1.5}], window=1.0, horizon=2.5)
    rows = decisions(0, sp, [1.0, 2.0, 3.0])
    assert value.update(rows, later) == 1 and len(value.pending) == 2  # 2.0 and 3.0 wait for their window
    later.add([], horizon=10.0)
    value.update([], later)
    v = value.of(0, sp)
    assert v["calls"] == 0.5 + 2 and v["hits"] == 0.5 and v["reference"] == 0.6 and value.worse(0, sp)
    assert value.of(1, sp)["calls"] == 0  # its own count
    libs.inherit([2], [0])
    assert value.of(2, sp)["calls"] == 2.5  # a newborn copy starts with a copy of the parent's tally


def test_checkpoint_round_trip():
    libs, sp, value = setup(min_calls=1)
    value.update(decisions(0, sp, [1.0]) + decisions(0, sp, [2.0]), lambda r: None if r["t"] > 1.5 else True)
    d = json.loads(json.dumps(libs.state_dict()))
    libs2 = SkillLibraries(4, BASE, operators=[], max_skills=3)
    v2 = SkillValue(libs2, min_calls=1)
    libs2.load_state_dict(d)
    assert v2.state_dict() == value.state_dict() and v2.of(0, sp) == value.of(0, sp) and len(v2.pending) == 1


def test_default_libraries_state_unchanged():
    libs = SkillLibraries(2, BASE, operators=[])
    assert libs.value is None and "value" not in libs.state_dict()


# ---- transfer by value ----------------------------------------------------------------------------------------------
def world(n=6):
    xs = np.arange(n) - (n - 1) / 2
    return World(WorldConfig(half_size=20, seed=0, device="cpu", cuda_graph=False),
                 AgentSpec(pos=np.stack([xs, np.zeros(n)], 1), k_nearest=4, sense_radius=2.5))


def preset(name, align):
    return SkillProposal("preset", name, f"flock, align {align}", {"base": "flock", "values": {"align": align * 5}})


def test_transfer_by_value():
    w = world()
    libs = SkillLibraries(w.n, ["stop", "flock"], operators=[], max_skills=3, seed=0)
    good, bad = libs.adopt(preset("flock_good", 0.9), 0, "test"), libs.adopt(preset("flock_bad", 0.3), 0, "test")
    libs.add(0, bad), libs.add(0, good)
    value = SkillValue(libs, min_calls=2)
    value.update(decisions(0, good, [1, 2]) + decisions(0, bad, [3, 4]) + decisions(0, "flock", [5, 6]),
                 lambda r: r["decision"]["skill_calls"][0]["skill"] != bad and r["t"] != 6)
    assert value.of(0, good)["rate"] == 1.0 and value.worse(0, bad)
    tr = SkillTransfer(libs, triggers=[Periodic(every=1.0, pick="value")], accept=ValueAtLeast())
    stop = RuleController(lambda a, ev, obs: Decision([SkillCall("stop")]))
    cog = Cognition(w, [(np.arange(w.n), stop)], CognitionConfig(heartbeat=50.0),
                    channel=LocalChannel(w.n, ChannelConfig(range=1.5, delay=0.1), seed=0), offer=libs.offer, transfer=tr)
    w.step(int(round(1.3 * w.cfg.physics_hz)))
    assert libs.libs[1] == [good], libs.libs[1]  # the better one went, with its origin
    assert value.origin[1][good] == value.origin[0][good]
    sent = [e for e in libs.transfers if e["event"] == "sent"]
    assert {e["skill"] for e in sent} == {good}
    m = tr.message(0, bad)
    assert m["value"]["rate"] == 0.0 and m["value"]["reference"] == 0.5
    assert not ValueAtLeast()(tr, 2, m, tr.rng) and ValueAtLeast(min_rate=0.0)(tr, 2, m, tr.rng)
    assert not ValueAtLeast()(tr, 2, {"skill": "x"}, tr.rng) and ValueAtLeast(unproven=True)(tr, 2, {"skill": "x"}, tr.rng)
    cog.close()


def test_earlier_occupant_not_counted():
    libs, sp, value = setup(min_calls=1)
    libs.inherit([1], [0])
    old = decisions(1, sp, [1.0, 2.0])  # the slot's first occupant
    new = [{**r, "born": 2.5, "t": r["t"] + 2.0, "id": r["id"] + 50} for r in old]  # a newborn in slot 1 from 2.5 s
    value.update(new + old, lambda r: True)
    assert value.of(1, sp)["calls"] == 2 and value.born == {1: 2.5}
    clocked = SkillValue(SkillLibraries(2, BASE, operators=[]), clock=lambda: 7.0)
    clocked.inherit([1], [0])
    assert clocked.born == {1: 7.0}


def test_reference_against_others_and_all():
    """against="others": the reference counts the first primitive's calls of agents that do not hold the skill;
    "all": every agent's; "holders" (default) only the holders'."""
    hits = {(0, 1.0), (3, 2.0), (3, 3.0), (3, 4.0)}
    out = lambda r: (r["agent"], r["t"]) in hits  # noqa: E731
    rows = decisions(0, "search", [1, 5]) + decisions(3, "search", [2, 3, 4, 6])
    got = {}
    for against in ("holders", "others", "all"):
        libs, sp, value = setup(min_calls=2, against=against)
        value.update(rows + decisions(0, sp, [7, 8]), out)
        got[against] = value.of(0, sp)["reference"]
    assert got == {"holders": 0.5, "others": 0.75, "all": 4 / 6}
    try:
        SkillValue(setup()[0], against="nobody")
    except ValueError:
        pass
    else:
        raise AssertionError("against must be checked")
