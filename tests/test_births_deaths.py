"""Births and deaths in Cognition (kills with answers in flight, respawn with a fresh mind, Lifecycle births with
libraries, deaths in the energy kernel) and recordings with skills, objects and regions added during the run."""
import json
import zipfile

import numpy as np
import pytest
import warp as wp

from murmind import AgentSpec, Recorder, Skill, World, WorldConfig, skillkit
from murmind.agents import EventKind
from murmind.cognition import Cognition, CognitionConfig
from murmind.comm import ChannelConfig, LocalChannel, _Mail
from murmind.inference import Gateway, MockBackend, ModelController, ServerModel, default_prompt
from murmind.records import DecisionLog
from murmind.recording import Recording
from murmind.skillkit import Param, SkillContext

DEV = "cpu"


def answer(prompt: str) -> str:
    return json.dumps({"skill_calls": [{"skill": "flock", "args": {}}],
                       "messages": [{"to": None, "text": "hi"}], "memory_update": {"seen": 1}})


class Spy(ModelController):
    """A model controller that remembers every wake: (agent, time, event kind, event info, observation)."""

    def __init__(self, gw, world):
        super().__init__(gw, lambda i, e, o: default_prompt(i, e, o, "sys"), max_tokens=32)
        self.world, self.calls = world, []

    def on_event(self, a, ev, obs):
        self.calls.append((a, self.world.time, ev.kind, dict(ev.info), obs))
        return super().on_event(a, ev, obs)


def make(log_path, n=60, seed=0, latency=None):
    rng = np.random.default_rng(seed)
    w = World(WorldConfig(half_size=12.0, seed=seed, device=DEV),
              AgentSpec(pos=rng.uniform(-4, 4, (n, 2)), radius=0.15, k_nearest=7, sense_radius=3.0))
    w.set_skill(slice(None), Skill.FLOCK, skillkit.get("flock").row())
    gw = Gateway(MockBackend(answer, ServerModel(replicas=1, **(latency or {}))), time_scale=1.0)
    ctrl = Spy(gw, w)
    ch = LocalChannel(n, ChannelConfig(range=3.0, delay=0.1), seed=seed)
    log = DecisionLog(str(log_path))
    cog = Cognition(w, [(np.arange(n), ctrl)], CognitionConfig(heartbeat=1.0, cooldown=0.2, neighbor_change=1),
                    gateway=gw, channel=ch, log=log, max_speed=0.6, skill_defaults={"flock": skillkit.get("flock").row()})
    return w, cog, ctrl, ch, log


def test_kill_with_answers_in_flight(tmp_path):
    w, cog, ctrl, ch, log = make(tmp_path / "log.jsonl", latency={"decode_step_s": 0.3})
    w.step(int(12 * w.cfg.physics_hz))  # first answers in, the next ones in flight
    dead = set(np.arange(0, 60, 3).tolist())
    in_flight = sorted(dead & set(cog.pending))
    assert in_flight, "the test needs answers in flight at the kill"
    t_kill = w.time
    w.kill(sorted(dead))
    w.step(int(8 * w.cfg.physics_hz))
    assert not [(a, t) for a, t, *_ in ctrl.calls if a in dead and t > t_kill], "dead agents woken"
    assert not (dead & set(cog.pending))
    assert cog.stats.get("dead_dropped", 0) == len(in_flight)
    assert not [m for m in ch.in_transit if m.sender in dead]
    log.close()
    rows = [json.loads(x) for x in open(tmp_path / "log.jsonl")]
    assert not [r for r in rows if r.get("agent") in dead and r.get("type") is None and r["t"] > t_kill]
    died = [r for r in rows if r.get("type") == "outcome" and r["status"] == "died"]
    assert died and all(r["agent"] in dead for r in died)
    assert [a for a, t, *_ in ctrl.calls if t > t_kill + 1], "living agents keep deciding"


def test_respawn_gets_a_fresh_mind(tmp_path):
    w, cog, ctrl, ch, log = make(tmp_path / "log1.jsonl", seed=1)
    w.step(int(3 * w.cfg.physics_hz))
    a = 5
    cog.memory[a]["secret"] = 42
    cog.plans[a] = [("x", {})]
    cog.errors[a] = "old error"
    ch.inbox[a].append(_Mail(1, "old", 0.0, 0.0, a))
    cog.hb[a] = 99.0
    w.kill([a])
    w.step(int(0.5 * w.cfg.physics_hz))
    n_before = len(ctrl.calls)
    w.spawn([a], np.array([[1.0, 1.0]]), Skill.FLOCK, skillkit.get("flock").row())
    assert cog.memory[a] == {} and a not in cog.plans and a not in cog.errors and ch.inbox[a] == [] and cog.hb[a] == 1.0
    assert cog.ev_kind[a] == EventKind.START and cog.ev_info[a] == {"reason": "born"}
    w.step(int(0.5 * w.cfg.physics_hz))
    first = [c for c in ctrl.calls[n_before:] if c[0] == a][0]
    assert first[2] == EventKind.START and first[3].get("reason") == "born"
    assert first[4].memory == {} and first[4].inbox == []
    # kill and spawn of the same slot between two checks, with an answer in flight
    w2, cog2, *_ = make(tmp_path / "log2.jsonl", seed=2, latency={"decode_step_s": 0.3})
    w2.step(int(3 * w2.cfg.physics_hz))
    b = next(iter(cog2.pending))
    w2.kill([b])
    w2.spawn([b], np.array([[0.0, 0.0]]), Skill.FLOCK, skillkit.get("flock").row())
    assert b not in cog2.pending and cog2.stats["dead_dropped"] == 1


def test_lifecycle_births_woken_with_parent_library():
    from murmind.ecology import EcologyConfig, random_resources
    from murmind.environment import Environment
    from murmind.evolution import Lifecycle, forage_genome
    from murmind.skilllearn import SkillLibraries

    half, n0, nmax = 15.0, 40, 80
    rng = np.random.default_rng(0)
    w = World(WorldConfig(half_size=half, seed=0, device=DEV, ecology=EcologyConfig(initial_energy=3.9)),
              AgentSpec(pos=rng.uniform(-0.9 * half, 0.9 * half, (nmax, 2)), radius=0.15, k_nearest=7, sense_radius=3.0),
              Environment(resources=random_resources(half, 3000.0, 4.0, None, 0.5, 4.0, seed=0)))
    rows = np.zeros((nmax, 8), np.float32)
    rows[:] = forage_genome().random(nmax, rng)
    w.assign_skills(np.full(nmax, int(Skill.FORAGE)), rows)
    w.kill(np.arange(n0, nmax))
    skillkit.preset("t_slow_forage", "forage", {}, description="test preset")
    libs = SkillLibraries(nmax, ["forage", "stop"], operators=[], seed=0)
    for k in range(0, n0, 2):
        libs.add(k, "t_slow_forage")
    for k in range(n0, nmax):  # previous occupants of the free slots: their own library and mind
        libs.libs[k] = ["stop_old_should_vanish"]
    life = Lifecycle(w, forage_genome(0.0), reproduce_at=4.0, seed=0)
    libs.attach(life, vary=False)

    def forage_answer(prompt):
        return json.dumps({"skill_calls": [{"skill": "forage", "args": {}}], "memory_update": {"x": 1}})

    gw = Gateway(MockBackend(forage_answer, ServerModel(replicas=4)), time_scale=1.0)
    ctrl = Spy(gw, w)
    cog = Cognition(w, [(np.arange(nmax), ctrl)], CognitionConfig(heartbeat=2.0), gateway=gw, offer=libs.offer)
    for k in range(n0, nmax):
        cog.memory[k] = {"old": "occupant"}
    births = []
    life.on_birth.append(lambda c, p: births.extend(zip(np.asarray(c).tolist(), np.asarray(p).tolist())))
    w.step(int(20 * w.cfg.physics_hz))
    assert births
    first = {}
    for a, t, kind, info, obs in ctrl.calls:
        if a >= n0 and a not in first:
            first[a] = (kind, info, obs)
    born = [c for c, _ in births]
    for c in born:
        kind, info, obs = first[c]
        assert kind == EventKind.START and info.get("reason") == "born"
        assert "old" not in obs.memory
        assert "stop_old_should_vanish" not in obs.skills
    par = dict(births)
    for c in born:
        if libs.libs[par[c]] == libs.libs[c]:
            assert first[c][2].skills == libs.offer(par[c])
    unborn = [k for k in range(n0, nmax) if k not in born]
    assert not [a for a, *_ in ctrl.calls if a in unborn], "never-born slots were woken"


def test_deaths_in_the_energy_kernel_stop_wakes():
    from murmind.ecology import EcologyConfig, uniform_resources
    from murmind.environment import Environment

    n, half = 40, 10.0
    rng = np.random.default_rng(3)
    w = World(WorldConfig(half_size=half, seed=3, device=DEV, ecology=EcologyConfig(initial_energy=1.0, base_cost=0.5)),
              AgentSpec(pos=rng.uniform(-5, 5, (n, 2)), radius=0.15, k_nearest=7, sense_radius=3.0),
              Environment(resources=uniform_resources(half, 0.0)))
    e = w.energy.numpy()
    e[:] = np.linspace(0.3, 6.0, n)
    w.energy.assign(e)
    w.set_skill(slice(None), Skill.FLOCK, skillkit.get("flock").row())
    gw = Gateway(MockBackend(answer, ServerModel(replicas=1, decode_step_s=0.05)), time_scale=1.0)
    ctrl = Spy(gw, w)
    Cognition(w, [(np.arange(n), ctrl)], CognitionConfig(heartbeat=0.5, cooldown=0.2), gateway=gw,
              channel=LocalChannel(n, ChannelConfig(range=3.0, delay=0.1)), max_speed=0.6,
              skill_defaults={"flock": skillkit.get("flock").row()})
    death = np.full(n, np.inf)
    for _ in range(80):
        w.step(int(0.1 * w.cfg.physics_hz))
        al = w.alive.numpy()
        death[(al == 0) & np.isinf(death)] = w.time
    died = np.flatnonzero(np.isfinite(death))
    assert 0 < len(died) < n
    assert not [(a, t) for a, t, *_ in ctrl.calls if t > death[a] + 1e-9]


def t_wide(i: int, ctx: SkillContext, q: skillkit.Params):  # registered by the recording test
    return wp.vec3(0.0, 0.0, 0.0), skillkit.RUNNING


@pytest.fixture(scope="module")
def recording(tmp_path_factory):
    from murmind.regions import Region, Regions

    class MyRegions(Regions):
        pass

    out = tmp_path_factory.mktemp("rec")
    n = 50
    rng = np.random.default_rng(0)
    w = World(WorldConfig(half_size=10.0, seed=0, device=DEV),
              AgentSpec(pos=rng.uniform(-4, 4, (n, 2)), radius=0.15, k_nearest=7, sense_radius=3.0))
    w.set_skill(slice(None), Skill.FLOCK, skillkit.get("flock").row())
    w.use(MyRegions([Region("nest", (5.0, 5.0), 2.0, deliver="count")]))
    path = out / "rt.mrec"
    rec = Recorder(w, str(path), fps=10, chunk_frames=8, fields=("pos", "vel", "yaw", "skill", "status", "alive", "params"))
    w.step(int(1.0 * w.cfg.physics_hz))
    # a code skill registered during the run, with more than 8 parameters
    if "t_wide" not in skillkit.REGISTRY:
        skillkit.skill(name="t_wide", params={f"p{k}": Param(-10.0, 10.0, float(k)) for k in range(11)},
                       description="test skill with 11 parameters")(t_wide)
    late_id = skillkit.get("t_wide").id
    w.set_skill(np.arange(10), "t_wide", {f"p{k}": float(k) for k in range(11)})
    w.step(int(1.0 * w.cfg.physics_hz))
    w.add_objects(rng.uniform(-3, 3, (5, 2)))  # objects added after the recorder was created
    w.step(int(1.0 * w.cfg.physics_hz))
    w.add_objects(rng.uniform(-3, 3, (100, 2)))  # capacity grows
    w.kill(np.arange(40, 50))
    w.step(int(1.0 * w.cfg.physics_hz))
    rec.close()
    return path, late_id, n


def test_recording_round_trip(recording, tmp_path):
    path, late_id, n = recording
    r = Recording(str(path))
    assert r.skill_name(late_id) == "t_wide" and r.skills[int(Skill.FLOCK)] == "flock"
    assert str(late_id) not in r.meta["skills"]  # registered after the recording started
    assert {"alive", "params", "obj_pos", "region_count"} <= set(r.fields)
    assert r.regions and r.regions[0]["name"] == "nest"
    fr = r.frame(-1)
    assert fr["params"].shape == (n, 11)
    assert np.allclose(fr["params"][:10, 10], 10.0) and fr["skill"][0] == late_id
    assert fr["alive"][40:].sum() == 0 and fr["alive"][:40].all()
    assert r.n_objects >= 105 and fr["obj_alive"].sum() == 105
    f0 = r.frame(0)
    assert f0["obj_alive"].shape == (r.n_objects,) and f0["obj_alive"].sum() == 0 and f0["params"].shape == (n, 11)
    for c in range(len(r._chunks)):
        r.chunk(c)
    # an unfinished recording (no index.json) reads the same
    raw = tmp_path / "rt_unfinished.mrec"
    with zipfile.ZipFile(path) as zi, zipfile.ZipFile(raw, "w") as zo:
        for it in zi.infolist():
            if it.filename != "index.json":
                zo.writestr(it, zi.read(it.filename))
    u = Recording(str(raw))
    assert u.skill_name(late_id) == "t_wide" and u.n_frames == r.n_frames and u.frame(-1)["params"].shape == (n, 11)
    assert u.n_objects == r.n_objects and np.array_equal(u.frame(-1)["obj_pos"], fr["obj_pos"])


def test_recording_export_usd(recording, tmp_path):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom

    from murmind.export import to_usd

    path, _, _ = recording
    st = Usd.Stage.Open(str(to_usd(str(path), str(tmp_path / "rt.usda"))))
    inst = UsdGeom.PointInstancer(st.GetPrimAtPath("/World/Swarm"))
    assert list(inst.GetInvisibleIdsAttr().Get(st.GetEndTimeCode())) == list(range(40, 50))
    assert list(inst.GetInvisibleIdsAttr().Get(0)) == []
    assert st.GetPrimAtPath("/World/Regions/region_00").IsValid()


def test_recording_export_rerun(recording, tmp_path):
    pytest.importorskip("rerun")
    from murmind.export import to_rerun
    from murmind.viz.replay import replay

    path, _, _ = recording
    to_rerun(str(path), str(tmp_path / "rt.rrd"))
    replay(str(path), save=str(tmp_path / "rt2.rrd"), color="skill")
    assert (tmp_path / "rt.rrd").stat().st_size > 0 and (tmp_path / "rt2.rrd").stat().st_size > 0
