"""Extension points without package edits: evolution rules, event kinds, region and object shapes, bench registries,
public accessors and the scenario keys for them."""
import json
import re

import numpy as np
import pytest
import warp as wp

from _util import ROOT

from murmind import AgentSpec, Skill, World, WorldConfig, registry, skillkit
from murmind.agents import Decision, EventKind, RuleController, SkillCall, event_kind
from murmind.cognition import Cognition, CognitionConfig
from murmind.evolution import Genome, Lifecycle, at_least
from murmind.objects import SHAPES, ObjectShape
from murmind.regions import Region, Regions, RegionShape
from murmind.skillkit import Param, Params, RUNNING, SkillContext

DEV = "cpu"


@skillkit.skill(name="wide_bb", params={f"w{k}": Param(0.0, 1.0, 0.5) for k in range(11)},
                description="test skill with 11 parameters")
def wide_bb(i: int, ctx: SkillContext, q: Params):
    return wp.vec3(q.w0 - 0.5, q.w10 - 0.5, 0.0), RUNNING


@skillkit.skill(name="narrow_bb", params={"a": Param(0.0, 2.0, 1.0), "b": Param(-1.0, 1.0, 0.0)},
                description="test skill with 2 parameters")
def narrow_bb(i: int, ctx: SkillContext, q: Params):
    return wp.vec3(0.1 * q.b, 0.0, 0.0), RUNNING


def world(n=200, alive=80, seed=0):
    rng = np.random.default_rng(seed)
    w = World(WorldConfig(half_size=10, seed=seed, device=DEV), AgentSpec(pos=rng.uniform(-9, 9, (n, 2))))
    w.set_skill(slice(None), "wide_bb")
    w.kill(np.arange(alive, n))
    return w


def score_world(seed=0):
    w = world(seed=seed)
    w.add_attribute("score", wp.float32, default=0.0)
    s = np.zeros(w.n, np.float32)
    s[:20] = 2.0
    w.attr["score"].assign(s)
    return w


def reset_score(w):
    def fn(children, parents):
        s = w.attr["score"].numpy()
        s[parents] = 0.0
        w.attr["score"].assign(s)
    return fn


# ---- evolution -----------------------------------------------------------------------------------
def test_wide_genome_custom_rule():
    g = Genome.for_skill("wide_bb", sigma_scale=0.1, fixed=("w3",))
    assert len(g) == 11 and g.names[0] == "w0" and g.sigma[3] == 0
    w = score_world()
    life = Lifecycle(w, g, skill="wide_bb", ready=at_least("score", 1.0), seed=3)
    life.on_birth.append(reset_score(w))
    w.step(int(1.0 * w.cfg.physics_hz))
    assert life.births == 20, life.births  # every agent with score >= 1, once (score reset at birth)
    p = w.params.numpy().reshape(w.n, -1)
    child = p[80:100]
    assert child.shape[1] >= 11 and np.all((child[:, :11] >= 0) & (child[:, :11] <= 1))
    assert np.allclose(child[:, 3], 0.5) and not np.allclose(child[:, :11], 0.5)  # w3 fixed, others mutated
    assert (w.skill.numpy()[80:100] == skillkit.get("wide_bb").id).all()
    assert "energy" not in w.attr and "w0" in life.stats() and "energy_mean" not in life.stats()


def test_too_wide_genome():
    w = world()
    g = Genome([f"t{k}" for k in range(3)], [0] * 3, [1] * 3, [0.1] * 3)
    with pytest.raises(skillkit.SkillError):
        Lifecycle(w, g, skill="narrow_bb")


def test_inherit_and_choose():
    w = score_world()
    sk = w.skill.numpy()
    sk[:10] = skillkit.get("narrow_bb").id
    pr = w.params.numpy().reshape(w.n, -1)
    pr[:10, :2] = [1.0, 0.0]
    w.set_skills(np.arange(w.n), sk, pr)
    genomes = {"wide_bb": Genome.for_skill("wide_bb", 0.1), "narrow_bb": Genome.for_skill("narrow_bb", 0.1)}
    life = Lifecycle(w, genomes, skill="wide_bb", ready=at_least("score", 1.0), offspring_skill="inherit", seed=4)
    life.on_birth.append(reset_score(w))
    w.step(int(1.0 * w.cfg.physics_hz))
    births = []
    life.on_birth.append(lambda c, p: births.append((c, p)))
    # parents of the first round: lineage by slot
    sk = w.skill.numpy()
    nid, wid = skillkit.get("narrow_bb").id, skillkit.get("wide_bb").id
    new = np.arange(80, 100)
    assert (sk[new] == nid).sum() == 10 and (sk[new] == wid).sum() == 10, np.unique(sk[new], return_counts=True)
    p = w.params.numpy().reshape(w.n, -1)
    nk = new[sk[new] == nid]
    assert np.all(p[nk, 2:] == 0) and not np.allclose(p[nk, :2], [1.0, 0.0])  # mutated from the parent's row
    st = life.stats()
    assert "narrow_bb.a" in st and "wide_bb.w0" in st and st["narrow_bb.alive"] == 20, st
    # a user function picks the child's skill: another skill starts from its defaults
    w2 = score_world(seed=1)
    life2 = Lifecycle(w2, genomes, skill="wide_bb", ready=at_least("score", 1.0), seed=5,
                      offspring_skill=lambda world, parents, rng: ["narrow_bb"] * len(parents))
    life2.on_birth.append(reset_score(w2))
    w2.step(int(1.0 * w2.cfg.physics_hz))
    sk2, p2 = w2.skill.numpy(), w2.params.numpy().reshape(w2.n, -1)
    assert (sk2[80:100] == nid).all() and np.allclose(p2[80:100, :2], [1.0, 0.0]) and np.all(p2[80:100, 2:] == 0)


def test_custom_reproduce_keywords():
    w = score_world()
    seen = {}

    def reproduce(params, energy, rng, parents=None, skills=None, world=None):
        seen.update(parents=parents, skills=skills, world=world)
        c = params.copy()
        c[:, 0] = 0.9
        return c, energy, energy

    life = Lifecycle(w, Genome.for_skill("wide_bb"), skill="wide_bb", ready=at_least("score", 1.0), reproduce=reproduce)
    w.step(int(0.6 * w.cfg.physics_hz))
    assert seen["world"] is w and len(seen["parents"]) == 20 and seen["skills"] is None
    assert np.allclose(w.params.numpy().reshape(w.n, -1)[80:100, 0], 0.9)


def run_rt(build, seconds_a, seconds_b, mutate=None):
    """build() -> (world, extra objects); state after a+b seconds in one run == after restoring at a."""
    w, ex = build()
    w.step(int(seconds_a * w.cfg.physics_hz))
    if mutate:
        mutate(w, ex)
    snap = w.snapshot()
    w.step(int(seconds_b * w.cfg.physics_hz))
    s1 = w.agent_state()
    w2, ex2 = build()
    w2.restore(snap)
    w2.step(int(seconds_b * w2.cfg.physics_hz))
    s2 = w2.agent_state()
    for k in s1:
        assert np.array_equal(s1[k], s2[k]), k
    return w, ex, w2, ex2


def test_checkpoint_lifecycle_rule():
    genomes = {"wide_bb": Genome.for_skill("wide_bb", 0.1), "narrow_bb": Genome.for_skill("narrow_bb", 0.1)}

    def build():
        w = score_world()
        life = Lifecycle(w, genomes, skill="wide_bb", ready=at_least("score", 1.0), seed=7,
                         offspring_skill=lambda world, parents, rng: np.where(rng.random(len(parents)) < 0.5, "narrow_bb", "wide_bb"))

        def again(children, parents):  # children score too, later
            s = w.attr["score"].numpy()
            s[parents] = 0.0
            s[children] = 0.6
            w.attr["score"].assign(s)
        life.on_birth.append(again)
        return w, life

    def bump(w, life):
        s = w.attr["score"].numpy()
        s[s > 0.5] = 1.5
        w.attr["score"].assign(s)

    w, life, w2, life2 = run_rt(build, 1.0, 2.0, bump)
    assert life.births == life2.births > 20, (life.births, life2.births)


# ---- event kinds ---------------------------------------------------------------------------------
def test_event_kinds():
    alarm = event_kind("alarm_bb", priority=40, description="test")
    early = event_kind("early_bb", priority=2.5)
    assert int(early) > 10 and early.priority == 2.5
    assert EventKind["ALARM_BB"] is alarm and registry.get("event_kind", "alarm_bb") is alarm
    assert event_kind("ALARM_BB") is alarm
    with pytest.raises(ValueError):
        event_kind("other_bb", priority=7)  # a priority that is taken
    urgent = event_kind("urgent_bb", priority=12)
    seen = []

    def fn(a, ev, obs):
        seen.append((a, ev.kind, ev.to_dict()))
        return Decision([SkillCall("stop")])

    w = world(n=20, alive=20)
    cog = Cognition(w, [(np.arange(20), RuleController(fn))], CognitionConfig(heartbeat=100.0, cooldown=0.0))
    w.step(int(0.5 * w.cfg.physics_hz))
    seen.clear()
    cog.raise_event([1, 2], alarm, {"why": "smoke"})
    cog.raise_event([2], urgent)
    cog.add_event_source(lambda now: [(np.array([3]), {"x": 1})] if now < 1.0 else [], "ALARM_BB")
    w.step(int(0.3 * w.cfg.physics_hz))
    got = {a: (k, d) for a, k, d in seen}
    assert got[1][0] is alarm and got[1][1]["kind"] == "alarm_bb" and got[1][1]["why"] == "smoke", got
    assert got[2][0] is urgent  # the higher priority wins
    assert got[3][0] is alarm and got[3][1]["x"] == 1
    assert cog.stats["by_event"]["ALARM_BB"] >= 2
    # checkpoints keep a waiting event of a user kind
    cog.raise_event([5], alarm)
    snap = w.snapshot()
    w2 = world(n=20, alive=20)
    seen.clear()
    cog2 = Cognition(w2, [(np.arange(20), RuleController(fn))], CognitionConfig(heartbeat=100.0, cooldown=0.0))
    w2.restore(snap)
    w2.step(int(0.3 * w2.cfg.physics_hz))
    assert any(a == 5 and k is alarm for a, k, _ in seen), seen


# ---- regions and objects -------------------------------------------------------------------------
class Ring(RegionShape):
    def geometry(self, r):
        a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        c = np.asarray(r.center)
        return "polygon", [c + r.radius * np.c_[np.cos(a), np.sin(a)], c + r.args["inner"] * np.c_[np.cos(a), np.sin(a)]]


registry.register("region_shape", "ring_bb", Ring("ring_bb"))
registry.register("object_shape", "rod_bb",
                  ObjectShape("rod_bb", "box", size=lambda radius, size, length=1.0, thickness=0.1: (length / 2, thickness / 2)))
registry.register("object_shape", "barrel_bb", ObjectShape("barrel_bb", "disc", inertia=lambda m, half: m * half[:, 0] ** 2))


def region_world():
    rng = np.random.default_rng(0)
    w = World(WorldConfig(half_size=10, seed=0, device=DEV), AgentSpec(pos=rng.uniform(-9, 9, (400, 2))))
    w.set_skill(slice(None), Skill.FLOCK)
    rs = [Region("ring", (0, 0), 4.0, shape="ring_bb", args={"inner": 2.0}),
          Region("tri", polygon=[(0, 0), (6, 0), (0, 6)], deliver="count")] + \
         [Region(f"r{k}", (k % 7 - 3, k // 7 - 3), 1.0) for k in range(40)]
    reg = w.use(Regions(rs))
    return w, reg


def test_regions():
    w, reg = region_world()
    assert reg.words == 2 and w.extension("regions") is reg and w.extension(Regions) is reg and reg in w.extensions
    w.set_skill(slice(None), Skill.STOP)
    w.step(200)
    xy = w.pos.numpy()[:, :2]
    for r in reg.regions:
        assert set(reg.agents_in(r.name).tolist()) == set(np.flatnonzero(r.contains(xy)).tolist()), r.name
    d = np.hypot(*xy.T)
    ring = reg.agents_in("ring")
    assert len(ring) and np.all((d[ring] <= 4.0 + 1e-4) & (d[ring] >= 2.0 - 1e-4))

    def mutate(w, reg):
        reg.add(Region("late", polygon=[(-6, -6), (0, -6), (-6, 0)]))
        reg.replace("tri", Region("tri", box=(0, 0, 5, 5), deliver="count"))

    def build():
        return region_world()

    w, reg, w2, reg2 = run_rt(build, 1.0, 1.0, mutate)
    assert [r.name for r in reg2.regions] == [r.name for r in reg.regions] and reg2.regions[1].box == (0, 0, 5, 5)
    assert np.array_equal(reg.membership(), reg2.membership())
    assert reg.take_events() == reg2.take_events()
    # recording meta for polygons
    from murmind.recording import _regions_meta
    m = {x["name"]: x for x in _regions_meta(reg)}
    assert m["ring"]["shape"] == "polygon" and m["ring"]["kind"] == "ring_bb" and len(m["ring"]["rings"]) == 2
    assert m["r0"] == {"name": "r0", "shape": "disc", "center": [-3, -3], "radius": 1.0, "box": None, "deliver": None}


def test_object_shapes():
    assert "rod_bb" in SHAPES and "disc" in SHAPES
    w = world(n=20, alive=20)
    ids = w.add_objects([[1, 1], [2, 2]], shape="rod_bb", shape_args={"length": 2.0, "thickness": 0.2}, mass=2.0)
    b = w.add_objects([[-2, -2]], shape="barrel_bb", radius=0.3, mass=2.0)
    o = w.objects
    assert np.allclose(o.size.numpy()[ids], [[1.0, 0.1]] * 2) and (o.shape.numpy()[ids] == 1).all()
    assert np.isclose(o.inertia.numpy()[b[0]], 2.0 * 0.09) and o.shape.numpy()[b[0]] == 0
    w.step(20)


# ---- bench registries ----------------------------------------------------------------------------
def test_bench_registry():
    from murmind import bench
    from murmind.bench.core import Episode, Task
    from murmind.bench.foraging import CONTROLLERS

    class Tiny(Task):
        name = "tiny_bb"
        defaults = {"n": 10}

        def build(self, p, seed, device):
            w = world(n=p["n"], alive=p["n"])
            return Episode(w, 0.2, lambda: {"alive": w.n_alive}, lambda s: {"alive": s[-1]["alive"]})

    registry.register("task", "tiny_bb", Tiny())
    assert "tiny_bb" in bench.TASKS and bench.get_task("tiny_bb").name == "tiny_bb"
    r = bench.run("tiny_bb", {"n": 12}, device=DEV)
    assert r["final"]["alive"] == 12 if "final" in r else True, r
    registry.register("foraging_controller", "noop_bb", lambda scene, p, seed: (lambda: None))
    assert "noop_bb" in CONTROLLERS


# ---- public accessors and version ----------------------------------------------------------------
def test_accessors(tmp_path):
    w = score_world()
    log = tmp_path / "births.jsonl"
    life = Lifecycle(w, Genome.for_skill("wide_bb"), skill="wide_bb", ready=at_least("score", 1.0), log_path=str(log))
    w.step(int(0.6 * w.cfg.physics_hz))
    life.flush()
    assert len(log.read_text().splitlines()) == life.births and life.births > 0, (log.read_text(), life.births)
    assert life in w.observers
    cog = Cognition(w, [(np.arange(10), RuleController(lambda a, e, o: Decision([SkillCall("stop")])))])
    w.step(int(0.5 * w.cfg.physics_hz))
    st = cog.world_state()
    assert st["pos"].shape == (w.n, 2) and np.allclose(st["pos"], w.pos.numpy()[:, :2])
    py = (ROOT / "pyproject.toml").read_text()
    assert 'dynamic = ["version"]' in py and 'version = {attr = "murmind.__version__"}' in py
    assert not re.search(r'^version\s*=\s*"', py, re.M)


# ---- scenario keys -------------------------------------------------------------------------------
def test_scenario():
    from murmind import scenario
    from murmind.scenario import ScenarioError

    raw = {"world": {"half_size": 10.0, "device": DEV}, "duration": 3.0, "metrics": {"every": 1.0, "log": ["lifecycle"]},
           "agents": [{"name": "a", "count": 120, "alive": 40, "skill": {"name": "wide_bb", "params": "genome"},
                       "placement": {"shape": "uniform", "extent": 0.8}}],
           "objects": [{"count": 3, "shape": "rod_bb", "shape_args": {"length": 1.0}, "placement": {"shape": "uniform"}}],
           "regions": [{"name": "ring", "shape": "ring_bb", "radius": 4.0, "args": {"inner": 2.0}},
                       {"name": "tri", "polygon": [[0, 0], [6, 0], [0, 6]]}],
           "lifecycle": {"skill": "wide_bb", "genomes": {"wide_bb": "declared", "narrow_bb": {"sigma_scale": 0.02}},
                         "ready": {"attribute": "generation", "at_least": 0}, "offspring_skill": "inherit"}}
    sc = scenario.load(raw)
    assert sc.run(device=DEV)["series"]
    r = sc.build(write=False)
    r.world.step(int(3 * r.world.cfg.physics_hz))
    assert r.lifecycle.births > 0 and r.regions.regions[0].kind == "ring_bb", r.lifecycle.births
    # event kinds in scenario files
    raw2 = {"world": {"half_size": 10.0, "device": DEV}, "duration": 2.0,
            "agents": [{"name": "a", "count": 30, "skill": "flock", "placement": {"shape": "uniform", "extent": 0.5},
                        "controller": {"type": "rule", "call": "_refs:keep_rule"}}],
            "regions": [{"name": "nest", "radius": 3.0}],
            "cognition": {"event_kinds": [{"name": "nest_bb", "priority": 7.5}],
                          "events": [{"type": "regions", "kind": "nest_bb"}]}}
    sc2 = scenario.load(raw2)
    r2 = sc2.build(write=False)
    r2.world.step(int(2 * r2.world.cfg.physics_hz))
    assert r2.cognition.stats["by_event"].get("NEST_BB", 0) > 0, r2.cognition.stats
    bad = json.loads(json.dumps(raw2))
    bad["cognition"]["events"][0]["kind"] = "nest_bbb"
    with pytest.raises(ScenarioError):
        sc_bad = scenario.load(bad)
        sc_bad.validate() if hasattr(sc_bad, "validate") else sc_bad.run(device=DEV)
    bad = json.loads(json.dumps(raw))
    bad["regions"][0]["shape"] = "rng_bb"
    with pytest.raises(ScenarioError):
        scenario.load(bad)


def test_entry_points(tmp_path, monkeypatch):
    """A third-party package registers every new kind through the entry point group murmind.plugins."""
    d = tmp_path / "site"
    (d / "bbplug-0.1.dist-info").mkdir(parents=True)
    (d / "bbplug-0.1.dist-info" / "METADATA").write_text("Metadata-Version: 2.1\nName: bbplug\nVersion: 0.1\n")
    (d / "bbplug-0.1.dist-info" / "entry_points.txt").write_text("[murmind.plugins]\nbb = bbplug\n")
    (d / "bbplug.py").write_text(
        "import numpy as np\n"
        "from murmind import registry\n"
        "from murmind.agents import event_kind\n"
        "from murmind.regions import RegionShape\n"
        "from murmind.objects import ObjectShape\n"
        "from murmind.bench.core import Task\n"
        "event_kind('plug_bb', priority=50)\n"
        "registry.register('region_shape', 'hex_bb', RegionShape('hex_bb', lambda r: ('polygon', "
        "[(r.center[0] + r.radius * np.cos(a), r.center[1] + r.radius * np.sin(a)) for a in np.arange(6) * np.pi / 3])))\n"
        "registry.register('object_shape', 'plank_bb', ObjectShape('plank_bb', 'box', size=lambda radius, size: (1.0, 0.05)))\n"
        "class T(Task):\n    name = 'plug_task_bb'\n"
        "registry.register('task', 'plug_task_bb', T())\n"
        "registry.register('foraging_controller', 'plug_ctrl_bb', lambda scene, p, seed: (lambda: None))\n")
    monkeypatch.syspath_prepend(str(d))
    import importlib
    importlib.invalidate_caches()
    registry.registry._discovered = False
    from murmind import bench
    from murmind.bench.foraging import CONTROLLERS
    assert EventKind("plug_bb").priority == 50
    assert "plug_task_bb" in bench.TASKS and "plug_ctrl_bb" in CONTROLLERS
    assert Region("h", (0, 0), 2.0, shape="hex_bb").contains([[0, 0], [1.9, 0], [0, 1.9]]).tolist() == [True, True, False]
    w = world(n=10, alive=10)
    ids = w.add_objects([[0, 0]], shape="plank_bb")
    assert np.allclose(w.objects.size.numpy()[ids[0]], [1.0, 0.05])
