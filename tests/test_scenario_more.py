"""Scenario keys for populations, per-agent draws, object subsets, obstacles and navigation maps, the schedule and
list expressions: each declared, built and run on CPU, wrong ones rejected; and the scenario files that reproduce
examples/flocking --hetero, examples/warehouse and heavy foraging seeds."""
import json

import numpy as np
import pytest

from _util import EXAMPLES, strip_wall
from murmind import registry, scenario
from murmind.scenario import ScenarioError

BASE = {"world": {"half_size": 10.0, "device": "cpu"}, "duration": 2.0, "metrics": {"every": 1.0, "log": ["order"]},
        "agents": [{"name": "a", "count": 20, "placement": {"shape": "uniform", "extent": 0.5},
                    "skill": {"name": "flock", "params": [1.0, 0.05, 0.05, 0.4, 0.5, 0.05, 2.0]}}]}


def merge(d, **kw):
    out = json.loads(json.dumps(d))
    out.update(kw)
    return out


def state(run):
    w = run.world
    return w.pos.numpy().tobytes(), w.vel.numpy().tobytes(), w.tick


# ---- expressions ---------------------------------------------------------------------------------
def test_list_expressions():
    names = {"xs": [1.0, 2.0, 3.0]}
    assert scenario.evaluate("[2 * x for x in xs if x != 2]", names) == [2.0, 6.0]
    assert scenario.evaluate("[[i, j] for i in range(2) for j in range(i + 1)]", {}) == [[0, 0], [1, 0], [1, 1]]
    assert scenario.evaluate("[a + b for a, b in [[1, 2], [3, 4]]]", {}) == [3, 7]
    assert scenario.evaluate("xs[:-1]", names) == [1.0, 2.0] and scenario.evaluate("len(xs) + sum(xs)", names) == 9.0
    with pytest.raises(ScenarioError, match="unknown name 'y'"):
        scenario.evaluate("[y for x in xs]", names)
    with pytest.raises(ScenarioError, match="not allowed"):
        scenario.evaluate("{x for x in xs}", names)


# ---- per-agent draws -----------------------------------------------------------------------------
def test_draws_and_each():
    raw = merge(BASE)
    g = raw["agents"][0]
    g.update(draws={"kind": {"integers": [0, 3]}, "j": {"uniform": [0.9, 1.1]}, "c": {"choice": [4, 8], "p": [0.5, 0.5]}},
             type_id={"each": "kind"},
             body={"radius": {"each": "[0.1, 0.2, 0.3][kind] * j"}, "k_nearest": {"each": "c"}, "mass": 2.0})
    g["skill"] = {"name": "flock", "params": [1.0, 0.05, 0.05, {"each": "2 * radius"}, {"each": "where(kind == 0, 0.7, 0.4)"},
                                              0.05, 2.0]}
    run = scenario.load(raw).build(write=False)
    rng = np.random.default_rng(0)
    rng.uniform(-5.0, 5.0, (20, 2))
    kind, j, c = rng.integers(0, 3, 20), rng.uniform(0.9, 1.1, 20), rng.choice(np.asarray([4, 8]), 20, p=[0.5, 0.5])
    w = run.world
    r = np.array([0.1, 0.2, 0.3])[kind] * j
    assert np.array_equal(run.draws["a"]["kind"], kind)
    assert np.array_equal(w.radius.numpy(), r.astype(np.float32))
    assert np.array_equal(w.type_id, kind) and np.array_equal(w.k_nearest.numpy(), c)
    p = w.params.numpy().reshape(20, -1)
    assert np.array_equal(p[:, 3], (2 * r).astype(np.float32))
    assert np.array_equal(p[:, 4], np.where(kind == 0, 0.7, 0.4).astype(np.float32))


def test_hetero_flocking_file_equals_script(monkeypatch):
    """examples/scenarios/flocking_hetero.yaml builds the agents of examples/flocking/flocking.py --hetero."""
    monkeypatch.syspath_prepend(str(EXAMPLES / "flocking"))
    import flocking

    n = 400
    sc = scenario.load(EXAMPLES / "scenarios" / "flocking_hetero.yaml", {"vars.n": n, "world.device": "cpu"})
    run = sc.build(write=False)
    half = 0.5 * np.sqrt(n / 0.25)
    spec, params = flocking.make_agents(n, half, True, np.random.default_rng(0))
    w = run.world
    for k in ("radius", "mass", "sense_radius", "k_nearest"):
        assert np.array_equal(getattr(w, k).numpy(), spec.column(k, getattr(w, k).numpy().dtype)), k
    assert np.array_equal(w.type_id, spec.type_id)
    assert np.array_equal(w.params.numpy().reshape(n, -1)[:, :7], params)


# ---- objects -------------------------------------------------------------------------------------
def test_object_subsets():
    raw = merge(BASE, objects=[{"name": "seeds", "count": 40, "radius": 0.1, "mass": 2.0,
                                "subsets": [{"name": "heavy", "fraction": 0.25, "seed": 7, "radius": 0.3, "mass": 5.0,
                                             "type_id": 1},
                                            {"name": "slick", "count": 3, "select": "first", "friction": 0.01}]}])
    run = scenario.load(raw).build(write=False)
    o = run.world.objects
    heavy = np.sort(np.random.default_rng(7).permutation(40)[:10])
    assert run.objects["heavy"].tolist() == heavy.tolist() and run.objects["slick"].tolist() == [0, 1, 2]
    assert o.mass.numpy()[:40][heavy].tolist() == [5.0] * 10 and (o.type_id.numpy()[:40] == 1).sum() == 10
    assert np.allclose(o.friction.numpy()[:3], 0.01) and np.allclose(o.size.numpy()[heavy, 0], 0.3)


# ---- obstacles, navigation maps, free_cells --------------------------------------------------------
def nav_raw():
    raw = merge(BASE, environment={"boxes": [[-1.0, 2.0, 1.0, 3.0]],
                                   "obstacles": [{"name": "door", "box": [-0.5, -4.0, 0.5, 1.0], "active": False}],
                                   "navigation": {"goals": [[5.0, 0.0], [-5.0, 5.0]], "cell": 0.5, "maps": [[], ["door"]]}})
    raw["agents"][0]["placement"] = {"shape": "free_cells", "clearance": 0.6}
    return raw


def test_obstacles_maps_free_cells():
    from murmind.environment import nav_fields

    run = scenario.load(nav_raw()).build(write=False)
    w = run.world
    assert run.obstacles == {"door": 1} and w.env.active.tolist() == [True, False]
    a = nav_fields(10.0, np.array([[-1.0, 2.0, 1.0, 3.0]], np.float32), [[5.0, 0.0], [-5.0, 5.0]], cell=0.5)
    b = nav_fields(10.0, np.array([[-1.0, 2.0, 1.0, 3.0], [-0.5, -4.0, 0.5, 1.0]], np.float32), [[5.0, 0.0], [-5.0, 5.0]],
                   cell=0.5)
    nav = w.env.fields
    assert nav.n_fields == 4 and np.array_equal(nav.distance, np.concatenate([a.distance, b.distance]))
    pos = w.pos.numpy()[:, :2]
    assert not ((np.abs(pos[:, 0]) < 1.6) & (pos[:, 1] > 1.4) & (pos[:, 1] < 3.6)).any()  # off the box


# ---- schedule ------------------------------------------------------------------------------------
def at_time(sc, t):
    """Run a scenario's task to time t (s) and return its run."""
    task = scenario.ScenarioTask(sc)
    ep = task.build({}, sc.spec.seed, "cpu")
    while ep.world.time < t - 1e-9:
        ep.step(min(sc.spec.metrics.every, t - ep.world.time))
    return task.last_run


def test_schedule_world_actions(here_dir):
    raw = nav_raw()
    raw["agents"][0].update(count=20, alive=15, name="a")
    raw["agents"][0]["subsets"] = [{"name": "first5", "count": 5, "select": "first"}]
    raw.update(duration=4.0, metrics={"every": 0.5, "log": ["order"]}, regions=[{"name": "nest", "radius": 1.0}],
               objects=[{"name": "rocks", "count": 4, "placement": {"shape": "uniform", "extent": 0.3}}],
               schedule=[{"at": 0, "do": "skill", "skill": "stop", "agents": ["first5"]},
                         {"at": 1.0, "do": "obstacle", "name": "door"},
                         {"at": 1.0, "do": "kill", "agents": ["first5"], "fraction": 0.4},
                         {"at": 1.5, "do": "spawn", "group": "a", "count": 3,
                          "placement": {"shape": "disc", "center": [5.0, 5.0], "radius": 0.5}, "skill": "stop"},
                         {"at": 2.0, "do": "objects", "add": {"name": "crates", "count": 2, "shape": "box",
                                                               "size": [0.2, 0.2], "placement": {"shape": "points",
                                                                                                 "points": [[3, 3], [4, 4]]}}},
                         {"at": 2.0, "do": "objects", "remove": "rocks"},
                         {"at": 2.5, "do": "region", "name": "dock", "box": [2, 2, 4, 4], "deliver": "count"},
                         {"at": 2.5, "do": "region", "name": "nest", "remove": True},
                         {"at": 3.0, "do": "call", "fn": "_kk_mark:mark", "args": {"value": 7}}])
    here_dir.joinpath("_kk_mark.py").write_text("def mark(run, value):\n    run.marked = (run.world.time, value)\n")
    sc = scenario.load(raw)
    run = at_time(sc, 0.5)
    assert (run.world.skill.numpy()[:5] == 0).all() and not run.world.env.active[1]
    run = at_time(sc, 1.0)
    assert run.world.env.active[1] and run.world.alive.numpy()[:5].sum() == 3
    run = at_time(sc, 2.0)
    born = [0, 1, 15]  # the first free slots of the group: the two killed ones, then the first never alive
    assert run.world.alive.numpy().sum() == 16 and np.allclose(run.world.pos.numpy()[born, :2], 5.0, atol=0.6)
    assert run.world.objects.alive.numpy()[run.objects["rocks"]].sum() == 0 and len(run.objects["crates"]) == 2
    run = at_time(sc, 3.0)
    assert [r.name for r in run.regions.regions] == ["nest", "dock"] and run.regions.regions[0].radius == 0.0
    assert run.marked == (3.0, 7)


@pytest.fixture
def here_dir(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(tmp_path))
    return tmp_path


def test_schedule_field_and_controller():
    registry.register("field", "kk_const", lambda half_size, value=1.0: np.full((int(2 * half_size),) * 2, value),
                      replace=True)
    raw = merge(BASE, fields={"heat": {"type": "kk_const", "cell": 1.0}},
                schedule=[{"at": 1.0, "do": "field", "name": "heat", "value": 2.5},
                          {"at": 1.5, "do": "field", "name": "heat", "scale": 2.0},
                          {"at": 1.0, "do": "controller", "agents": ["a"],
                           "controller": {"type": "rule", "skill": "stop"}}])
    raw["schedule"].sort(key=lambda a: a["at"])
    raw["agents"][0]["controller"] = {"type": "rule", "skill": "flock"}
    sc = scenario.load(raw)
    run = at_time(sc, 1.0)
    assert np.allclose(run.world.fields["heat"].numpy(), 2.5)
    cog = run.cognition
    assert all(type(cog.controllers[k]).__name__ == "RuleController" for k in cog.ctrl[:20]) and cog.ctrl[0] != 0
    run = at_time(sc, 2.0)
    assert np.allclose(run.world.fields["heat"].numpy(), 5.0)


# ---- populations ---------------------------------------------------------------------------------
def test_populations_equal_solo_runs(tmp_path):
    raw = merge(BASE, populations=[{"name": "small"}, {"name": "big", "set": {"agents.a.count": 40}}])
    sc = scenario.load(raw)
    r = sc.run(out=tmp_path / "p", device="cpu")
    for name, ov in (("small", {}), ("big", {"agents.a.count": 40})):
        solo = scenario.load({k: v for k, v in raw.items() if k != "populations"}, ov).run(device="cpu")
        mine = [json.loads(x) for x in (tmp_path / "p" / name / "metrics.jsonl").read_text().splitlines()]
        assert mine == solo["series"] and r["populations"][name]["result"] == solo["result"]
        assert {k[len(name) + 1:]: v for k, v in r["result"].items() if k.startswith(name + "/")} == solo["result"]
    assert json.loads((tmp_path / "p" / "result.json").read_text())["result"] == r["result"]


def test_paired_and_unpaired_seeds():
    raw = merge(BASE, seed=5, populations=[{"name": "x"}, {"name": "y"}])
    sc = scenario.load(raw)
    assert [p.spec.seed for _, p in sc.populations] == [5, 5]
    r = sc.run(device="cpu")
    assert r["populations"]["x"]["result"] == r["populations"]["y"]["result"]
    raw["populations"] = {"paired": False, "members": [{"name": "x"}, {"name": "y"}]}
    assert [p.spec.seed for _, p in scenario.load(raw).populations] == [5, 6]


def test_populations_share_backends(tmp_path):
    made = []
    fb = registry.get("backend", "function")

    def counting(fn, latency=None):
        made.append(fb(fn=fn, latency=latency))
        return made[-1]

    registry.register("backend", "kk_counting", counting, replace=True)
    raw = merge(BASE, backends={"m": {"type": "kk_counting", "fn": {"ref": "murmind.bench.informed:mock_model"},
                                      "latency": "fixed:0.5"}},
                populations=[{"name": "x"}, {"name": "y", "set": {"agents.a.count": 10}},
                             {"name": "z", "set": {"backends.m.latency": "fixed:0.25"}}],
                cognition={"log": {"path": "d.jsonl"}})
    raw["agents"][0]["controller"] = {"type": "model", "backend": "m"}
    scenario.load(raw).run(out=tmp_path / "o", device="cpu")
    assert len(made) == 2  # x and y share one; z has another configuration
    row = json.loads((tmp_path / "o" / "y" / "d.jsonl").read_text().splitlines()[0])
    assert row["type"] == "meta" and row["population"] == "y"


@pytest.mark.slow
def test_populations_with_generations(tmp_path):
    sc = scenario.load(EXAMPLES / "scenarios" / "skill_evolution.yaml",
                       {"vars.n": 20, "vars.seeds": 60, "vars.half": 10.0, "generations.count": 2, "duration": 10.0,
                        "world.device": "cpu",
                        "populations": [{"name": "evolving"}, {"name": "control", "set": {"libraries.operators": []}}]})
    r = sc.run(out=tmp_path / "o", device="cpu")
    assert set(r["populations"]) == {"evolving", "control"}
    for name in ("evolving", "control"):
        lines = (tmp_path / "o" / name / "generations.jsonl").read_text().splitlines()
        assert len(lines) == 2
    solo = scenario.load(EXAMPLES / "scenarios" / "skill_evolution.yaml",
                         {"vars.n": 20, "vars.seeds": 60, "vars.half": 10.0, "generations.count": 2, "duration": 10.0,
                          "world.device": "cpu"}).run(device="cpu")
    assert strip_wall(r["populations"]["evolving"]["result"]) == strip_wall(solo["result"])


# ---- errors --------------------------------------------------------------------------------------
def bad(**kw):
    raw = merge(BASE)
    for k, v in kw.items():
        scenario.set_key(raw, k.replace("__", "."), v)
    return raw


@pytest.mark.parametrize("raw,msg", [
    (bad(agents__0__draws={"k": {"unifrom": [0, 1]}}), "did you mean 'uniform'"),
    (bad(agents__0__draws={"radius": {"uniform": [0, 1]}}), "is taken"),
    (bad(agents__0__body={"radius": {"eachh": "1"}}), "expected a value or {each: expr}"),
    (bad(objects=[{"count": 4, "subsets": [{"name": "h", "count": 1, "fraction": 0.5}]}]), "give count or fraction"),
    (bad(objects=[{"count": 4, "subsets": [{"name": "h", "count": 1, "colour": 1}]}]), "unknown key 'colour'"),
    (bad(schedule=[{"at": 1, "do": "obstacel", "name": "x"}]), "did you mean 'obstacle'"),
    (bad(schedule=[{"at": 1, "do": "obstacle", "name": "x"}]), "no obstacle 'x'"),
    (bad(schedule=[{"at": 1, "do": "kill", "agents": ["b"]}]), "no group or subset 'b'"),
    (bad(schedule=[{"at": 2, "do": "kill"}, {"at": 1, "do": "kill"}]), "time order"),
    (bad(schedule=[{"at": 1, "do": "skill", "skill": "stop", "agnets": ["a"]}]), "did you mean 'agents'"),
    (bad(environment={"obstacles": [{"box": [0, 0, 1, 1], "nmae": "d"}]}), "did you mean 'name'"),
    (bad(environment={"navigation": {"goals": [[1, 1]], "maps": [["door"]]}}), "no obstacle 'door'"),
    (bad(populations=[{"name": "x", "set": {"seed": 3}}]), "share the seed"),
    (bad(populations=[{"name": "x"}, {"name": "x"}]), "used twice"),
    (bad(populations=[{"name": "x", "sett": {}}]), "did you mean 'set'"),
    (bad(populations=[{"name": "x", "set": {"agents.a.cont": 3}}]), "populations.members.0"),
])
def test_rejected(raw, msg):
    with pytest.raises(ScenarioError, match=msg.replace("{", r"\{").replace("}", r"\}").replace("(", r"\(")):
        scenario.load(raw)


def test_unknown_name_in_per_agent_value():
    with pytest.raises(ScenarioError, match="unknown name 'zz'"):
        scenario.load(bad(agents__0__body={"radius": {"each": "zz"}})).build(write=False)


def test_reference_lists_new_sections():
    ref = scenario.reference()
    for title in ("populations", "schedule[]", "environment.obstacles[]", "objects[].subsets[]"):
        assert f"#### {title}" in ref, title


# ---- the scenario files that reproduce example scripts -------------------------------------------
@pytest.mark.slow
def test_warehouse_file_equals_script(monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(EXAMPLES / "warehouse"))
    import warehouse

    from murmind import bench

    worlds = []

    class Captured(warehouse.World):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            worlds.append(self)

    monkeypatch.setattr(warehouse, "World", Captured)
    monkeypatch.setattr("sys.argv", ["warehouse.py", "--n", "200", "--seconds", "10", "--block-at", "5", "--device", "cpu"])
    warehouse.main()
    rows = [json.loads(x) for x in capsys.readouterr().out.splitlines() if x.startswith("{")]
    sc = scenario.load(EXAMPLES / "scenarios" / "warehouse.yaml", {"vars.n": 200, "duration": 10.0, "vars.block_at": 5.0,
                                                                     "world.device": "cpu"})
    task = scenario.ScenarioTask(sc)
    r = bench.run(task, {}, seed=0, device="cpu", sample_every=5.0)
    a, b = worlds[-1], task.last_run.world
    assert a.pos.numpy().tobytes() == b.pos.numpy().tobytes() and a.vel.numpy().tobytes() == b.vel.numpy().tobytes()
    keys = ("blocked", "deliveries_per_min", "knows", "mean_speed_moving", "near_block", "in_top", "in_mid", "in_bottom")
    assert [{k: x[k] for k in keys} for x in rows] == [{k: x[k] for k in keys} for x in r["series"][1:]]


@pytest.mark.slow
def test_heavy_seeds_file_equals_bench(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLES / "foraging"))
    import rules  # noqa: F401

    from murmind import bench
    from murmind.bench import foraging as bf

    scenes = []
    build_scene = bf.build_scene
    monkeypatch.setattr(bf, "build_scene", lambda *a, **k: scenes.append(build_scene(*a, **k)) or scenes[-1])
    p = {"controller": "fidelity", "distribution": "clustered", "n": 30, "seeds": 120, "half_size": 10.0, "seconds": 30.0,
         "heavy_fraction": 0.3, "carriers": 2}
    a = bench.run("foraging", p, seed=1, device="cpu", sample_every=5.0)
    sc = scenario.load(EXAMPLES / "scenarios" / "foraging.yaml",
                       {"vars.controller": "fidelity", "vars.distribution": "clustered", "vars.n": 30, "vars.seeds": 120,
                        "vars.half": 10.0, "duration": 30.0, "seed": 1, "world.device": "cpu", "vars.heavy_fraction": 0.3,
                        "vars.carriers": 2})
    task = scenario.ScenarioTask(sc)
    b = bench.run(task, {}, seed=1, device="cpu", sample_every=5.0)
    wa, wb = scenes[-1].world, task.last_run.world
    assert scenes[-1].heavy_ids.tolist() == task.last_run.objects["heavy_seeds"].tolist()
    for k in ("size", "mass", "friction", "type_id"):
        assert getattr(wa.objects, k).numpy().tobytes() == getattr(wb.objects, k).numpy().tobytes(), k
    assert wa.pos.numpy().tobytes() == wb.pos.numpy().tobytes()
    assert a["result"]["delivered"] == b["result"]["delivered"]
