"""Stepping with captured graphs (CPU graphs here): the same results as eager launches, a graph kept while the running
skills change, the one-launch grid build equal to the sorted one, and the cached lookups of the host side."""
import json


import numpy as np
import pytest
import warp as wp

from _util import EXAMPLES, json_lines, run_python
from murmind import AgentSpec, Skill, World, WorldConfig, skillkit
from murmind.grid import Grid
from murmind.world import _can_capture

needs_graph = pytest.mark.skipif(not _can_capture("cpu"), reason="this Warp cannot capture graphs on the CPU")


@pytest.mark.parametrize("alive", [False, True])
@pytest.mark.parametrize("n,cell,half", [(1, 0.5, 2.0), (37, 0.3, 2.0), (160, 0.3, 15.0), (300, 1.0, 40.0)])
def test_one_launch_grid_matches_sort(n, cell, half, alive):
    rng = np.random.default_rng(n)
    p = np.zeros((n, 3), np.float32)
    p[:, :2] = rng.uniform(-1.3 * half, 1.3 * half, (n, 2))  # some outside the arena: the table wraps
    p[: n // 4, :2] = p[0, :2]  # several points in one cell
    pos = wp.array(p, dtype=wp.vec3, device="cpu")
    al = wp.array((rng.random(n) < 0.7).astype(np.int32), dtype=int, device="cpu") if alive else None
    a = Grid(n, cell, half, "cpu", alive=al, by_rank=False)
    b = Grid(n, cell, half, "cpu", alive=al, by_rank=True)
    c = Grid(n, cell, half, "cpu", alive=al, by_rank=False, search=True)
    for g in (a, b, c):
        g.ranges.fill_(-7)
        g.ids.fill_(-7)
        g.build(pos)
    assert np.array_equal(a.ids.numpy()[:n], b.ids.numpy()[:n])
    assert np.array_equal(a.starts.numpy(), b.starts.numpy())
    assert np.array_equal(a.ends.numpy(), b.ends.numpy())
    assert np.array_equal(a.ids.numpy()[:n], c.ids.numpy()[:n]) and np.array_equal(a.ranges.numpy(), c.ranges.numpy())


def grid_reference(p, alive, g):
    """ids and ranges of a grid as numpy: points by (bucket, index), dead ones last and in no bucket."""
    inv, dim = np.float32(g.view.inv), g.view.dim
    k = (np.floor(p[:, 1] * inv).astype(int) % dim) * dim + np.floor(p[:, 0] * inv).astype(int) % dim
    if alive is not None:
        k = np.where(alive != 0, k, dim * dim)
    ids = np.argsort(k, kind="stable")
    starts, ends = np.zeros(dim * dim, int), np.zeros(dim * dim, int)
    for b in np.unique(k[k < dim * dim]):
        w = np.flatnonzero(k[ids] == b)
        starts[b], ends[b] = w[0], w[-1] + 1
    return ids, starts, ends


@pytest.mark.parametrize("graph", [False, True])
def test_grid_skips_unchanged_builds(graph):
    """A grid that sorts only when a point changed buckets has the ids and ranges of a full build after every step:
    steps with no change, small moves inside cells, moves across cells, deaths and births; eager and in a graph."""
    if graph and not _can_capture("cpu"):
        pytest.skip("no CPU graphs")
    rng = np.random.default_rng(4)
    n = 300
    p = np.zeros((n, 3), np.float32)
    p[:, :2] = rng.uniform(-9, 9, (n, 2))
    al = np.ones(n, np.int32)
    pos = wp.array(p, dtype=wp.vec3, device="cpu")
    alive = wp.array(al, dtype=int, device="cpu")
    g = Grid(n, 0.4, 10.0, "cpu", alive=alive, by_rank=False, skip_unchanged=True, search=graph)
    cap = None
    if graph:
        g.build(pos)
        with wp.ScopedCapture(device="cpu") as c:
            g.build(pos)
        cap = c.graph
    sorts = 0
    for step in range(40):
        kind = step % 5
        if kind == 1:  # inside cells
            p[:, :2] += rng.uniform(-1e-4, 1e-4, (n, 2)).astype(np.float32)
        elif kind == 2:  # a few across cells
            j = rng.choice(n, 3, replace=False)
            p[j, :2] = rng.uniform(-9, 9, (3, 2))
        elif kind == 3:
            al[rng.choice(n, 2, replace=False)] ^= 1
        pos.assign(p)
        alive.assign(al)
        before = g._last.keys.numpy().copy()
        wp.capture_launch(cap) if graph else g.build(pos)  # eager: a full build (no wait for a condition)
        sorts += int(not np.array_equal(before, g._last.keys.numpy()))
        ids, st, en = grid_reference(p, al, g)
        assert np.array_equal(g.ids.numpy()[:n], ids), step
        assert np.array_equal(g.starts.numpy(), st) and np.array_equal(g.ends.numpy(), en), step
    assert 0 < sorts < 40 if graph else (g._last.keys.numpy() == -2).all()
    g.forget()  # e.g. after a checkpoint replaced the ids: the next build sorts
    g.ids.fill_(0)
    g.build(pos)
    assert np.array_equal(g.ids.numpy()[:n], grid_reference(p, al, g)[0])


def pushed_objects(lanes: bool, sectors: bool, device: str = "cpu"):
    """Agents driving through a dense field of discs and boxes (many contacts each, more than a lane keeps), some
    holding one."""
    from murmind.sensors import Contact

    rng = np.random.default_rng(7)
    w = World(WorldConfig(half_size=1.6, seed=1, device=device, cuda_graph=False),
              AgentSpec(pos=rng.uniform(-1, 1, (12, 2)), radius=0.15))
    g = np.stack(np.meshgrid(np.arange(-1.3, 1.3, 0.04), np.arange(-1.3, 1.3, 0.04)), -1).reshape(-1, 2)
    w.add_objects(g[::2], radius=0.018, mass=0.5)
    w.add_objects(g[1::2], shape="box", size=(0.018, 0.012), mass=0.5)
    if sectors:
        w.add_sensor(Contact())
    w.objects.lanes = lanes
    w.set_skill(slice(None), Skill.NAVIGATE)
    w.step(30)
    w.objects.held.assign(np.where(np.arange(12) % 3 == 0, np.arange(12) * 7, -1).astype(np.int32))
    seen = []
    for _ in range(24):
        w.step(5)
        if lanes:
            seen.append(w.objects._scratch.lanes.count.numpy().copy())
    return w, np.array(seen)


@pytest.mark.parametrize("sectors", [False, True])
def test_object_lanes_match_one_thread_per_agent(sectors):
    (a, _), (b, lc) = pushed_objects(False, sectors), pushed_objects(True, sectors)
    assert lc.max() > 4 and ((lc > 0) & (lc <= 4)).sum() > 10, "the contacts should fill some lanes, overflow others"
    for name in ("pos", "vel", "heading"):
        assert np.array_equal(getattr(a, name).numpy(), getattr(b, name).numpy(), equal_nan=True), name
    for name in ("pos", "vel", "angle", "omega", "held"):
        assert np.array_equal(getattr(a.objects, name).numpy(), getattr(b.objects, name).numpy()), name
    if sectors:
        assert np.array_equal(a._contact_acc.numpy(), b._contact_acc.numpy())


@needs_graph
@pytest.mark.parametrize("cause", ["conditional", "other"])
def test_capture_failure_turns_off_only_its_cause(cause, monkeypatch):
    """Conditional grid builds are turned off only when capturing without them works; any other failure turns graphs
    off and leaves them on."""
    import murmind.grid as G

    real_if, real_run = wp.capture_if, World._run

    def bad_if(*a, **k):
        raise RuntimeError("no conditional nodes here")

    def bad_run(self, ops):
        if wp.get_device("cpu").is_capturing:
            raise RuntimeError("capture broken")
        return real_run(self, ops)

    if cause == "conditional":
        monkeypatch.setattr(wp, "capture_if", bad_if)
    else:
        monkeypatch.setattr(World, "_run", bad_run)
    monkeypatch.setattr(G, "CONDITIONAL", True)
    rng = np.random.default_rng(0)
    w = World(WorldConfig(half_size=6.0, seed=0, device="cpu"), AgentSpec(pos=rng.uniform(-5, 5, (20, 2))))
    w.add_objects(rng.uniform(-4, 4, (12, 2)), radius=0.2)
    w.set_skill(slice(None), Skill.NAVIGATE)
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        w.step(40)
    said = " ".join(str(x.message) for x in caught)
    assert ("without them it works" in said) == (cause == "conditional")
    if cause == "conditional":
        assert not G.CONDITIONAL and w._graph_on and w._graphs
    else:
        assert G.CONDITIONAL and not w._graph_on
    monkeypatch.setattr(wp, "capture_if", real_if)


def test_world_state_is_a_plain_snapshot():
    import copy
    import pickle

    from murmind.cognition import Cognition

    rng = np.random.default_rng(0)
    w = World(WorldConfig(half_size=6.0, seed=0, device="cpu"), AgentSpec(pos=rng.uniform(-5, 5, (20, 2))))
    cog = Cognition(w, [(np.arange(20), None)])
    cog._snapshot()
    s = cog.world_state()
    assert type(s) is dict and set(s) == {"pos", "vel", "head", "nbr", "skill", "type"}
    assert np.array_equal(pickle.loads(pickle.dumps(s))["pos"], s["pos"])
    copy.deepcopy(s)
    assert cog._full_state() is s


class Every:
    """An observer acting every `every` ticks: switches skills, kills and spawns (host code between graph periods)."""

    def __init__(self, every):
        self.every, self.calls = every, 0

    def on_tick(self, w):
        if w.tick % self.every or w.tick == 0:
            return
        self.calls += 1
        k = self.calls
        ids = np.arange(k % 5, w.n, 5)
        w.set_skill(ids, [Skill.FLOCK, Skill.NAVIGATE, Skill.STOP][k % 3])
        if k == 3:
            w.kill(np.arange(4))
        if k == 5:
            w.spawn(np.arange(2), np.array([[1.5, -2.0], [0.6, 0.3]]), Skill.NAVIGATE, [])


def stepped(graph: bool, every: int = 30):
    rng = np.random.default_rng(3)
    w = World(WorldConfig(half_size=6.0, seed=5, device="cpu", cuda_graph=graph),
              AgentSpec(pos=rng.uniform(-5, 5, (40, 2))))
    w.add_objects(rng.uniform(-4, 4, (12, 2)), radius=0.2)
    w.set_skill(slice(None), Skill.NAVIGATE)
    w._max_periods = 16  # as on CUDA: several periods in one graph
    w.attach(Every(every))
    for k in (17, 200, 3, 400):  # steps that start and end mid period
        w.step(k)
        if k == 200:
            w.set_skill(np.arange(10), Skill.FLOCK)
    return w


@needs_graph
@pytest.mark.parametrize("every", [25, 50])  # 50: several periods in one graph between observer calls
def test_cpu_graph_matches_eager(every):
    a, b = stepped(False, every), stepped(True, every)
    assert b._graph is not None and a._graph is None
    assert (max(b._graphs) > 1) == (every == 50)
    for name in ("pos", "vel", "heading", "skill", "status", "nbr", "nbr_count"):
        assert np.array_equal(getattr(a, name).numpy(), getattr(b, name).numpy(), equal_nan=True), name
    assert np.array_equal(a.objects.pos.numpy(), b.objects.pos.numpy())


def sensed_world(graph: bool):
    """Every sensor kind, an ecology with resources, a field updated while the run goes on, objects, an obstacle."""
    from murmind.ecology import EcologyConfig, uniform_resources
    from murmind.environment import Environment
    from murmind.fields import FieldGrid
    from murmind.sensors import (Contact, FieldSensor, GaussianNoise, HomeVector, ImageCamera, Lidar, Neighbors,
                                 ObjectSensor, Proprioception, RangeBearing, SemanticCamera)

    rng = np.random.default_rng(1)
    env = Environment(boxes=np.array([[2, 2, 3, 4]], np.float32), resources=uniform_resources(6.0, 50.0))
    w = World(WorldConfig(half_size=6.0, seed=2, device="cpu", cuda_graph=graph, ecology=EcologyConfig()),
              AgentSpec(pos=rng.uniform(-4, 4, (50, 2)), radius=0.2, sense_radius=3.0, type_id=np.arange(50) % 3), env)
    g = FieldGrid.arena(6.0, 0.5)
    w.add_field("food", g, init=np.ones(g.shape, np.float32),
                update=lambda t, dt: np.full(g.shape, 1.0 + np.sin(t), np.float32), update_hz=5.0)
    w.add_objects(rng.uniform(-3, 3, (8, 2)), radius=0.25)
    for s in (Contact(), Lidar(n_beams=16), Neighbors(holding=True), Proprioception(attributes=()), RangeBearing(),
              SemanticCamera(), ObjectSensor(), HomeVector(drift=0.05),
              FieldSensor("food", patch=2, noise=GaussianNoise(0.05)),
              ImageCamera(size=(8, 8), field="food", pixel_noise=2.0, on_demand=False, name="cam", rate_hz=10)):
        w.add_sensor(s)
    w.set_skill(slice(None), Skill.FLOCK)
    w._max_periods = 16
    for k in (33, 120, 7, 200):
        w.sensors["rab"].send(np.arange(0, w.n, 2), np.full((25, 4), float(k)))
        w.step(k)
        w.set_skill(np.arange(k % 4, w.n, 4), [Skill.FORAGE, Skill.FLOCK, Skill.NAVIGATE][k % 3])
    return w


@needs_graph
def test_cpu_graph_matches_eager_with_every_sensor():
    a, b = sensed_world(False), sensed_world(True)
    assert b._graph is not None
    for name in ("pos", "vel", "heading", "status", "nbr"):
        assert np.array_equal(getattr(a, name).numpy(), getattr(b, name).numpy(), equal_nan=True), name
    for name, s in a.sensors.items():
        for k in [*s.outputs, "valid"]:
            assert np.array_equal(s.read(k), b.sensors[name].read(k), equal_nan=True), (name, k)
    for k, v in a.attr.numpy().items():
        assert np.array_equal(v, b.attr.numpy()[k], equal_nan=True), k
    assert np.array_equal(a.fields["resource"].data.numpy(), b.fields["resource"].data.numpy())


@needs_graph
def test_graph_kept_while_running_skills_change():
    rng = np.random.default_rng(0)
    w = World(WorldConfig(half_size=6.0, seed=0, device="cpu"), AgentSpec(pos=rng.uniform(-5, 5, (20, 2))))
    w.set_skill(slice(None), Skill.NAVIGATE)
    w.step(20)
    w.set_skill(np.arange(5), Skill.FLOCK)
    w.step(20)
    g = w._graph
    for s in (Skill.NAVIGATE, Skill.FLOCK, Skill.NAVIGATE, Skill.FLOCK):  # skills launched before: no new capture
        w.set_skill(np.arange(3), s)
        w.step(20)
        assert w._graph is g


@needs_graph
def test_periods_run_as_one_graph_up_to_the_next_observer():
    rng = np.random.default_rng(0)
    w = World(WorldConfig(half_size=6.0, seed=0, device="cpu"), AgentSpec(pos=rng.uniform(-5, 5, (20, 2))))
    w.set_skill(slice(None), Skill.NAVIGATE)
    w._max_periods = 16
    seen = []
    w.attach(type("Obs", (), {"every": 100, "on_tick": lambda self, w: seen.append(w.tick)})())
    w.step(10)  # one period
    w.step(1000)  # 9 periods to tick 100 (8 + 1), then 10 at a time (8 + 2)
    assert sorted(w._graphs) == [1, 2, 8]
    assert seen == list(range(0, 1011, 100)) and w.tick == 1010 and w.last_sense_tick == 1000


def test_validate_call_index_follows_the_registry():
    from murmind.skillkit import SkillError

    class Ctx:
        refs, visible, max_speed, half_size, defaults = {}, set(), 1.0, 10.0, {}

    sid, _ = skillkit.validate_call("explore", {}, Ctx())
    assert sid == skillkit.get("explore").runs.id
    with pytest.raises(SkillError, match="unknown skill 'explore'; available: stop"):
        skillkit.validate_call("explore", {}, Ctx(), names=["stop"])
    skillkit.preset("idx_probe", "explore", {}, tool="idx_probe_tool")
    sid, _ = skillkit.validate_call("idx_probe_tool", {}, Ctx(), names=["idx_probe"])
    assert sid == skillkit.get("explore").runs.id
    skillkit.unregister("idx_probe")
    with pytest.raises(SkillError):
        skillkit.validate_call("idx_probe_tool", {}, Ctx())


def test_validate_call_index_follows_a_reordered_registry():
    """Two skills with one tool name: validate_call picks the first in registration order, as tools() offers it,
    also after the registry was reordered in place (as a restored checkpoint does)."""
    class Ctx:
        refs, visible, max_speed, half_size, defaults = {}, set(), 1.0, 10.0, {}

    skillkit.preset("idx_a", "explore", {}, tool="idx_shared")
    skillkit.preset("idx_b", "flock", {}, tool="idx_shared")
    try:
        first = lambda: next(s for s in skillkit.tools() if s.tool == "idx_shared").runs.id  # noqa: E731
        assert skillkit.validate_call("idx_shared", {}, Ctx())[0] == first() == skillkit.get("explore").runs.id
        reg = skillkit.REGISTRY
        items = dict(reg)
        keys = [k for k in items if k != "idx_a"] + ["idx_a"]
        reg.clear()
        reg.update({k: items[k] for k in keys})
        assert skillkit.validate_call("idx_shared", {}, Ctx())[0] == first() == skillkit.get("flock").runs.id
    finally:
        skillkit.unregister("idx_a")
        skillkit.unregister("idx_b")


LIB = {"skills": [{"name": "fl_loop", "kind": "composite", "description": "forage again and again",
                   "definition": {"params": {}, "loop": {"max_time": 20.0}, "steps": [
                       {"skill": "search_step", "args": {}, "unless": ["seed_in_sight"],
                        "alts": [{"skill": "grab", "args": {}, "when": ["seed_in_sight"]}], "repeat": "inf",
                        "until": ["carrying"], "on_fail": "next"},
                       {"skill": "carry_step", "args": {"tolerance": 1.0}, "repeat": "inf",
                        "until": ["at_home(tolerance=1.0)"], "on_fail": "next"},
                       {"skill": "release", "args": {}}]}}],
       "library": ["fl_loop"]}


@needs_graph
@pytest.mark.slow
def test_continuous_graph_matches_eager(tmp_path):
    """skill_evolution/continuous.py (primitive controller, a looped skill in every library, births and deaths): graphs
    on and off write the same records, decision logs included."""
    (tmp_path / "lib.json").write_text(json.dumps(LIB))
    files = ["generations.jsonl", "deliveries.jsonl", "births.jsonl", "skills.jsonl"] + \
        [f"decisions_w{k:05d}.jsonl.gz" for k in range(3)]
    args = ["--controller", "primitive", "--n", "24", "--seeds", "200", "--half-size", "6", "--clusters", "3",
            "--lifespan", "40", "--window", "20", "--hours", str(60.5 / 3600), "--library", str(tmp_path / "lib.json"),
            "--p-summarize", "1", "--keep-logs", "1", "--checkpoint-every", "0", "--device", "cpu", "--out", "o"]
    got = {}
    for graph in (False, True):
        d = tmp_path / str(graph)
        d.mkdir()
        code = (f"import sys; sys.path.insert(0, {str(EXAMPLES / 'skill_evolution')!r})\n"
                f"from murmind.bench.foraging import Foraging; Foraging.defaults['cuda_graph'] = {graph}\n"
                "import murmind.world as W; _i = W.World.__init__\n"  # several periods per graph, as on CUDA
                "def _init(self, *a, **k): _i(self, *a, **k); self._max_periods = 16\n"
                "W.World.__init__ = _init\n"
                "import murmind.objects as O; _o = O.Objects.__init__\n"  # and the agents' object search in lanes
                "def _oinit(self, *a, **k): _o(self, *a, **k); self.lanes = True\n"
                "O.Objects.__init__ = _oinit\n"
                f"import continuous; continuous.main({args!r})\n")
        run_python(["-c", code], d)
        out = {}
        for f in files:
            p = d / "o" / f
            if f.endswith(".gz"):
                import gzip

                out[f] = json_lines(gzip.open(p, "rt").read(), {"wall_t0", "wall_t1", "speed"})
            else:
                out[f] = json_lines(p.read_text(), {"wall_t0", "wall_t1", "speed"})
        got[graph] = out
    assert got[True]["deliveries.jsonl"], "nothing delivered: the check would be weak"
    for f in files:
        assert got[False][f] == got[True][f], f"{f}: graphs changed the run"


def test_fetch_on_the_cpu_is_numpy():
    from murmind.world import fetch
    a = wp.array(np.arange(6, dtype=np.float32), device="cpu")
    b = wp.array(np.ones((2, 3), np.int32), device="cpu")
    x, y = fetch(a, b)
    assert np.array_equal(x, a.numpy()) and np.array_equal(y, b.numpy())
