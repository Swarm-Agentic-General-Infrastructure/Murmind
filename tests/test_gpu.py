"""CUDA tests (skipped without a CUDA device): the CUDA-graph path gives the same results as eager launches and is
reproducible, and a large swarm steps without trouble."""
import numpy as np
import pytest

from murmind import AgentSpec, Skill, World, WorldConfig

pytestmark = pytest.mark.gpu


def flock(n, graph, seed=0, half=None):
    half = half or float(np.sqrt(n / 0.25) / 2)
    rng = np.random.default_rng(seed)
    w = World(WorldConfig(half_size=half, seed=seed, device="cuda:0", cuda_graph=graph),
              AgentSpec(pos=rng.uniform(-0.95 * half, 0.95 * half, (n, 2))))
    w.set_skill(slice(None), Skill.FLOCK)
    return w


def test_cuda_graph_matches_eager_and_repeats():
    runs = []
    for graph in (True, True, False):
        w = flock(2000, graph)
        w.step(1003)  # ends mid skill period
        w.sync()
        runs.append(w.pos.numpy().copy())
    assert np.array_equal(runs[0], runs[1]), "graph runs differ"
    assert np.allclose(runs[0], runs[2], atol=1e-5), "graph and eager launches differ"


def test_cuda_graph_checkpoint_round_trip():
    a = flock(2000, True, seed=1)
    a.step(777)
    snap = a.snapshot()
    a.step(1000)
    b = flock(2000, True, seed=1)
    b.restore(snap)
    b.step(1000)
    a.sync()
    b.sync()
    assert np.array_equal(a.pos.numpy(), b.pos.numpy())


def test_scale_smoke():
    w = flock(100_000, True)
    w.step(500)  # one simulated second
    w.sync()
    p = w.pos.numpy()
    assert np.isfinite(p).all() and int(w.n_alive) == 100_000
    assert np.abs(p[:, :2]).max() <= w.cfg.half_size + 1e-3


@pytest.mark.parametrize("alive", [False, True])
@pytest.mark.parametrize("n,cell,half", [(1, 0.5, 2.0), (160, 0.3, 15.0), (500, 1.0, 40.0)])
def test_one_launch_grid_matches_sort(n, cell, half, alive):
    import warp as wp

    from murmind.grid import Grid

    rng = np.random.default_rng(n)
    p = np.zeros((n, 3), np.float32)
    p[:, :2] = rng.uniform(-1.3 * half, 1.3 * half, (n, 2))
    p[: n // 4, :2] = p[0, :2]
    pos = wp.array(p, dtype=wp.vec3, device="cuda:0")
    al = wp.array((rng.random(n) < 0.7).astype(np.int32), dtype=int, device="cuda:0") if alive else None
    a = Grid(n, cell, half, "cuda:0", alive=al, by_rank=False, search=False)
    b = Grid(n, cell, half, "cuda:0", alive=al, by_rank=True)
    c = Grid(n, cell, half, "cuda:0", alive=al, by_rank=False, search=True)
    for g in (a, b, c):
        g.build(pos)
    for g in (b, c):
        assert np.array_equal(a.ids.numpy()[:n], g.ids.numpy()[:n])
        assert np.array_equal(a.starts.numpy(), g.starts.numpy()) and np.array_equal(a.ends.numpy(), g.ends.numpy())


def test_grid_skip_in_a_cuda_graph():
    """A grid that sorts only when a bucket changed (a conditional node) equals a full build at every replay."""
    import warp as wp

    from murmind.grid import Grid

    rng = np.random.default_rng(2)
    n = 1600
    p = np.zeros((n, 3), np.float32)
    p[:, :2] = rng.uniform(-14, 14, (n, 2))
    al = np.ones(n, np.int32)
    pos = wp.array(p, dtype=wp.vec3, device="cuda:0")
    alive = wp.array(al, dtype=int, device="cuda:0")
    g = Grid(n, 0.2, 15.0, "cuda:0", alive=alive, skip_unchanged=True)
    ref = Grid(n, 0.2, 15.0, "cuda:0", alive=alive)
    g.build(pos)
    with wp.ScopedCapture(device="cuda:0") as cap:
        g.build(pos)
    for step in range(30):
        if step % 3 == 1:
            j = rng.choice(n, 4, replace=False)
            p[j, :2] = rng.uniform(-14, 14, (4, 2))
        if step % 7 == 2:
            al[rng.choice(n, 3, replace=False)] ^= 1
        pos.assign(p)
        alive.assign(al)
        wp.capture_launch(cap.graph)
        ref.build(pos)
        assert np.array_equal(g.ids.numpy()[:n], ref.ids.numpy()[:n]), step
        assert np.array_equal(g.ranges.numpy(), ref.ranges.numpy()), step


def test_object_lanes_match_on_cuda():
    """Agents' object contacts searched in lanes give the same state as one thread per agent (a foraging scene)."""
    import murmind.objects as O
    from murmind.bench.foraging import Foraging, build_scene

    out = []
    for lanes in (False, True):
        O.SEARCH_LANES = lanes
        try:
            sc = build_scene(dict(Foraging.defaults, n=160, seeds=1600, half_size=15.0), 0, "cuda:0")
        finally:
            O.SEARCH_LANES = None
        w = sc.world
        names = ["search", "pick_up", "carry_home", "explore"]
        for k, s in enumerate(names):
            w.set_skill(np.arange(k, w.n, len(names)), s)
        for t in range(10):
            w.step(250)
            w.set_skill(np.arange(t % 4, w.n, 4), names[(t + 1) % 4])
        w.sync()
        out.append([w.pos.numpy(), w.vel.numpy(), w.objects.pos.numpy(), w.objects.held.numpy()])
    for x, y in zip(*out):
        assert np.array_equal(x, y, equal_nan=True)


def test_foraging_graph_matches_eager():
    """A foraging scene (objects, regions, skill switches between steps): graphs on and off give the same state."""
    from murmind.bench.foraging import Foraging, build_scene

    out = []
    for graph in (False, True):
        sc = build_scene(dict(Foraging.defaults, n=160, seeds=400, half_size=15.0, cuda_graph=graph), 0, "cuda:0")
        w = sc.world
        for k, s in enumerate(("search", "pick_up", "carry_home", "search")):
            w.set_skill(np.arange(k, w.n, 3), s)
            w.step(250 + k)
        w.sync()
        out.append((w.pos.numpy().copy(), w.objects.pos.numpy().copy(), w.status.numpy().copy()))
    assert np.allclose(out[0][0], out[1][0], atol=1e-5) and np.allclose(out[0][1], out[1][1], atol=1e-5)


def test_fetch_reads_like_numpy():
    import warp as wp
    from murmind.world import fetch

    w = flock(300, True)
    w.step(57)
    a = [w.pos, w.status, w.nbr, w.alive, wp.zeros(5, dtype=int, device="cpu")]
    for _ in range(2):  # the second time through the kept pinned buffers
        got = fetch(*a)
        for x, y in zip(a, got):
            assert np.array_equal(x.numpy(), y)
        w.step(10)
    got[0][:] = 7  # a fresh copy each time
    assert not np.array_equal(fetch(w.pos)[0], got[0])


@pytest.mark.parametrize("sectors", [False, True])
def test_object_lanes_match_on_a_dense_field_on_cuda(sectors):
    """Agents in a dense field of discs and boxes (lanes full and overflowing): the same bits as one thread per
    agent, contact sectors included."""
    from test_stepping import pushed_objects

    (a, _), (b, lc) = pushed_objects(False, sectors, "cuda:0"), pushed_objects(True, sectors, "cuda:0")
    assert lc.max() > 4 and ((lc > 0) & (lc <= 4)).sum() > 10
    for name in ("pos", "vel", "heading"):
        assert np.array_equal(getattr(a, name).numpy(), getattr(b, name).numpy(), equal_nan=True), name
    for name in ("pos", "vel", "angle", "omega", "held"):
        assert np.array_equal(getattr(a.objects, name).numpy(), getattr(b.objects, name).numpy()), name
    if sectors:
        assert np.array_equal(a._contact_acc.numpy(), b._contact_acc.numpy())
