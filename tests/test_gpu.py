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
    a = Grid(n, cell, half, "cuda:0", alive=al, by_rank=False)
    b = Grid(n, cell, half, "cuda:0", alive=al, by_rank=True)
    for g in (a, b):
        g.build(pos)
    assert np.array_equal(a.ids.numpy()[:n], b.ids.numpy()[:n])
    assert np.array_equal(a.starts.numpy(), b.starts.numpy()) and np.array_equal(a.ends.numpy(), b.ends.numpy())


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
