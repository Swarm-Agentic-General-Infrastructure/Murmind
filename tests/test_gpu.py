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
