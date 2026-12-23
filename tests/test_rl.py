"""The RL interface: velocity and skill-parameter actions, reproducible rollouts, forks from a mid-episode checkpoint,
vectorized and PettingZoo-style environments, numpy and (if installed) torch backends."""
import numpy as np
import pytest

from murmind import AgentSpec, Skill, World, WorldConfig
from murmind.rl import ParallelSwarmEnv, SwarmEnv, VecSwarmEnv
from murmind.sensors import Lidar, Neighbors

N = 120


def build(seed=0):
    rng = np.random.default_rng(seed)
    w = World(WorldConfig(half_size=12, seed=seed, device="cpu"), AgentSpec(pos=rng.uniform(-11, 11, (N, 2))))
    w.set_skill(slice(None), Skill.FLOCK)
    w.add_sensor(Neighbors())
    w.add_sensor(Lidar(n_beams=8, max_range=4.0))
    return w


def reward(w, ids):
    return w.sensors["neighbors"].read("count")[ids] / 7.0


def to_np(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


BACKENDS = ["numpy", pytest.param("torch", marks=pytest.mark.skipif(
    __import__("importlib").util.find_spec("torch") is None, reason="torch not installed"))]


@pytest.mark.parametrize("backend", BACKENDS)
def test_velocity_actions_and_reproducible_rollouts(backend):
    env = SwarmEnv(build, agents=np.arange(40), obs=["sensor:neighbors.count", "sensor:lidar.ranges", "self:vel_body"],
                   action="velocity", reward=reward, horizon=8, decision_hz=5, backend=backend)
    obs = env.reset(seed=1)
    assert tuple(obs.shape) == (40, 1 + 8 + 2)
    for _ in range(8):
        obs, r, d, info = env.step(np.tile([[0.5, 0.2]], (40, 1)).astype(np.float32))
    assert bool(to_np(d).all()) and info["truncated"]
    assert np.isfinite(to_np(r)).all()

    def rollout(seed):
        env.reset(seed=seed)
        out = []
        for _ in range(5):
            env.step(np.tile([[0.4, 0.0]], (40, 1)).astype(np.float32))
            out.append(env.world.pos.numpy().copy())
        return np.stack(out)

    a, b, c = rollout(7), rollout(7), rollout(8)
    assert a.tobytes() == b.tobytes() and a.tobytes() != c.tobytes()


def test_fork_from_checkpoint():
    env = SwarmEnv(build, agents=np.arange(40), obs=["self:vel_body"], action="velocity", horizon=20)
    env.reset(seed=3)
    for _ in range(3):
        env.step(np.zeros((40, 2), np.float32))
    ck = env.checkpoint()
    outs = []
    for s in (11, 11, 12):
        env.reset(seed=s, from_=ck)
        for _ in range(3):
            env.step(np.zeros((40, 2), np.float32))
        outs.append(env.world.pos.numpy().copy())
    assert outs[0].tobytes() == outs[1].tobytes() and outs[0].tobytes() != outs[2].tobytes()


def test_skill_params_action():
    env = SwarmEnv(build, obs=["sensor:neighbors.count", "self:speed"], action="skill_params:flock:cohere,speed",
                   reward=reward, horizon=3)
    env.reset(0)
    o, *_ = env.step(np.tile([[1.0, 9.0]], (N, 1)))
    assert tuple(o.shape) == (N, 2)


def test_vec_and_parallel_envs():
    venv = VecSwarmEnv(lambda k: SwarmEnv(lambda: build(k), agents=np.arange(20), obs=["self:vel_body"], action="velocity",
                                          horizon=3), 3)
    venv.reset([0, 1, 2])
    o, r, d, i = venv.step(np.zeros((3, 20, 2), np.float32))
    assert tuple(o.shape) == (3, 20, 2) and tuple(r.shape)[:2] == (3, 20)
    pz = ParallelSwarmEnv(SwarmEnv(build, agents=np.arange(10), obs=["self:vel_body"], action="velocity", horizon=3))
    o, _ = pz.reset(seed=0)
    o, r, te, tr, _ = pz.step({k: np.array([0.3, 0.0]) for k in pz.agents})
    assert len(o) == 10 and o[next(iter(o))].shape == (2,)
