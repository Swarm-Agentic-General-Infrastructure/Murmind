"""Reinforcement learning over one shared world: many learning agents in one simulation.

A SwarmEnv is a multi-agent environment on ONE world (not one copy per agent): every learning
agent acts in the same simulation and interacts with the others physically and through its
sensors. Observations are built per agent from its own state and its sensors only (locality);
rewards and termination may use global information (a centralized critic is allowed), since
they are never shown to the agents. Everything is batched: observations (n_agents, obs_dim),
actions (n_agents, act_dim), rewards and dones (n_agents,).

    env = SwarmEnv(build, agents=np.arange(200),
                   obs=["sensor:neighbors.range", "sensor:neighbors.count", "self:vel_body"],
                   action="skill_params:flock:align,cohere,separate,speed",
                   reward=lambda w, ids: ..., horizon=100, decision_hz=5)
    obs = env.reset(seed=0)
    obs, reward, done, info = env.step(policy(obs))

`build()` returns a fresh World (agents, sensors, skills set); the environment takes a checkpoint
of it once and every reset restores that checkpoint and reseeds it (murmind.checkpoint), which is
much faster than building the world again. `reset_fn(world, rng)` may randomize the start after
the restore. `reset(from_=checkpoint)` starts from any saved state instead, e.g. to evaluate
several policies from the same situation.

Observations, one entry per agent, concatenated in the order given:
    "sensor:<sensor>.<output>"   a sensor output (all its per-agent values), or "sensor:<sensor>.valid"
    "attr:<name>"                an agent attribute
    "self:vel_body"              own velocity in the body frame (forward, left)
    "self:speed", "self:status", "self:skill", "self:nbr_count"
    "self:heading", "self:pos", "self:vel"   own heading and self-localization (world frame)
    "neighbors:<k>", "objects:<k>:<range>", "field:<name>", "field_grad:<name>"
                                 local features computed in Warp (murmind.learned.Features): the k nearest
                                 neighbors or objects in the body frame, a field's value or gradient where
                                 the agent is
    "skill:<learned skill>"      exactly the observation of that learned skill's policy (the same Warp code
                                 its kernel runs); its "param:" features take `obs_params` (name -> value or
                                 per-agent values), default the declared defaults
    Features([...], params)      the same for a policy not registered yet (e.g. policy.features(params))
    callable(world, ids) -> (n_agents, k)    anything else (its locality is the caller's responsibility)

Actions:
    "velocity"                         (forward, left) [m/s] in the body frame, clipped to max_speed
    "skill_params:<skill>"             the parameters of a skill (all, in declaration order), clipped to
    "skill_params:<skill>:<p1>,<p2>"   their declared bounds (speeds to max_speed); the others keep the values
                                       set by `build`
    "skill_choice:<s1>,<s2>,..."       one integer per agent: which skill to run, among registered skills,
    Choices([...])                     presets, composites and learned skills (Choices also takes (name, args)).
                                       Arguments are the given ones or the declared defaults (neighbor and object
                                       handles cannot be chosen this way). A composite runs its steps one after
                                       another: at each decision the agent moves to the next step when the current
                                       one is DONE or its timeout with on_timeout "next" is up (the timeouts of
                                       nested composite steps are not applied). Choosing the same index again keeps
                                       the running skill or plan; another index starts it from its first step.

Spaces: `observation_space` and `action_space` (per agent) are gymnasium spaces when gymnasium is installed
(Box, or Discrete for skill choices); otherwise plain dicts {"type": "box", "shape", "low", "high", "dtype"} or
{"type": "discrete", "n"}. ParallelSwarmEnv offers them per agent as in PettingZoo (`observation_space(agent)`).

With PyTorch installed, `backend="torch"` returns CUDA tensors that share memory with the world
where possible (wp.to_torch, no host copies) and takes tensors as actions; otherwise numpy.
VecSwarmEnv runs K independent worlds side by side and stacks them, (K, n_agents, ...).
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import warp as wp

from murmind import skillkit
from murmind.skillkit import RUNNING, Composite, Param, Params, SkillContext, SkillError

_INF = float("inf")
_VELOCITY = None


def velocity_skill():
    """The skill behind action="velocity": drive with the velocity a policy sets, in the body frame."""
    global _VELOCITY
    if _VELOCITY is None:
        @skillkit.skill(name="rl_velocity", params={"forward": Param(-_INF, _INF, 0.0), "left": Param(-_INF, _INF, 0.0)},
                        tool=False, description="Drive with the velocity a learning policy sets (body frame).")
        def rl_velocity(i: int, ctx: SkillContext, p: Params):
            h = ctx.heading[i]
            return h * p.forward + wp.vec3(-h[1], h[0], 0.0) * p.left, RUNNING

        _VELOCITY = rl_velocity
    return _VELOCITY


def _box(low, high, shape):
    low = np.broadcast_to(np.asarray(low, np.float32), shape)
    high = np.broadcast_to(np.asarray(high, np.float32), shape)
    try:
        from gymnasium import spaces

        return spaces.Box(low, high, shape, np.float32)
    except ImportError:
        return {"type": "box", "shape": list(shape), "low": low.tolist(), "high": high.tolist(), "dtype": "float32"}


def _discrete(n: int):
    try:
        from gymnasium import spaces

        return spaces.Discrete(n)
    except ImportError:
        return {"type": "discrete", "n": int(n)}


class Choices:
    """The skills an agent chooses among (action "skill_choice"): names, or (name, args) with fixed arguments."""

    def __init__(self, choices: list):
        self.choices = [(c, {}) if isinstance(c, str) else (c[0], dict(c[1] or {})) for c in choices]
        if not self.choices:
            raise ValueError("Choices needs at least one skill")

    @property
    def names(self) -> list[str]:
        return [c[0] for c in self.choices]


class _Call:
    def __init__(self, skill, args, timeout=None, on_timeout="wake"):
        self.skill, self.args, self.timeout, self.on_timeout = skill, args, timeout, on_timeout


class _Bounds:
    def __init__(self, half_size, max_speed):
        self.half_size, self.max_speed = half_size, max_speed


def _row(name: str, args: dict, ctx) -> tuple[int, list[float]]:
    """Skill id and kernel parameters of a call with these arguments (defaults for the rest)."""
    spec = skillkit.get(name)
    unknown = set(args) - {k for k, p in spec.params.items() if p.model}
    if unknown:
        raise SkillError(f"'{name}' takes no argument {', '.join(sorted(unknown))}")
    out = []
    for k, p in spec.params.items():
        if p.kind in ("neighbor", "object"):
            raise SkillError(f"'{name}': parameter '{k}' is a {p.kind} handle, which a fixed choice cannot give")
        v = args[k] if (p.model and k in args) else p.default
        if v is None:
            raise SkillError(f"'{name}' needs the argument '{k}'")
        v = float(skillkit._resolve(v, ctx))
        if p.kind == "speed":
            v = min(v, ctx.max_speed)
        elif p.kind == "int":
            v = float(round(v))
        out.append(v)
    return spec.runs.id, out


class _Numpy:
    name = "numpy"

    def __init__(self, device):
        pass

    def array(self, a: wp.array):
        return a.numpy()

    def index(self, ids):
        return np.asarray(ids)

    def float(self, x):
        return np.asarray(x, np.float32)

    def cat(self, xs):
        return np.concatenate(xs, 1)

    def stack(self, xs):
        return np.stack(xs)

    def zeros(self, n, dtype=bool):
        return np.zeros(n, dtype)

    def clip(self, x, lo, hi):
        return np.clip(x, lo, hi)

    def sync(self):
        pass


class _Torch:
    name = "torch"

    def __init__(self, device):
        from murmind._optional import need

        torch = need("torch", "rl", "torch tensors in murmind.rl")

        self.t = torch
        self.device = torch.device(wp.device_to_torch(device))

    def array(self, a: wp.array):
        return wp.to_torch(a)

    def index(self, ids):
        return self.t.as_tensor(np.asarray(ids), device=self.device, dtype=self.t.long)

    def float(self, x):
        return self.t.as_tensor(x, device=self.device).float()

    def cat(self, xs):
        return self.t.cat(xs, 1)

    def stack(self, xs):
        return self.t.stack(xs)

    def zeros(self, n, dtype=bool):
        return self.t.zeros(n, dtype=self.t.bool if dtype is bool else self.t.float32, device=self.device)

    def clip(self, x, lo, hi):
        return self.t.clamp(x, self.float(lo), self.float(hi))

    def sync(self):
        self.t.cuda.synchronize(self.device) if self.device.type == "cuda" else None


class SwarmEnv:
    def __init__(self, build: Callable, agents=None, obs: list | None = None, action: str = "velocity",
                 reward: Callable | None = None, done: Callable | None = None, horizon: int = 100,
                 decision_hz: float | None = None, max_speed: float = 1.0, reset_fn: Callable | None = None,
                 backend: str = "auto", warmup: int | None = None):
        self.world = w = build() if callable(build) else build
        self.ids_np = np.arange(w.n) if agents is None else np.asarray(agents)
        self.n_agents = len(self.ids_np)
        if backend == "auto":
            try:
                import torch  # noqa: F401

                backend = "torch" if wp.get_device(w.cfg.device).is_cuda else "numpy"
            except ImportError:
                backend = "numpy"
        self.xp = _Torch(w.cfg.device) if backend == "torch" else _Numpy(w.cfg.device)
        self.ids = self.xp.index(self.ids_np)
        self.obs_spec = list(obs or ["self:vel_body"])
        self.obs_params: dict = {}  # values of "param:" features of "skill:<learned>" observations
        self._local: dict = {}  # Warp-computed features, key -> murmind.learned.Features
        self.reward_fn, self.done_fn, self.reset_fn = reward, done, reset_fn
        self.horizon, self.max_speed = horizon, max_speed
        k = w.ticks_per_skill
        hz = decision_hz or w.cfg.skill_hz
        self.ticks = max(k, int(round(w.cfg.physics_hz / hz / k)) * k)  # whole skill periods (CUDA graphs)
        self.warmup = k if warmup is None else warmup
        self.choices = None
        self._action(action)
        self._start = w.snapshot()  # every reset restores this
        self.t = 0
        self.episode = 0
        self.obs_dim = None

    # ---- actions --------------------------------------------------------------------------
    def _action(self, action) -> None:
        w = self.world
        if isinstance(action, Choices) or (isinstance(action, str) and action.startswith("skill_choice:")):
            self._choices(action if isinstance(action, Choices) else Choices(action.split(":", 1)[1].split(",")))
            return
        if action == "velocity":
            spec = velocity_skill()
            w.set_skill(self.ids_np, spec, {"forward": 0.0, "left": 0.0})
            self.cols, self.lo, self.hi = [0, 1], np.full(2, -self.max_speed), np.full(2, self.max_speed)
            self._clip_norm = True
        elif action.startswith("skill_params:"):
            _, name, *rest = action.split(":")
            spec = skillkit.get(name).runs
            names = rest[0].split(",") if rest else list(spec.params)
            keys = list(spec.params)
            unknown = set(names) - set(keys)
            if unknown:
                raise ValueError(f"skill {spec.name} has no parameter {sorted(unknown)}")
            sk = w.skill.numpy()[self.ids_np]
            if not np.all(sk == spec.id):  # agents that do not run it yet start with its defaults
                w.set_skill(self.ids_np[sk != spec.id], spec)
            self.cols = [keys.index(k) for k in names]
            num = lambda v, d: v if isinstance(v, (int, float)) else d  # noqa: E731  (bounds that depend on the agent: none)
            self.lo = np.array([num(spec.params[k].low, -_INF) for k in names], np.float32)
            self.hi = np.array([min(num(spec.params[k].high, _INF), self.max_speed if spec.params[k].kind == "speed" else _INF)
                                for k in names], np.float32)
            self._clip_norm = False
        else:
            raise ValueError(f"unknown action {action!r}; use 'velocity' or 'skill_params:<skill>[:<p1>,<p2>]'")
        self.act_dim = len(self.cols)
        self.action = action

    def _choices(self, ch: Choices) -> None:
        """Each choice expanded to its steps: [(skill id, parameters, timeout, on_timeout)]."""
        ctx = _Bounds(self.world.cfg.half_size, self.max_speed)
        self.plans = []
        for name, args in ch.choices:
            spec = skillkit.get(name)
            calls = skillkit.expand_calls([_Call(name, args)], _Call) if isinstance(spec, Composite) else [_Call(name, args)]
            self.plans.append([(*_row(c.skill, c.args, ctx), c.timeout, c.on_timeout) for c in calls])
        self.choices = ch
        n = self.n_agents
        self.choice = np.full(n, -1, int)  # per agent: the running choice, its step and when that step started
        self.stage = np.zeros(n, int)
        self.since = np.zeros(n)
        self.cols, self.lo, self.hi = [0], np.zeros(1, np.float32), np.full(1, len(self.plans) - 1, np.float32)
        self._clip_norm = False
        self.act_dim = 1
        self.action = "skill_choice:" + ",".join(ch.names)

    def _apply_choices(self, actions) -> None:
        w = self.world
        a = actions.detach().cpu().numpy() if hasattr(actions, "detach") else np.asarray(actions)
        a = a.reshape(self.n_agents).astype(int)
        if a.min() < 0 or a.max() >= len(self.plans):
            raise ValueError(f"skill choices are 0..{len(self.plans) - 1}")
        status = w.status.numpy()[self.ids_np]
        go = []
        for k in range(self.n_agents):
            if a[k] != self.choice[k]:
                self.choice[k], self.stage[k], self.since[k] = a[k], 0, w.time
                go.append(k)
                continue
            plan, st = self.plans[a[k]], self.stage[k]
            if st + 1 >= len(plan):
                continue
            t = plan[st][2]
            if status[k] == int(skillkit.Status.DONE) or (t is not None and plan[st][3] == "next" and w.time - self.since[k] >= t):
                self.stage[k], self.since[k] = st + 1, w.time
                go.append(k)
        if go:
            go = np.asarray(go)
            steps = [self.plans[self.choice[k]][self.stage[k]] for k in go]
            width = max(1, max(len(s[1]) for s in steps))
            rows = np.zeros((len(go), width), np.float32)
            for r, s in enumerate(steps):
                rows[r, : len(s[1])] = s[1]
            w.set_skills(self.ids_np[go], np.array([s[0] for s in steps], np.int32), rows)

    def _apply(self, actions) -> None:
        w, xp = self.world, self.xp
        if self.choices is not None:
            self._apply_choices(actions)
            return
        a = xp.clip(xp.float(actions).reshape(self.n_agents, self.act_dim), self.lo, self.hi)
        if self._clip_norm:  # speed limit of the body
            s = self.max_speed / (((a * a).sum(1, keepdims=True) if xp.name == "numpy" else (a * a).sum(1, keepdim=True)) ** 0.5 + 1e-9)
            a = a * (np.minimum(s, 1.0) if xp.name == "numpy" else s.clamp(max=1.0))
        if xp.name == "torch":
            p = wp.to_torch(w.params)
            p[self.ids[:, None], xp.index(self.cols)[None, :]] = a
            xp.sync()
        else:
            p = w.params.numpy()
            p[np.ix_(self.ids_np, self.cols)] = a
            w.params.assign(p)

    # ---- observations ---------------------------------------------------------------------
    def _read(self, key):
        w, xp, ids = self.world, self.xp, self.ids
        if hasattr(key, "bind") and hasattr(key, "read"):  # a murmind.learned.Features
            return xp.float(self._features(key)).reshape(self.n_agents, -1)
        if callable(key):
            return xp.float(key(w, self.ids_np)).reshape(self.n_agents, -1)
        kind, _, name = key.partition(":")
        if kind == "sensor":
            s, _, out = name.partition(".")
            sensor = w.sensors[s]
            arr = sensor.valid if out == "valid" else sensor.outputs[out]
            return xp.float(xp.array(arr)[ids]).reshape(self.n_agents, -1)
        if kind == "attr":
            return xp.float(xp.array(w.attr[name])[ids]).reshape(self.n_agents, -1)
        if kind in ("neighbors", "objects", "field", "field_grad", "skill"):
            return xp.float(self._features(key)).reshape(self.n_agents, -1)
        if kind == "self":
            if name in ("vel_body", "speed"):
                v, h = xp.array(w.vel)[ids], xp.array(w.heading)[ids]
                fwd = v[:, 0] * h[:, 0] + v[:, 1] * h[:, 1]
                left = -v[:, 0] * h[:, 1] + v[:, 1] * h[:, 0]
                x = xp.stack([fwd, left]).T if name == "vel_body" else (v[:, :2] ** 2).sum(1)[:, None] ** 0.5
                return xp.float(x)
            arr = {"heading": w.heading, "pos": w.pos, "vel": w.vel, "status": w.status, "skill": w.skill,
                   "nbr_count": w.nbr_count}.get(name)
            if arr is not None:
                x = xp.array(arr)[ids]
                return xp.float(x[:, :2] if name in ("heading", "pos", "vel") else x).reshape(self.n_agents, -1)
        raise ValueError(f"unknown observation {key!r}")

    def _features(self, key: str) -> np.ndarray:
        from murmind import learned

        f = key if not isinstance(key, str) else self._local.get(key)
        if f is None:
            kind, _, name = key.partition(":")
            if kind == "skill":
                spec = skillkit.get(name)
                if getattr(spec, "learned", None) is None:
                    raise ValueError(f"{key!r}: '{name}' is not a learned skill")
                f = spec.learned.policy.features(spec.params)
            else:
                f = learned.Features([key])
            self._local[key] = f = f.bind(self.world)
        f.bind(self.world)
        pv = None
        if f.params:
            pv = np.stack([np.broadcast_to(np.asarray(self.obs_params.get(k, skillkit._default(p)), np.float32),
                                           (self.n_agents,)) for k, p in f.params.items()], 1)
        return f.read(self.world, self.ids_np, pv)

    # ---- spaces ---------------------------------------------------------------------------------
    @property
    def observation_space(self):
        """Per agent: a Box of obs_dim (gymnasium when installed, else a plain dict)."""
        dim = self.obs_dim if self.obs_dim is not None else int(self.observe().shape[1])
        return _box(-np.inf, np.inf, (dim,))

    @property
    def action_space(self):
        """Per agent: Discrete(number of choices) for skill choices, else a Box within the action bounds."""
        if self.choices is not None:
            return _discrete(len(self.plans))
        return _box(self.lo, self.hi, (self.act_dim,))

    def observe(self):
        """The observations of the learning agents, (n_agents, obs_dim)."""
        self.world.sync()
        x = self.xp.cat([self._read(k) for k in self.obs_spec])
        self.obs_dim = x.shape[1]
        return x

    # ---- episode --------------------------------------------------------------------------
    def reset(self, seed: int | None = None, from_=None):
        """Start an episode: restore the initial state (or `from_`, a checkpoint), reseed, warm up."""
        w = self.world
        seed = self.episode if seed is None else seed
        w.restore(self._start if from_ is None else from_, seed=seed)
        if self.reset_fn is not None:
            self.reset_fn(w, np.random.default_rng(seed))
        if self.choices is not None:
            self.choice[:], self.stage[:], self.since[:] = -1, 0, 0.0
        if self.warmup:
            w.step(self.warmup)  # first sensing pass, so observations are filled
        self.t = 0
        self.episode += 1
        return self.observe()

    def step(self, actions):
        """Apply actions, advance one decision period; returns (obs, reward, done, info), per agent."""
        w, xp = self.world, self.xp
        self._apply(actions)
        w.step(self.ticks)
        self.t += 1
        obs = self.observe()
        r = self.reward_fn(w, self.ids_np) if self.reward_fn is not None else np.zeros(self.n_agents, np.float32)
        r = xp.float(r).reshape(self.n_agents)
        alive = w.alive.numpy()[self.ids_np].astype(bool)
        term = ~alive
        if self.done_fn is not None:
            term = term | np.broadcast_to(np.asarray(self.done_fn(w, self.ids_np), bool), (self.n_agents,))
        truncated = self.t >= self.horizon
        done = term | truncated
        info = {"t": self.t, "time": w.time, "truncated": truncated, "alive": alive}
        return obs, r, (xp.float(done) > 0.5 if xp.name == "torch" else done), info

    def checkpoint(self) -> bytes:
        """The current state, to reset to later with reset(from_=...)."""
        return self.world.snapshot()


class VecSwarmEnv:
    """K independent worlds, each a SwarmEnv built by `make_env(k)`; arrays are stacked, (K, n_agents, ...)."""

    def __init__(self, make_env: Callable[[int], SwarmEnv], k: int):
        self.envs = [make_env(i) for i in range(k)]
        self.xp = self.envs[0].xp

    def reset(self, seeds=None):
        seeds = seeds if seeds is not None else [None] * len(self.envs)
        return self.xp.stack([e.reset(s) for e, s in zip(self.envs, seeds)])

    def step(self, actions):
        out = [e.step(a) for e, a in zip(self.envs, actions)]
        obs, rew, done, info = zip(*out)
        return self.xp.stack(obs), self.xp.stack(rew), self.xp.stack(done), list(info)


class ParallelSwarmEnv:
    """PettingZoo-parallel-style view of a SwarmEnv: dicts keyed by agent name ("agent_<id>")."""

    def __init__(self, env: SwarmEnv):
        self.env = env
        self.possible_agents = [f"agent_{i}" for i in env.ids_np]
        self.agents = list(self.possible_agents)

    def observation_space(self, agent=None):
        return self.env.observation_space

    def action_space(self, agent=None):
        return self.env.action_space

    @property
    def observation_spaces(self) -> dict:
        return {a: self.env.observation_space for a in self.possible_agents}

    @property
    def action_spaces(self) -> dict:
        return {a: self.env.action_space for a in self.possible_agents}

    def _split(self, x):
        x = x.cpu().numpy() if hasattr(x, "cpu") else np.asarray(x)
        return {a: x[k] for k, a in enumerate(self.possible_agents) if a in self.agents}

    def reset(self, seed=None, options=None):
        self.agents = list(self.possible_agents)
        obs = self._split(self.env.reset(seed))
        return obs, {a: {} for a in obs}

    def step(self, actions: dict):
        e = self.env
        if e.choices is not None:  # an agent without an action keeps its choice
            a = np.array([int(np.asarray(actions[k]).reshape(-1)[0]) if k in actions else max(int(e.choice[j]), 0)
                          for j, k in enumerate(self.possible_agents)])
        else:
            a = np.stack([np.asarray(actions.get(k, np.zeros(e.act_dim)), np.float32) for k in self.possible_agents])
        obs, rew, done, info = self.env.step(a)
        o, r, d = self._split(obs), self._split(rew), self._split(done)
        trunc = {k: bool(info["truncated"]) for k in o}
        term = {k: bool(d[k]) and not info["truncated"] for k in o}
        self.agents = [k for k in self.agents if not (term[k] or trunc[k])]
        return o, r, term, trunc, {k: {} for k in o}
