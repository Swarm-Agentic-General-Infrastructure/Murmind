"""Sensor framework: per-agent readings computed on the GPU inside the world's step loop.

A sensor declares its outputs (name -> dtype and per-agent shape), a rate, a noise model and a
dropout probability, and is mounted on a subset of agents:

    lidar = world.add_sensor(Lidar(n_beams=32, max_range=8.0), agents=ids)   # or types=[1]
    world.step(500)
    lidar.read("ranges")                     # numpy (N, 32); rows of other agents stay zero
    world.sensors["lidar"].outputs["ranges"]  # the same data as a wp.array2d on the device

Every output is an array with one row per agent of the world (shape (N, *shape)), so a Warp
kernel indexes it with the agent id. Each sensor also has `valid` (N,) int: 1 where the last
update succeeded, 0 where the agent carries no sensor, is dead, or the update dropped out (the
other outputs then keep their previous values). A skill or any other kernel binds outputs by
name and receives them as ordinary arguments:

    @wp.kernel
    def my_skill(ranges: wp.array2d(dtype=float), valid: wp.array(dtype=int), ...):
        i = wp.tid()
        if valid[i] != 0:
            d_front = ranges[i, 0]

    s = world.sensors["lidar"]
    wp.launch(my_skill, dim=world.n, inputs=[s.outputs["ranges"], s.valid, ...])

Sensors run as kernel launches on the world's operation lists, so they are captured in the
CUDA graph of a skill period. Sense-stage sensors run at the start of a skill period, after the
neighbor search and before the skills (skills see this period's readings); their rate is a
whole fraction of skill_hz. Physics-stage sensors (contact) run after each physics tick; their
rate is a whole fraction of physics_hz. Each sensor counts its own updates on the device, and
its noise comes from a random stream seeded by the world seed, the sensor name and that count,
so runs are reproducible and identical with and without CUDA graphs.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass

import numpy as np
import warp as wp

from murmind.devio import fetch


@dataclass
class GaussianNoise:
    """Additive Gaussian noise with standard deviation `std + rel * |value|`."""

    std: float = 0.0
    rel: float = 0.0


@wp.func
def sensor_start(i: int, count: wp.array(dtype=int), every: int, mounted: wp.array(dtype=int),
                 alive: wp.array(dtype=int), seed: int, dropout: float, valid: wp.array(dtype=int)):
    """1 if agent i takes a reading now: the sensor is due, mounted, the agent alive and no dropout."""
    if count[0] % every != 0 or mounted[i] == 0:
        return 0
    if alive[i] == 0:
        valid[i] = 0
        return 0
    if dropout > 0.0:
        r = wp.rand_init(seed + count[0], i + 0x40000000)
        if wp.randf(r) < dropout:
            valid[i] = 0
            return 0
    valid[i] = 1
    return 1


@wp.func
def noisy(v: float, std: float, rel: float, z: float):
    """v plus noise of std `std + rel * |v|`, given a standard normal draw z (drawn by the caller,
    since a Warp function receives the random state by value)."""
    return v + (std + rel * wp.abs(v)) * z


@wp.kernel
def advance_count(count: wp.array(dtype=int)):
    count[0] = count[0] + 1


_DTYPES = {float: wp.float32, int: wp.int32, np.float32: wp.float32, np.int32: wp.int32}


class Sensor:
    """Base class. Subclasses set `stage`, implement `declare` (output spec) and `ops` (kernel launches).

    `ops(world)` returns launches of the form (kernel, dim, inputs); every kernel receives
    `self.args()` (update counter, period, mount mask, alive, seed, dropout, valid) and starts with
    `sensor_start(...)`. The base class appends the counter advance.
    """

    stage = "sense"  # "sense": once per skill period before the skills; "physics": after every physics tick

    def __init__(self, name: str, rate_hz: float | None = None, noise: GaussianNoise | None = None, dropout: float = 0.0):
        self.name = name
        self.rate_hz = rate_hz
        self.noise = noise or GaussianNoise()
        self.dropout = float(dropout)
        self.world = None
        self.spec: dict[str, tuple] = {}
        self.outputs: dict[str, wp.array] = {}
        self._cache: dict[str, tuple[int, np.ndarray]] = {}

    # ---- subclass interface ---------------------------------------------------------------
    def declare(self, world) -> dict[str, tuple]:
        """Outputs: name -> (dtype, per-agent shape tuple)."""
        raise NotImplementedError

    def setup(self, world) -> None:
        """Allocate state beyond the declared outputs."""

    def ops(self, world) -> list:
        raise NotImplementedError

    def reset(self, ids: np.ndarray) -> None:
        """Agents (re)spawned: clear their per-agent state."""

    # ---- framework ------------------------------------------------------------------------
    def attach(self, world, mask: np.ndarray) -> None:
        assert self.world is None, f"sensor {self.name!r} is already attached"
        c = world.cfg
        self.world, self.n, self.device = world, world.n, c.device
        base_hz = c.physics_hz if self.stage == "physics" else c.skill_hz
        self.every = max(1, round(base_hz / self.rate_hz)) if self.rate_hz else 1
        self.rate = base_hz / self.every
        self.dt = self.every / base_hz  # seconds between updates
        self.reseed(c.seed)
        self.count = wp.zeros(1, dtype=int, device=self.device)
        self.mounted = wp.array(mask.astype(np.int32), dtype=int, device=self.device)
        self.valid = wp.zeros(self.n, dtype=int, device=self.device)
        self.spec = self.declare(world)
        for k, (dt, shape) in self.spec.items():
            self.outputs[k] = wp.zeros((self.n, *shape), dtype=_DTYPES.get(dt, dt), device=self.device)
        self.setup(world)

    def reseed(self, seed: int) -> None:
        """The noise stream of this sensor under world seed `seed`."""
        self.seed = (seed * 1_000_003 + zlib.crc32(self.name.encode()) * 7919) % (1 << 30)

    def args(self) -> list:
        return [self.count, self.every, self.mounted, self.world.alive, self.seed, self.dropout, self.valid]

    def stage_ops(self, world, stage: str) -> list:
        if stage != self.stage:
            return []
        return self.ops(world) + [(advance_count, 1, [self.count])]

    def read(self, name: str) -> np.ndarray:
        """An output (or "valid") as numpy, copied once per world tick."""
        t = self.world.tick
        hit = self._cache.get(name)
        if hit is None or hit[0] != t:
            arr = self.valid if name == "valid" else self.outputs[name]
            hit = (t, fetch(arr)[0])
            self._cache[name] = hit
        return hit[1]

    def readings(self, i: int) -> dict:
        """All outputs of one agent (Python side, e.g. for an observation)."""
        return {k: self.read(k)[i] for k in (*self.outputs, "valid")}

    def record_fields(self, names=None, dtype=np.float16) -> dict:
        """`Recorder(..., extra=sensor.record_fields())` records these outputs as "<sensor>.<output>"."""
        names = names or list(self.outputs)
        return {f"{self.name}.{k}": ((lambda k=k: self.outputs[k].numpy()),
                                     dtype if self.spec[k][0] in (float, wp.float32) else np.int16) for k in names}

    @property
    def n_mounted(self) -> int:
        return int(self.mounted.numpy().sum())


class SensorLog:
    """Observer that keeps sensor outputs every `1/fps` simulated seconds (graph-compatible).

        log = SensorLog(world, {"lidar": ["ranges"], "contact": ["bumped"]}, fps=5, agents=ids)
        world.step(...)
        log.save("sensors.npz")   # arrays "<sensor>.<output>" shaped (frames, len(agents), ...), and "time"
    """

    def __init__(self, world, outputs: dict, fps: float = 5.0, agents=None):
        self.world, self.outputs = world, outputs
        self.agents = slice(None) if agents is None else np.asarray(agents)
        self.every = max(1, round(world.cfg.physics_hz / fps))
        self.frames: dict[str, list] = {f"{s}.{k}": [] for s, ks in outputs.items() for k in ks}
        self.time: list[float] = []
        world.attach(self)

    def on_tick(self, world) -> None:
        if world.tick % self.every == 0:
            for s, ks in self.outputs.items():
                for k in ks:
                    self.frames[f"{s}.{k}"].append(world.sensors[s].read(k)[self.agents].copy())
            self.time.append(world.time)

    def arrays(self) -> dict[str, np.ndarray]:
        return {**{k: np.stack(v) for k, v in self.frames.items()}, "time": np.asarray(self.time)}

    def save(self, path) -> None:
        np.savez_compressed(path, **self.arrays())
