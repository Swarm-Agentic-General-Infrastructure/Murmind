"""Central-place collective foraging: robots leave a central nest, find seeds, carry them home.

Inspired by harvester ant colonies, with robot-realistic means only: no pheromone or other
field written into the environment. Robots see seeds within `sense_range`, know the way home by
path integration (murmind.sensors.home, with `odometry_drift` and a nest beacon that resets it),
and talk only to robots within `comm_range` (a range-and-bearing radio, murmind.sensors.rab, or
the text channel for model controllers). Congestion comes from the ordinary collisions.

Scene: a square arena of half side `half_size`; the nest is a disc at the center (radius
`nest_radius`, default from the swarm size) where every robot starts. `seeds` objects are
placed either by `distribution`, one of Hecker and Moses' (2015) "random", "clustered" (`clusters`
dense piles) and "power_law" (murmind.placement.distribution), or, when it is empty, by the
continuous knob `clustering` (0 uniform, 1 all in `clusters` Gaussian piles, murmind.placement.scatter),
and kept out of the nest. The default arena (50 m square) keeps seeds within about 25 m of the
nest, the range of harvester ant foragers (Pogonomyrmex barbatus forage up to about 20 m out). A share `heavy_fraction` of them are heavy: they need `carriers`
robots pulling together. A seed is delivered when it lies in the nest and nobody holds it; it is
then removed (murmind.regions).

The controller is chosen by name (`controller`) from CONTROLLERS, the kind "foraging_controller" of
murmind.registry. Baselines are not part of the simulator; examples/foraging/rules.py registers "random"
(random-walk foragers) and "fidelity" (site fidelity plus recruitment by local message):

    PYTHONPATH=examples/foraging python -m murmind.bench run foraging --plugin rules --set controller=fidelity

Measured: deliveries over time, deliveries per minute (also per robot), time until half of the
seeds are home, the share of robots carrying, and messages sent.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from murmind import registry
from murmind.bench.core import Episode, Task, register

# name -> factory(scene, params, seed) -> decide() (called every decide_every): kind "foraging_controller" of murmind.registry
CONTROLLERS = registry.view("foraging_controller")


def register_controller(name: str, factory: Callable | None = None):
    """Register a foraging controller factory: factory(scene: ForagingScene, params: dict, seed: int) -> callable.
    A factory of the same name is replaced. Third-party packages may also register them through the entry point
    group "murmind.plugins" (murmind.registry)."""
    if factory is None:
        return lambda f: register_controller(name, f)
    registry.register("foraging_controller", name, factory, replace=True)
    return factory


@dataclass
class ForagingScene:
    """What a controller may use. Observer-side fields (seed positions, true poses) are for measuring only."""

    world: object
    regions: object  # murmind.regions.Regions with the region "nest"
    home: object  # HomeVector sensor ("home")
    objects: object  # ObjectSensor ("objects")
    radio: object  # RangeBearing ("rab"), range = comm_range
    nest_radius: float
    params: dict
    seed_ids: np.ndarray = field(default_factory=lambda: np.zeros(0, int))
    heavy_ids: np.ndarray = field(default_factory=lambda: np.zeros(0, int))
    messages: int = 0  # controllers count what they send


def start_positions(n: int, spacing: float = 0.8, center=(0.0, 0.0)) -> np.ndarray:
    """n positions packed in a disc (sunflower spiral), about `spacing` apart (murmind.placement.sunflower)."""
    from murmind.placement import sunflower

    return sunflower(n, spacing, center)


def build_scene(p: dict, seed: int, device: str) -> ForagingScene:
    """The world with robots packed in the nest, then furnish()."""
    from murmind import AgentSpec, World, WorldConfig
    from murmind import foraging  # noqa: F401  (the skills first: World.params is as wide as the widest skill)

    n, half = int(p["n"]), float(p["half_size"])
    pos = start_positions(n)
    r0 = float(np.hypot(*pos.T).max()) + 0.3 if n else 1.0
    nest_r = float(p["nest_radius"]) or max(2.0, r0)
    world = World(WorldConfig(half_size=half, seed=seed, device=device, cuda_graph=p.get("cuda_graph", True)),
                  AgentSpec(pos=pos, radius=0.15, mass=1.0, k_nearest=7,
                            sense_radius=max(float(p["sense_range"]), min(float(p["comm_range"]), 5.0))))
    return furnish(world, p, seed, nest_r)


def furnish(world, p: dict, seed: int, nest_r: float) -> ForagingScene:
    """Seeds, the nest region and the robots' sensors (home vector, object sensor, radio) for parameters p."""
    from murmind import foraging  # noqa: F401  (registers the foraging skills)
    from murmind.objects import ObjectConfig
    from murmind.placement import distribution, scatter
    from murmind.regions import Region, Regions
    from murmind.sensors import HomeVector, RangeBearing
    from murmind.sensors.objects import ObjectSensor

    half = world.cfg.half_size
    # seeds: light ones one robot carries; heavy ones need `carriers` robots (see murmind.bench.transport)
    m = int(p["seeds"])
    r_light, r_heavy = float(p["seed_radius"]), float(p["heavy_radius"])
    place = dict(seed=seed * 7919 + 1, keep_out=((0.0, 0.0), nest_r + 1.0), margin=0.6, min_dist=2.0 * r_light + 0.02)
    if p["distribution"]:
        xy = distribution(p["distribution"], m, half, clusters=int(p["clusters"]), **place)
    else:
        xy = scatter(m, half, float(p["clustering"]), int(p["clusters"]), p["spread"] or None, **place)
    rng = np.random.default_rng(seed * 7919 + 2)
    heavy = np.zeros(m, bool)
    heavy[rng.permutation(m)[: int(round(float(p["heavy_fraction"]) * m))]] = True
    f_agent = 1.0 * world.cfg.k_drive * float(p["speed"])
    mu_heavy = (float(p["carriers"]) - 0.5) * f_agent / (float(p["heavy_mass"]) * 9.81)
    ids = world.add_objects(xy, radius=np.where(heavy, r_heavy, r_light), mass=np.where(heavy, p["heavy_mass"], p["seed_mass"]),
                            friction=np.where(heavy, mu_heavy, p["seed_friction"]), damping=1.0, type_id=heavy.astype(np.int32),
                            config=ObjectConfig(capacity=max(m, 1)))
    regions = world.use(Regions([Region("nest", (0.0, 0.0), nest_r, deliver="remove", released=True)]))
    home = world.add_sensor(HomeVector((0.0, 0.0), drift=float(p["odometry_drift"]), beacon_range=nest_r,
                                       home_radius=nest_r))
    objs = world.add_sensor(ObjectSensor(k=8, max_range=float(p["sense_range"]), rate_hz=float(p["sensor_hz"])))
    radio = world.add_sensor(RangeBearing(dim=4, k=4, max_range=float(p["comm_range"]), rate_hz=float(p["sensor_hz"])))
    return ForagingScene(world, regions, home, objs, radio, nest_r, p, ids, ids[heavy])


class Foraging(Task):
    name = "foraging"
    description = ("Central-place foraging: robots start in a central nest, find seeds (uniform to clustered, some heavy) "
                   "with local sensing, carry them home by path integration and talk only within comm_range. "
                   "Controllers by name (examples/foraging/rules.py: random, fidelity). Measures deliveries per minute, "
                   "per robot, time to collect half the seeds, carrying share and messages.")
    defaults = dict(controller="random", n=100, seeds=400, distribution="", clustering=0.0, clusters=4, spread=0.0, heavy_fraction=0.0,
                    carriers=3, comm_range=3.0, half_size=25.0, nest_radius=0.0, sense_range=1.0, odometry_drift=0.0,
                    speed=0.5, seed_radius=0.1, seed_mass=2.0, seed_friction=0.08, heavy_radius=0.25, heavy_mass=4.0, sensor_hz=5.0,
                    decide_every=0.5, seconds=600.0)

    def build(self, p, seed, device):
        if p["controller"] not in CONTROLLERS:
            raise KeyError(f"no foraging controller {p['controller']!r}; registered: {sorted(CONTROLLERS)}. The baselines "
                           "live in examples/foraging/rules.py: PYTHONPATH=examples/foraging python -m murmind.bench run "
                           "foraging --plugin rules")
        scene = build_scene(p, seed, device)
        world = scene.world
        decide = CONTROLLERS[p["controller"]](scene, p, seed)
        tps = world.ticks_per_skill
        every = max(1, int(round(p["decide_every"] * world.cfg.physics_hz / tps))) * tps

        def step(dt):
            end = world.tick + int(round(dt * world.cfg.physics_hz))
            while world.tick < end:
                if world.tick % every == 0:
                    decide()
                world.step(min(every - world.tick % every, end - world.tick))

        def sample():
            return {"delivered": scene.regions.delivered("nest"),
                    "carrying": float(np.mean(world.objects.held.numpy() >= 0)), "messages": scene.messages}

        def summarize(series):
            t = max(series[-1]["t"], 1e-9)
            got = series[-1]["delivered"]
            log = scene.regions.log()
            half_n = int(np.ceil(0.5 * len(scene.seed_ids)))
            return {"delivered": got, "delivered_fraction": got / max(len(scene.seed_ids), 1),
                    "delivered_per_min": 60.0 * got / t, "per_robot_per_min": 60.0 * got / t / max(world.n, 1),
                    "time_to_50": log[half_n - 1]["time"] if len(log) >= half_n > 0 else None,
                    "heavy_delivered": sum(1 for e in log if e["type"] == 1),
                    "carrying": float(np.mean([r["carrying"] for r in series])), "messages": scene.messages}

        return Episode(world, p["seconds"], sample, summarize, step=step,
                       info={"scene": {"generator": "foraging", "half_size": p["half_size"], "nest_radius": scene.nest_radius,
                                       "seeds": len(scene.seed_ids), "heavy": len(scene.heavy_ids)}})


register(Foraging())
