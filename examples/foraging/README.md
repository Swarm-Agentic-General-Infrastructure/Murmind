# Central-place collective foraging

Robots start in a nest at the center of the arena, look for seeds, carry them home and drop them
in the nest. The setting follows harvester ant colonies, with only what real robots have: no
pheromone or other marks in the environment, local sensing (seeds within `sense_range`), the way
home by path integration (`odometry_drift`, reset by a nest beacon), and messages only to robots
within `comm_range`. Some seeds can be heavy and need several robots to carry them.

The scene, the metrics and the mechanisms are in the simulator (`murmind.bench.foraging`,
`murmind.regions`, `murmind.placement`, `murmind.foraging`, `murmind.sensors.home`). The controllers
are in `rules.py`:

- `random`: random-walk foragers (Levy-walk search, pick up, carry home, drop).
- `fidelity`: site fidelity and recruitment by local message. A robot goes back to where it found a
  seed if it saw more there, and at the nest it tells robots within radio range.
- `model`: the same behaviour as a mock language model behind `murmind.cognition` (no GPU model
  needed). It is woken by skill events, by a seed coming into sight, by messages and by deliveries.

## Usage

```
python examples/foraging/foraging.py --controllers random fidelity --distribution random power_law clustered --seeds 3
python examples/foraging/foraging.py --controllers random fidelity --clustering 0 0.5 1 --n 50 100 200
python examples/foraging/foraging.py --controllers model --n 100 --seconds 300
python examples/foraging/foraging.py --set comm_range=10 heavy_fraction=0.2 carriers=2 --record foraging.mrec
```

The same task as a scenario file (`examples/scenarios/foraging.yaml`: seeds, nest, sensors and metrics declared, the controllers of `rules.py` in a hook):

```
murmind run examples/scenarios/foraging.yaml --set vars.controller=fidelity vars.distribution=clustered --out runs/foraging
```

The same task from the benchmark runner:

```
PYTHONPATH=examples/foraging python -m murmind.bench run foraging --plugin rules \
    --set controller=fidelity distribution=clustered --grid n=50,100,200 --seeds 3 --out foraging.jsonl
```

Parameters (see `murmind/bench/foraging.py`): `n`, `seeds`, `distribution` (random, clustered,
power_law) or `clustering` (0 to 1), `clusters`, `heavy_fraction`, `carriers`, `comm_range`,
`half_size`, `nest_radius`, `sense_range`, `odometry_drift`, `speed`, `seconds`.

Metrics: `delivered`, `delivered_per_min`, `per_robot_per_min`, `time_to_50` (seconds until half
of the seeds are home), `carrying` (share of robots holding a seed), `messages`.
