# Flocking

10,000 agents, each seeing only its 7 nearest neighbors and running the `flock` skill (align, cohere, separate). There is no global coordinator. Neighbors move together within seconds, and the whole swarm slowly lines up.

![flocking](figures/flocking.gif)

*The first 40 seconds of the run at 2x speed, rendered in Isaac Sim from the recording. Each agent is drawn as a Unitree Go2 robot dog. The clip opens close to one robot, then the camera pulls back over the whole swarm. The disc under each dog marks its group: dogs within 1.6 m of each other that head the same way (within 45 degrees) share a color, and dogs in groups of fewer than five are gray. The dogs start with random headings, form small groups within seconds, and the groups merge as they meet.*

## Run

```bash
python examples/flocking/flocking.py --n 10000 --seconds 300 --out flocking.jsonl
```

Useful flags: `--density` (agents per m², default 0.25), `--hetero` (mixed sensing ranges and speeds), `--record run.mrec` (record for replay), `--device cpu`.

## What you get

| Metric | Value at 300 s |
|---|---|
| Local order (alignment with own neighbors) | 0.999 |
| Global polarization | 0.29 |
| Speed | about 11x real time on one A100 40GB |

![flocking](figures/flocking.png)

Robot model in the render: Unitree Go2 (BSD-3-Clause), from MuJoCo Menagerie.
