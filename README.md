# Murmind

<p align="center">
  <img src="assets/flocking.gif" width="32%" alt="flocking">
  <img src="assets/informed_flock.gif" width="32%" alt="informed flock">
  <img src="assets/warehouse.gif" width="32%" alt="warehouse">
</p>

*Left to right: 10,000 robots flocking at 17x real time on one GPU. Robots that know the goal (orange) lead the swarm there. News of a blocked aisle passes from robot to robot.*

**Large-scale agent-based simulator for embodied swarms with foundation-model-based controllers**

**[Website](https://swarm-agentic-general-infrastructure.github.io/Murmind-website/)** · **[Documentation](https://swarm-agentic-general-infrastructure.github.io/Murmind-website/docs/)**

> *To scale is to coordinate. Collective intelligence emerges from interaction.*

Murmind is the simulation platform for building intelligent robot swarms.

In Murmind, every robot is controlled by a foundation model. The model looks at what the robot senses around it and calls skills, such as following a neighbor, pushing an object or messaging a peer, and the skills carry out the motion. Coordination grows out of these local interactions, and this is how a swarm scales and how its intelligence emerges.

No swarm exists in a vacuum. In Murmind, the environment shapes what a swarm learns to do: put it in a different world, and different skills and behaviors emerge.

Build, train and test your swarm in one place, from a handful of robots to hundreds of thousands. On one A100 GPU, 10,000 flocking robots run at 17x real time and 200,000 at 5.7x.

## Open Source

Murmind is open source. We want it to be a shared platform for research on swarm robotics, collective behavior and embodied intelligence, and we welcome researchers to use it, build on it and help shape it.

Murmind is released under the [Apache License 2.0](LICENSE).

## Status

🚧 Early development.

## Citation

If you use Murmind in your research, please cite:

```bibtex
@software{murmind2026,
  title  = {Murmind: Large-scale agent-based simulator for embodied swarms with foundation-model-based controllers},
  author = {Zhang, Tianfu},
  year   = {2026},
  url    = {https://github.com/Swarm-Agentic-General-Infrastructure/Murmind}
}
```
