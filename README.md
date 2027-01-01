# Murmind

<p align="center">
  <img src="https://raw.githubusercontent.com/Swarm-Agentic-General-Infrastructure/Murmind/main/assets/flocking.gif" width="32%" alt="flocking">
  <img src="https://raw.githubusercontent.com/Swarm-Agentic-General-Infrastructure/Murmind/main/assets/informed_flock.gif" width="32%" alt="informed flock">
  <img src="https://raw.githubusercontent.com/Swarm-Agentic-General-Infrastructure/Murmind/main/assets/warehouse.gif" width="32%" alt="warehouse">
</p>

*Left to right: 10,000 robots flocking at 17x real time on one GPU. Robots that know the goal (orange) lead the swarm there. News of a blocked aisle passes from robot to robot.*

**Large-scale agent-based simulator for embodied swarms with foundation-model-based controllers**

**[Website](https://swarm-agentic-general-infrastructure.github.io/Murmind-website/)** · **[Documentation](https://swarm-agentic-general-infrastructure.github.io/Murmind-website/docs/)**

> *To scale is to coordinate. Collective intelligence emerges from interaction.*

Murmind is the simulation platform for building intelligent robot swarms.

In Murmind, every robot is controlled by a foundation model. The model looks at what the robot senses around it and calls skills, such as following a neighbor, pushing an object or messaging a peer, and the skills carry out the motion. Coordination grows out of these local interactions, and this is how a swarm scales and how its intelligence emerges.

No swarm exists in a vacuum. In Murmind, the environment shapes what a swarm learns to do: put it in a different world, and different skills and behaviors emerge.

Build, train and test your swarm in one place, from a handful of robots to hundreds of thousands. On one A100 GPU, 10,000 flocking robots run at 17x real time and 200,000 at 5.7x.

## What is inside

- **A skill library on every robot.** The swarm summarizes new skills from its own decisions, tests them and adds them to its libraries. Libraries pass from parent to offspring and between neighbors over the local radio, and evolve over generations inside one run; every generation records how diverse they are. Staged training grows a swarm from a pool of individually trained robots that join a group one at a time and adapt their skills to each other.
- **Skills of every kind.** Motion primitives written as Warp functions, presets, composites that nest inside each other and whose blocks carry conditions, alternatives and repeats (run without the model until they end or a condition asks to wake it), playbooks in the [Agent Skills](https://agentskills.io) format (`SKILL.md`), and policies trained with reinforcement learning, registered as learned skills.
- **Any model.** vLLM, SGLang or any OpenAI-compatible server, a different model or LoRA adapter per robot, switched while the world runs. In fast mode each answer lands after a declared latency, so the simulation runs as fast as the servers answer.
- **Sensors on the GPU.** Lidar, neighbors with field of view and occlusion, range-and-bearing radio, semantic camera, field sensor, and an image camera that renders each robot's view for vision-language models.
- **Experiments in one file.** Scenario files, parameter sweeps over seeds, checkpoints of all state to resume or fork a run, replay in Rerun and export to OpenUSD.
- **Training.** A reinforcement learning environment over one shared world, and decision logs exported as fine-tuning data for TRL, verl and OpenRLHF.

## Install

Murmind needs Python 3.10 or newer. It installs [NVIDIA Warp](https://github.com/NVIDIA/warp) and numpy, runs at full speed on an NVIDIA GPU with CUDA, and also runs on the CPU.

```bash
pip install murmind
pip install "murmind[yaml,viz]"   # extras: yaml (scenario files), viz (videos, Rerun), rerun, usd, rl (PyTorch), all
```

The example scripts, scenario files and tests are in this repository:

```bash
git clone https://github.com/Swarm-Agentic-General-Infrastructure/Murmind.git
cd Murmind
```

## Quick start

Run an experiment from a scenario file and render it. `flocking` is one of the scenarios that ship with Murmind, and `murmind scenarios` lists them. A path to any scenario file works the same way.

```bash
murmind run flocking --set vars.n=2000 --out runs/flocking   # add --device cpu without a GPU
murmind viz render runs/flocking/run.mrec --out flocking.mp4
```

Put a model in control of 200 robots of a flock. Here a few lines of Python stand in for the model:

```python
import json
import numpy as np
from murmind import AgentSpec, World, WorldConfig
from murmind.cognition import Cognition
from murmind.models import JsonFormatter, JsonParser, ModelController, make_backend

rng = np.random.default_rng(0)
world = World(WorldConfig(half_size=40.0, device="cuda:0"),     # or "cpu"
              AgentSpec(pos=rng.uniform(-35, 35, (2000, 2)), radius=0.15, k_nearest=7, sense_radius=3.0))
world.set_skill(slice(None), "flock", {"speed": 0.5})

def respond(prompt):                       # the model's answer: a skill call
    obs = json.loads(prompt)["observation"]
    call = {"skill": "flock"} if obs["neighbors"] else {"skill": "navigate_to", "args": {"x": 0.0, "y": 0.0}}
    return json.dumps({"skill_calls": [call]})

backend = make_backend("mock", respond=respond)
ctrl = ModelController(backend, JsonFormatter(), parse=JsonParser())
cog = Cognition(world, [(np.arange(200), ctrl)])    # robots 0-199 ask the model, the rest flock by rule
world.step(int(30 * world.cfg.physics_hz))         # 30 simulated seconds
print(world.observe(), cog.stats)
```

To use a real model, start vLLM servers and point the backend at them:

```bash
murmind serve --model Qwen/Qwen3-8B --gpus 1 --urls-file urls.txt
```

```python
backend = make_backend("openai", servers=open("urls.txt").read().strip().split(","), model="Qwen/Qwen3-8B")
```

The servers keep a prefix cache, so the system message every robot shares is computed once. `routing="sticky"` sends each robot's requests to the same replica, which keeps that robot's own prompt prefix (its skill library) cached. Replicas run independently: one that stops leaves the others serving, and the gateway moves its requests to them.

The [documentation](https://swarm-agentic-general-infrastructure.github.io/Murmind-website/docs/) and [examples](https://swarm-agentic-general-infrastructure.github.io/Murmind-website/#examples) cover skills, skill learning, sensors, scenario files, reinforcement learning and fine-tuning.

## Running the tests

In the repository:

```bash
pip install "murmind[test]"
pytest              # fast tests on the CPU
pytest -m slow      # checkpoint round trips and reproducibility of the examples
pytest -m gpu       # tests that need CUDA
```

## Open Source

Murmind is open source. We want it to be a shared platform for research on swarm robotics, collective behavior and embodied intelligence, and we welcome researchers to use it, build on it and help shape it.

Murmind is released under the [Apache License 2.0](https://github.com/Swarm-Agentic-General-Infrastructure/Murmind/blob/main/LICENSE).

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
