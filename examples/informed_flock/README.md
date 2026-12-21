# Informed flock

A flock in which some agents are controlled by a language model. Only part of the model agents know where the goal is. They decide when to lead, when to follow and what to tell their neighbors, and they lead the rest of the swarm to the goal. All other agents run the `flock` skill.

Each model agent wakes on events (a message, a finished or failed skill, new neighbors, a heartbeat), gets a local observation and returns skill calls and messages as JSON. Agents never see global ids, only their neighbors.

![informed flock](figures/informed_flock.gif)

*2,000 agents with the mock model, 6 minutes sped up 36x, rendered in Isaac Sim. Each agent is drawn as a Unitree Go2 robot dog. The run starts from a disc of agents with random headings, which first breaks into small groups. An orange light marks a model agent that knows the goal (the green area). These agents walk ahead and tell their neighbors, and the groups stream toward the goal.*

## Run

With the built-in mock model (no GPU server needed):

```bash
python examples/informed_flock/informed_flock.py --n 2000 --models 200 --seconds 300
```

With a real model behind any OpenAI-compatible server, for example vLLM:

```bash
vllm serve Qwen/Qwen3-8B --gpu-memory-utilization 0.85
python examples/informed_flock/informed_flock.py --backend remote --url http://127.0.0.1:8000/v1 \
    --n 10000 --models 1000 --informed 0.3 --seconds 300 --log decisions.jsonl
```

Useful flags: `--heartbeat` and `--heartbeat-max` (adaptive wake-up interval), `--mode sync` (the simulation waits for every decision), `--model-name`, `--max-concurrency`, `--record run.mrec` (record for replay).

## What you get

10,000 agents, 1,000 of them controlled by Qwen3-8B, 300 of those told the goal. Model and simulation share one A100 40GB.

| Metric | Value |
|---|---|
| Median distance of the swarm to the goal | 350 m at start, 240 m after 300 s |
| Model agents that know the goal | 300 at start, 546 after 300 s |
| Decisions | 19 per second, latency p50 45 s, p95 70 s |
| Invalid answers | 5 of 5,783 |

One GPU is the bottleneck here. Keeping every model agent's wake-up interval at 10 s takes about 140 decisions per second, roughly seven such GPUs.

![qwen3-8b](figures/qwen3_8b.png)

Robot model in the render: Unitree Go2 (BSD-3-Clause), from MuJoCo Menagerie.
