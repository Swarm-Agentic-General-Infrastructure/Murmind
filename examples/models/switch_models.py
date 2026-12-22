"""Mixed controllers, a model switch in the middle of a run, and training data from the decision log.

300 agents flock by rule. 100 are controlled by a mock "model A" that knows how to lead toward
a goal and tells its neighbors. Halfway through, half of them switch to "model B" (a mock that
only flocks), with the answers still in flight dropped. Every decision and the outcome of every
skill call go to the decision log, from which SFT examples and preference pairs are exported.

    python examples/models/switch_models.py --out /tmp/switch
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

from murmind import AgentSpec, Recorder, Skill, World, WorldConfig
from murmind import dataset
from murmind.agents import Decision, RuleController, SkillCall
from murmind.bench.informed import FLOCK, SYSTEM, mock_model
from murmind.cognition import Cognition, CognitionConfig
from murmind.comm import ChannelConfig, LocalChannel
from murmind.models import JsonFormatter, ModelController, make_backend


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="switch_models")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rng = np.random.default_rng(0)
    n, half, goal = 400, 40.0, (25.0, 25.0)
    world = World(WorldConfig(half_size=half, seed=0, device=args.device),
                  AgentSpec(pos=rng.uniform(-25, -10, (n, 2)), radius=0.15, k_nearest=7, sense_radius=3.0))
    world.set_skill(slice(None), Skill.FLOCK, FLOCK)

    model_a = ModelController(make_backend("mock", respond=mock_model(6.0, rng, 0.02), model="model-a"),
                              JsonFormatter(SYSTEM), max_tokens=96, name="leader")
    model_b = ModelController(make_backend("mock", respond=lambda prompt: '{"skill_calls": [{"skill": "flock"}]}',
                                           model="model-b"), JsonFormatter(SYSTEM), max_tokens=32, name="follower")
    rule = RuleController(lambda i, e, o: Decision([SkillCall("flock")]))
    ids = rng.permutation(n)
    model_ids, rule_ids = ids[:100], ids[100:]
    cog = Cognition(world, [(rule_ids, rule), (model_ids, model_a)],
                    CognitionConfig(heartbeat=5.0, log_path=f"{args.out}/decisions.jsonl"),
                    channel=LocalChannel(n, ChannelConfig(range=3.0, delay=0.2), seed=0), max_speed=0.6,
                    skill_defaults={"flock": FLOCK})
    for i in model_ids[:30]:
        cog.memory[i]["goal"] = list(goal)
    rec = Recorder(world, f"{args.out}/run.mrec", fps=2)

    world.step(int(args.seconds / 2 * world.cfg.physics_hz))
    ev = cog.assign(model_ids[50:], model_b, pending="drop")  # hot switch; also recorded in run.mrec
    print("switched", len(ev["agents"]), "agents to", ev["model"], "dropped", len(ev["dropped"]), "answers in flight")
    world.step(int(args.seconds / 2 * world.cfg.physics_hz))
    print(json.dumps(cog.stats))
    cog.close()
    rec.close()

    recs = dataset.load(f"{args.out}/decisions.jsonl")
    sft = dataset.sft(recs, keep=lambda r: dataset.valid(r) and r["model"] == "model-a")
    pairs = dataset.preferences(recs)  # invalid answer -> valid answer on retry
    print(dataset.write_jsonl(sft, f"{args.out}/sft.jsonl"), "SFT examples,",
          dataset.write_jsonl(pairs, f"{args.out}/pairs.jsonl"), "preference pairs")


if __name__ == "__main__":
    main()
