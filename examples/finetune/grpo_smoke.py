"""GRPO with TRL on simulated situations: a few steps, to show that the rollout and reward interface plugs in.

Situations are captured from informed-flock runs (driven here by the mock model, so no server is
needed); the model inputs are the ones the real model gets. TRL generates several answers per
situation, and murmind.finetune.Scorer scores each by replaying the situation with that answer.

    python examples/finetune/grpo_smoke.py --model Qwen/Qwen3-0.6B --steps 4 --out grpo
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import flock_task  # noqa: E402
from datasets import Dataset  # noqa: E402
from peft import LoraConfig  # noqa: E402
from trl import GRPOConfig, GRPOTrainer  # noqa: E402

from murmind import scenario  # noqa: E402
from murmind.bench.informed import mock_model, render_with_goal  # noqa: E402
from murmind.finetune import Scorer, Situations  # noqa: E402
from murmind.inference import ModelController, mock_backend  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--times", type=float, nargs="+", default=[20.0, 40.0])
    ap.add_argument("--per-time", type=int, default=8, help="model agents captured at each time")
    ap.add_argument("--horizon", type=float, default=8.0)
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--models", type=int, default=60)
    ap.add_argument("--out", default="grpo")
    a = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    sc = scenario.load(os.path.join(here, "flock.yaml"), {"vars.n": a.n, "vars.models": a.models})
    goal_r = float(sc.names["goal_r"])
    import numpy as np

    driver = ModelController(mock_backend(mock_model(goal_r, np.random.default_rng(0), 0.0)), render_with_goal, max_tokens=96)
    sit = Situations.collect(sc, a.seeds, a.times, agents=a.per_time, drive="models", controller=driver)
    sit.save(os.path.join(a.out, "situations"))
    print(f"{len(sit)} situations", flush=True)

    scorer = Scorer(sc, sit, reward=flock_task.reward, horizon=a.horizon)
    log = open(os.path.join(a.out, "rewards.jsonl"), "w")
    score = scorer.reward_func()

    def reward(prompts=None, completions=None, situation=None, **kw):
        r = score(prompts, completions, situation)
        log.write(json.dumps({"rewards": r, "situations": list(situation), "scorer": scorer.stats}) + "\n")
        log.flush()
        return r

    reward.__name__ = "murmind"
    cfg = GRPOConfig(output_dir=a.out, max_steps=a.steps, per_device_train_batch_size=8, num_generations=4,
                     max_completion_length=160, learning_rate=1e-5, logging_steps=1, save_strategy="no", report_to="none",
                     bf16=True, temperature=1.0, chat_template_kwargs={"enable_thinking": False},
                     model_init_kwargs={"dtype": "bfloat16"})
    trainer = GRPOTrainer(model=a.model, reward_funcs=[reward], args=cfg, train_dataset=Dataset.from_list(sit.dataset()),
                          peft_config=LoraConfig(r=8, lora_alpha=16, task_type="CAUSAL_LM", target_modules="all-linear"))
    trainer.train()
    for h in trainer.state.log_history:
        print(json.dumps({k: v for k, v in h.items() if "reward" in k or k in ("step", "loss")}), flush=True)
    print(json.dumps(scorer.stats), flush=True)


if __name__ == "__main__":
    main()
