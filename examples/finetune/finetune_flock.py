"""Fine-tuning loop on the informed flock: collect with the base model, export, (train outside), evaluate.

    python examples/finetune/finetune_flock.py collect --url http://127.0.0.1:8000/v1 --seeds 0 1 2 --out ft
    python examples/finetune/finetune_flock.py export --out ft
    python examples/finetune/train_sft.py --data ft/sft_trl.jsonl --out ft/adapter          # TRL, any trainer works
    python -m murmind.serve --model Qwen/Qwen3-8B --gpus 0 --lora flock-lora-v1=ft/adapter --max-lora-rank 16
    python examples/finetune/finetune_flock.py eval --url http://127.0.0.1:8000/v1 --adapter flock-lora-v1=ft/adapter \\
        --seeds 10 11 12 --out ft

collect and eval run whole episodes through murmind.finetune.Rollouts, paced to wall time.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import flock_task  # noqa: E402

from murmind import dataset, scenario  # noqa: E402
from murmind.finetune import Rollouts  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def load_scenario(a, adapters: dict | None = None):
    over = {"backends.llm.servers": a.url.split(","), "backends.llm.model": a.base, "vars.n": a.n, "vars.models": a.models}
    if a.mock:
        over["agents.0.subsets.0.controller.backend"] = "mock"
    if adapters:
        over["backends.llm.adapters"] = adapters
    return scenario.load(os.path.join(HERE, "flock.yaml"), over)


def summarize(ep: dict, seconds: float) -> dict:
    recs = [r for r in ep["records"] if dataset.is_model(r)]
    lat = [r["latency"] for r in recs if "latency" in r]
    return {"seed": ep["seed"], **ep["metrics"], "decisions": len(recs),
            "invalid": sum(1 for r in recs if r.get("error") is not None),
            "invalid_rate": round(sum(1 for r in recs if r.get("error") is not None) / max(1, len(recs)), 4),
            "decisions_per_min": round(len(recs) / (seconds / 60.0), 1),
            "latency_p50": round(float(np.percentile(lat, 50)), 2) if lat else None,
            "latency_p95": round(float(np.percentile(lat, 95)), 2) if lat else None, "wall_s": ep["wall_s"]}


def collect(a) -> None:
    sc = load_scenario(a)
    ro = Rollouts(sc, a.seeds, agents="models", seconds=a.seconds, metrics=flock_task.metrics, pace=not a.mock,
                  log_dir=os.path.join(a.out, "logs"))
    ro.run()
    with open(os.path.join(a.out, "collect.jsonl"), "w") as f:
        for ep in ro.episodes:
            row = summarize(ep, a.seconds)
            print(json.dumps(row), flush=True)
            f.write(json.dumps(row) + "\n")


def export(a) -> None:
    sc = load_scenario(a)
    goal, goal_r = np.array([sc.names["goal"]] * 2, float), float(sc.names["goal_r"])
    logs = sorted(os.listdir(os.path.join(a.out, "logs")))
    recs = [r for f in logs for r in dataset.load(os.path.join(a.out, "logs", f))]
    model = [r for r in recs if dataset.is_model(r)]
    rows = dataset.sft(recs, keep=lambda r: flock_task.keep(r, goal, goal_r))
    n = dataset.write_jsonl(dataset.trl(rows), os.path.join(a.out, "sft_trl.jsonl"))
    stats = {"model_decisions": len(model), "valid": sum(dataset.valid(r) for r in model),
             "made_up_goal": sum(flock_task.fabricated(r, goal) for r in model if dataset.valid(r)), "kept": n}
    print(json.dumps(stats))


def evaluate(a) -> None:
    name, path = a.adapter.split("=", 1)
    sc = load_scenario(a, {name: path})
    out = []
    for label, model in (("base", None), ("adapter", name)):
        ro = Rollouts(sc, a.seeds, agents="models", model=model, version=label, seconds=a.seconds,
                      metrics=flock_task.metrics, pace=not a.mock, log_dir=os.path.join(a.out, f"eval_{label}"))
        ro.run()
        for ep in ro.episodes:
            row = {"model": label, **summarize(ep, a.seconds)}
            print(json.dumps(row), flush=True)
            out.append(row)
    with open(os.path.join(a.out, "eval.jsonl"), "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    keys = ["at_goal", "median_dist", "know_goal", "wrong_goal", "invalid_rate", "decisions_per_min", "latency_p50"]
    for label in ("base", "adapter"):
        rows = [r for r in out if r["model"] == label]
        print(label, json.dumps({k: round(float(np.mean([r[k] for r in rows if r[k] is not None] or [np.nan])), 4)
                                 for k in keys}))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["collect", "export", "eval"])
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--base", default="Qwen/Qwen3-8B")
    ap.add_argument("--adapter", default="flock-lora-v1=ft/adapter", help="eval: NAME=PATH of the served adapter")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--seconds", type=float, default=120.0)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--models", type=int, default=100)
    ap.add_argument("--mock", action="store_true", help="use the mock model (no server; for testing the pipeline)")
    ap.add_argument("--out", default="ft")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    {"collect": collect, "export": export, "eval": evaluate}[a.cmd](a)


if __name__ == "__main__":
    main()
