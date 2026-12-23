"""Fine-tuning data with tools, skill libraries, playbooks, images and model switches, on the mock model (features.yaml).

    python examples/finetune/features.py --out ft_features

1. Rollouts in fast mode (no pacing; answers land 1.5 simulated seconds after their request), decision logs with
   the camera images as PNG files.
2. SFT export in TRL format: each row has the tools that robot was offered at that decision (its own library,
   read_skill while the playbook is unread), its image, and the answer as an assistant message with tool_calls.
3. Situations and a Scorer that replays them with the other robots on their own model (others="keep"): the
   answer the model gave reproduces the run; another answer is scored by what follows.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from murmind import dataset, scenario  # noqa: E402
from murmind.finetune import Rollouts, Scorer, Situations  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="ft_features")
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    sc = scenario.load(os.path.join(HERE, "features.yaml"), {"world.device": a.device})

    # 1. rollouts: fast mode needs no pacing; images go to <out>/logs/images
    ro = Rollouts(sc, [0], seconds=a.seconds, log_dir=os.path.join(a.out, "logs"))
    samples = ro.run()

    # 2. SFT data for TRL, from the log file
    recs = dataset.load(os.path.join(a.out, "logs", "decisions_seed0.jsonl"))
    rows = dataset.trl(dataset.sft(recs))
    dataset.write_jsonl(rows, os.path.join(a.out, "sft_trl.jsonl"))
    tool_sets = collections.Counter(tuple(t["function"]["name"] for t in r["tools"]) for r in rows)
    report = {"decisions": len(samples), "sft_rows": len(rows),
              "with_tools": sum("tools" in r for r in rows), "with_images": sum("images" in r for r in rows),
              "tool_sets": len(tool_sets),
              "with_search_and_pick": sum(any(t["function"]["name"] == "search_and_pick" for t in r["tools"]) for r in rows),
              "read_skill_offered": sum(any(t["function"]["name"] == "read_skill" for t in r["tools"]) for r in rows),
              "playbook_read": sum(bool(x.get("playbook_text")) for x in recs if dataset.is_model(x)),
              "by_model": dict(collections.Counter(f"{x['model']} t{'>=' if x['t'] >= 20 else '<'}20"
                                                  for x in recs if dataset.is_model(x))),
              "timing": samples[0]["timing"]}

    # 3. situations, replayed with the other robots on their own model
    sit = Situations.collect(sc, [0], times=[12.0], agents=[1, 6], others="keep")
    sit.save(os.path.join(a.out, "situations"))
    scorer = Scorer(sc, sit, others="keep", horizon=5.0)
    by_prompt = {json.dumps(dataset.model_input(x)): x["answer"] for x in recs if dataset.is_model(x)}
    for s in sit.items:
        given = by_prompt.get(json.dumps(s.prompt))
        other = json.dumps({"content": "", "tool_calls": [{"name": "bring_home", "arguments": {}}]})
        res = [scorer.simulate(s, c) for c in (given, other) if c is not None]
        report[f"situation_{s.id}"] = {"agent": s.agent, "time": round(s.time, 2), "tools": len(s.tools),
                                       "images": len(s.images or []), "model_answer_in_log": given is not None,
                                       "matched": [r.matched for r in res],
                                       "rewards": [dataset.default_score(r.record) if r.record else None for r in res]}
    with open(os.path.join(a.out, "report.json"), "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1))
    return report


if __name__ == "__main__":
    main()
