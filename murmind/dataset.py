"""Training data from decision logs: SFT examples, preference pairs and filtered trajectories.

Reads the JSON lines written by murmind.records.DecisionLog, joins every decision with the
outcomes of the skill calls it started, and exports what a model was given and what it answered.
Inputs are exactly the model input that was logged (system text, prompt or chat messages), so
they hold only what the agent saw; outcomes and metric deltas are used to select and score
examples and never enter an input.

    recs = load("decisions.jsonl")
    write_jsonl(sft(recs, keep=succeeded), "sft.jsonl")
    write_jsonl(preferences(recs, score=default_score), "pairs.jsonl")
    write_jsonl(trajectories(recs, score=lambda steps: sum(default_score(r) for r in steps), top=0.2), "traj.jsonl")

    python -m murmind.dataset sft decisions.jsonl --out sft.jsonl --keep succeeded

Formats for external trainers (`trl(rows)`, or `--format trl` on the command line): the rows above
keep the model input as "messages"; TRL and most other trainers (verl, OpenRLHF) read
conversational prompt-completion data instead, which also restricts the loss to the answer:

    SFT          {"prompt": [system, user messages], "completion": [{"role": "assistant", "content": answer}]}
    preferences  {"prompt": [...], "chosen": [{"role": "assistant", ...}], "rejected": [{"role": "assistant", ...}]}

    datasets.load_dataset("json", data_files="sft_trl.jsonl")   # -> trl.SFTTrainer / trl.DPOTrainer
"""

from __future__ import annotations

import argparse
import json
from typing import Callable, Iterable

STATUS_SCORE = {"done": 1.0, "failed": -1.0, "timeout": 0.0, "replaced": 0.0}


def load(path: str) -> list[dict]:
    """Decision records in log order, each with `outcomes` (its skill calls' results) and `system`."""
    with open(path) as f:
        return join(json.loads(line) for line in f)


def join(rows: Iterable[dict]) -> list[dict]:
    """`load` for log rows already in memory (e.g. DecisionLog(None).rows)."""
    recs, by_id, systems, models = [], {}, {}, {}
    for r in rows:
        r = dict(r)
        t = r.get("type")
        if t is None:
            r["outcomes"] = []
            recs.append(r)
            if "id" in r:
                by_id[r["id"]] = r
        elif t == "outcome" and r["id"] in by_id:
            by_id[r["id"]]["outcomes"].append(r)
        elif t == "model":
            key = tuple(r.get(k) for k in ("controller", "model", "version", "backend"))
            models[key] = r
            systems[key] = r.get("system")
    for r in recs:
        r["system"] = systems.get(tuple(r.get(k) for k in ("controller", "model", "version", "backend")))
    return recs


def is_model(r: dict) -> bool:
    """A decision that a model wrote (it has a model input and an answer)."""
    return r.get("answer") is not None and (r.get("prompt") is not None or r.get("messages") is not None)


def valid(r: dict) -> bool:
    return is_model(r) and r.get("error") is None


def succeeded(r: dict) -> bool:
    """Valid, and every skill call it started finished with status done."""
    return valid(r) and bool(r["outcomes"]) and all(o["status"] == "done" for o in r["outcomes"])


def default_score(r: dict) -> float:
    """-1 for an invalid answer; otherwise the mean of its calls' statuses (done 1, failed -1, else 0)."""
    if r.get("error") is not None:
        return -1.0
    s = [STATUS_SCORE[o["status"]] for o in r["outcomes"] if o["status"] in STATUS_SCORE]
    return sum(s) / len(s) if s else 0.0


def model_input(r: dict) -> list[dict]:
    """The chat messages the model was given (a logged system text is put first if not already there)."""
    msgs = list(r["messages"]) if r.get("messages") is not None else [{"role": "user", "content": r["prompt"]}]
    if r.get("system") and not any(m.get("role") == "system" for m in msgs):
        msgs.insert(0, {"role": "system", "content": r["system"]})
    return msgs


def _meta(r: dict) -> dict:
    return {k: r.get(k) for k in ("id", "agent", "t", "model", "version", "controller")}


def sft(recs: Iterable[dict], keep: Callable[[dict], bool] = valid, target: str = "answer") -> list[dict]:
    """{"messages": input + assistant answer} for every record `keep` accepts.

    target="answer" uses the raw model output; "decision" the parsed decision as compact JSON.
    """
    out = []
    for r in recs:
        if not is_model(r) or not keep(r):
            continue
        ans = r["answer"] if target == "answer" else json.dumps(_decision_json(r), separators=(",", ":"))
        out.append({"messages": model_input(r) + [{"role": "assistant", "content": ans}], "meta": _meta(r)})
    return out


def _decision_json(r: dict) -> dict:
    d = r.get("decision") or {}
    return {"skill_calls": [{k: v for k, v in c.items() if v is not None} for c in d.get("skill_calls", [])],
            "messages": [{k: v for k, v in m.items() if v is not None} for m in d.get("messages", [])],
            **({"memory": d["memory"]} if d.get("memory") else {})}


def preferences(recs: Iterable[dict], score: Callable[[dict], float] = default_score, key: Callable[[dict], object] | None = None,
                min_margin: float = 0.5, retries: bool = True, max_pairs_per_group: int = 4) -> list[dict]:
    """Pairs {"messages": input, "chosen": answer, "rejected": answer, "margin"}.

    Two sources: (1) records with the same `key` (e.g. the same prompt, or a coarse situation the
    user defines) whose scores differ by at least `min_margin`; (2) with `retries`, an answer that
    failed validation followed by the valid answer the agent gave when asked again (the pair uses
    the input of the first ask).
    """
    recs = [r for r in recs if is_model(r)]
    out = []
    if key is not None:
        groups: dict = {}
        for r in recs:
            groups.setdefault(key(r), []).append(r)
        for g in groups.values():
            if len(g) < 2:
                continue
            g = sorted(g, key=score, reverse=True)
            best = g[0]
            sb = score(best)
            for r in g[:0:-1][:max_pairs_per_group]:  # the worst ones first
                m = sb - score(r)
                if m >= min_margin and r["answer"] != best["answer"]:
                    out.append({"messages": model_input(r), "chosen": best["answer"], "rejected": r["answer"],
                                "margin": round(m, 4), "meta": {"chosen": _meta(best), "rejected": _meta(r)}})
    if retries:
        last_bad: dict[int, dict] = {}
        for r in sorted(recs, key=lambda r: (r["agent"], r.get("id", 0))):
            a = r["agent"]
            if r.get("error") is not None:
                last_bad.setdefault(a, r)  # keep the first failed ask of a retry chain
            elif a in last_bad:
                bad = last_bad.pop(a)
                if r["event"].get("kind") == "invalid":
                    out.append({"messages": model_input(bad), "chosen": r["answer"], "rejected": bad["answer"],
                                "margin": None, "meta": {"chosen": _meta(r), "rejected": _meta(bad), "source": "retry"}})
    return out


def trajectories(recs: Iterable[dict], score: Callable[[list[dict]], float] | None = None, top: float | int | None = None,
                 min_score: float | None = None, window: float | None = None) -> list[dict]:
    """Per-agent sequences of model decisions, scored as a whole and filtered.

    window: split each agent's sequence into pieces of this many simulated seconds. score(steps)
    defaults to the sum of default_score; keep those with score >= min_score and/or the best `top`
    (a count, or a fraction if < 1). Each step is {"messages": input, "answer", "outcomes"}.
    """
    score = score or (lambda steps: sum(default_score(r) for r in steps))
    seqs: dict = {}
    for r in recs:
        if is_model(r):
            k = (r["agent"], int(r["t"] // window) if window else 0)
            seqs.setdefault(k, []).append(r)
    out = []
    for (a, w), steps in seqs.items():
        s = score(steps)
        if min_score is not None and s < min_score:
            continue
        out.append({"agent": a, "window": w, "score": s,
                    "steps": [{"messages": model_input(r), "answer": r["answer"], "error": r.get("error"),
                               "outcomes": [{k: o[k] for k in ("step", "skill", "status", "duration", "delta")} for o in r["outcomes"]],
                               "meta": _meta(r)} for r in steps]})
    out.sort(key=lambda t: t["score"], reverse=True)
    if top is not None:
        out = out[: int(round(top * len(out))) if top < 1 else int(top)]
    return out


def write_jsonl(rows: Iterable[dict], path: str) -> int:
    n = 0
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, default=float) + "\n")
            n += 1
    return n


def trl(rows: Iterable[dict]) -> list[dict]:
    """SFT or preference rows (from `sft` / `preferences`) as conversational prompt-completion data for TRL.

    The answer becomes an assistant message; `meta` and `margin` are kept as extra columns.
    """
    out = []
    for r in rows:
        if "chosen" in r:
            x = {"prompt": r["messages"], "chosen": [{"role": "assistant", "content": r["chosen"]}],
                 "rejected": [{"role": "assistant", "content": r["rejected"]}]}
        else:
            x = {"prompt": r["messages"][:-1], "completion": r["messages"][-1:]}
        out.append({**x, **{k: r[k] for k in ("margin", "meta") if k in r}})
    return out


KEEP = {"all": is_model, "valid": valid, "succeeded": succeeded}


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m murmind.dataset", description=__doc__.split("\n\n")[0])
    ap.add_argument("kind", choices=["sft", "preferences", "trajectories"])
    ap.add_argument("log", help="decision log (JSON lines)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep", choices=list(KEEP), default="valid", help="sft: which decisions to keep")
    ap.add_argument("--target", choices=["answer", "decision"], default="answer")
    ap.add_argument("--same-prompt", action="store_true", help="preferences: also pair answers to identical prompts")
    ap.add_argument("--top", type=float, default=None, help="trajectories: keep the best (count, or fraction if < 1)")
    ap.add_argument("--window", type=float, default=None, help="trajectories: split into windows of this many seconds")
    ap.add_argument("--format", choices=["murmind", "trl"], default="murmind",
                    help="trl: prompt / completion (SFT) or prompt / chosen / rejected (preferences) chat columns")
    a = ap.parse_args()
    recs = load(a.log)
    if a.kind == "sft":
        rows = sft(recs, KEEP[a.keep], a.target)
    elif a.kind == "preferences":
        rows = preferences(recs, key=(lambda r: json.dumps(model_input(r))) if a.same_prompt else None)
    else:
        rows = trajectories(recs, top=a.top, window=a.window)
    if a.format == "trl":
        if a.kind == "trajectories":
            ap.error("--format trl is for sft and preferences")
        rows = trl(rows)
    print(f"{write_jsonl(rows, a.out)} rows -> {a.out}")


if __name__ == "__main__":
    main()
