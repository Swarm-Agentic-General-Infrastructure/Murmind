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

Tools and images: a row also carries what else the request held, so training sees the input the model
got. `tools` is the tool definitions offered at that decision (e.g. that agent's own skill library and
read_skill in progressive playbook mode), the column TRL renders with the chat template; in TRL format a
tool-call answer becomes an assistant message with `tool_calls`. `images` (when the log kept them,
records.DecisionLog(images="inline" | "files")) lists the images in order, as data URLs or file paths,
and the last user message gets one {"type": "image"} part per image after its text, the multimodal
format of TRL (cast the column with datasets.Image, or `load_images(row["images"])`).

Labels from later events: `label(recs, events, window)` marks each decision with whether the same
agent produced a matching event (e.g. a delivery, from a JSON lines stream) within `window` seconds
after it, and the delay. The label is kept under `later` and in each row's meta; the selection rule
stays the user's:

    recs = label(load("decisions.jsonl"), "deliveries.jsonl", window=60.0)
    write_jsonl(sft(recs, keep=lambda r: valid(r) and r["later"]["hit"]), "sft.jsonl")
    write_jsonl(preferences(recs, score=hit_score, key=situation), "pairs.jsonl")

    python -m murmind.dataset sft decisions.jsonl --events deliveries.jsonl --event-window 60 --keep hit --out sft.jsonl

`Later` is the same rule as an outcome signal while a run goes on: events are added as they
happen, and a decision's label is None until `window` seconds after it have passed.
"""

from __future__ import annotations

import argparse
import base64
import bisect
import json
import os
from typing import Callable, Iterable

STATUS_SCORE = {"done": 1.0, "failed": -1.0, "timeout": 0.0, "replaced": 0.0}


def load(path: str) -> list[dict]:
    """Decision records in log order, each with `outcomes` (its skill calls' results) and `system`."""
    with open(path) as f:
        return resolve_images(join(json.loads(line) for line in f), os.path.dirname(os.path.abspath(path)))


def resolve_images(recs: list[dict], base: str) -> list[dict]:
    """Make the image file paths of records (relative to the log's folder `base`) absolute, in place."""
    for r in recs:
        if isinstance(r.get("images"), list):
            r["images"] = [x if _is_url(x) or os.path.isabs(x) else os.path.join(base, x) for x in r["images"]]
    return recs


def join(rows: Iterable[dict]) -> list[dict]:
    """`load` for log rows already in memory (e.g. DecisionLog(None).rows)."""
    recs, by_id, systems, models, defs = [], {}, {}, {}, {}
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
        elif t in ("tools", "schema"):
            defs[(t, r["key"])] = r[t]
    for r in recs:
        r["system"] = systems.get(tuple(r.get(k) for k in ("controller", "model", "version", "backend")))
        for k in ("tools", "schema"):
            if isinstance(r.get(k), str):
                r[k] = defs.get((k, r[k]))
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


def model_input(r: dict, images: str = "trl") -> list[dict]:
    """The chat messages the model was given (a logged system text is put first if not already there).

    With images kept in the record, the last user message becomes text and image parts, as a backend
    sends them: images="trl" adds one {"type": "image"} placeholder per image (the images go in a
    separate column), "openai" adds {"type": "image_url"} parts with the images as data URLs.
    """
    msgs = list(r["messages"]) if r.get("messages") is not None else [{"role": "user", "content": r["prompt"]}]
    if r.get("system") and not any(m.get("role") == "system" for m in msgs):
        msgs.insert(0, {"role": "system", "content": r["system"]})
    refs = images_of(r)
    if refs and images:
        k = max(i for i, m in enumerate(msgs) if m.get("role") == "user")
        text = msgs[k]["content"]
        parts = [{"type": "text", "text": text}] if isinstance(text, str) else list(text)
        if images == "openai":
            parts += [{"type": "image_url", "image_url": {"url": image_data_url(x)}} for x in refs]
        else:
            parts += [{"type": "image"} for _ in refs]
        msgs[k] = {**msgs[k], "content": parts}
    return msgs


def images_of(r: dict) -> list[str] | None:
    """The images of a record's input (data URLs or file paths), or None if the log kept only their count."""
    v = r.get("images")
    return list(v) if isinstance(v, list) else None


def _is_url(x: str) -> bool:
    return x.startswith(("data:", "http://", "https://"))


def image_data_url(ref: str) -> str:
    """An image reference of a record as a data URL (a file is read and encoded)."""
    if _is_url(ref):
        return ref
    with open(ref, "rb") as f:
        data = f.read()
    mime = "image/jpeg" if data[:3] == b"\xff\xd8\xff" else "image/png"
    return f"data:{mime};base64," + base64.b64encode(data).decode()


def load_images(refs: Iterable[str]) -> list:
    """PIL images from image references (file paths or data URLs), e.g. for a trainer's `images` column."""
    import io

    from murmind._optional import need

    Image = need("PIL.Image", "viz", "loading decision-log images")

    out = []
    for ref in refs:
        if ref.startswith("data:"):
            out.append(Image.open(io.BytesIO(base64.b64decode(ref.split(",", 1)[1]))))
        else:
            out.append(Image.open(ref))
    return out


def _inputs(r: dict) -> dict:
    """What a row carries besides the messages: the tools offered and the images, if the record has them."""
    out = {}
    if r.get("tools"):
        out["tools"] = r["tools"]
    refs = images_of(r)
    if refs:
        out["images"] = refs
    return out


def _meta(r: dict) -> dict:
    m = {k: r.get(k) for k in ("id", "agent", "t", "model", "version", "controller")}
    if "later" in r:
        m["later"] = r["later"]
    return m


# ---- labels from later events ----------------------------------------------------------------------
def read_events(src) -> list[dict]:
    """Events from a JSON lines file (or several), or an iterable of dicts."""
    if isinstance(src, (str, os.PathLike)):
        src = [src]
    out = []
    for x in src:
        if isinstance(x, dict):
            out.append(x)
            continue
        with open(x) as f:
            out += [json.loads(line) for line in f if line.strip()]
    return out


class Later:
    """Whether an agent produced a matching event within `window` seconds after a decision (strictly after it, at most
    `window` later). Events are dicts with the agent under `agent` and the time under `time`; `match(event)` picks the
    ones that count (default: all). `horizon`: the time up to which events are known (default: the latest event);
    a decision whose window reaches past it has no label yet (None).

    A slot that a newborn takes over holds another individual. The births of a slot come from `births` (birth log
    rows of murmind.evolution.Lifecycle, {"t", "child"}, or (slot, time) pairs), from the `born` field of decision
    records (written once a slot has had a birth) and of events; an event counts for a decision only if no birth of
    the slot falls after the decision and at or before the event, and an event that carries `born` only if it is the
    decision's. `who(record) -> key` matches decisions and events by the user's own key instead."""

    def __init__(self, events=(), window: float = 60.0, match: Callable[[dict], bool] | None = None,
                 agent: str = "agent", time: str = "t", horizon: float | None = None, births=(),
                 who: Callable[[dict], object] | None = None):
        self.window, self.match, self.agent_key, self.time_key, self.who = float(window), match, agent, time, who
        self.times: dict = {}  # key -> event times, sorted
        self.borns: dict = {}  # key -> the `born` of each event (None: not given), in the order of times
        self.births: dict = {}  # slot -> birth times, sorted
        self.horizon = -float("inf")
        self.add(read_events(events), horizon, births)

    def _birth(self, slot, t: float) -> None:
        """One birth of a slot; times within 10 ms of a known one (logs rounded differently) are the same birth."""
        b = self.births.setdefault(slot, [])
        k = bisect.bisect_left(b, t)
        for j in (k - 1, k):
            if 0 <= j < len(b) and abs(b[j] - t) <= 0.01:
                b[j] = min(b[j], t)
                return
        b.insert(k, t)

    def add(self, events, horizon: float | None = None, births=()) -> None:
        """More events and births; `horizon`: events are known up to this time."""
        for e in events:
            if self.match is not None and not self.match(e):
                continue
            t = float(e[self.time_key])
            key = self.who(e) if self.who is not None else e[self.agent_key]
            ts = self.times.setdefault(key, [])
            k = bisect.bisect_right(ts, t)
            ts.insert(k, t)
            self.borns.setdefault(key, []).insert(k, e.get("born"))
            if e.get("born") is not None and self.who is None:
                self._birth(key, float(e["born"]))
            self.horizon = max(self.horizon, t)
        for b in births:
            slot, t = (b["child"], b["t"]) if isinstance(b, dict) else b
            self._birth(int(slot), float(t))
        if horizon is not None:
            self.horizon = max(self.horizon, float(horizon))

    def observe(self, rows) -> None:
        """Decision rows seen: the births their `born` fields show."""
        if self.who is None:
            for r in rows:
                if r.get("born") is not None and r.get("agent") is not None:
                    self._birth(r["agent"], float(r["born"]))

    def _end(self, r: dict) -> tuple[float, float | None]:
        """The end of a decision's window and the next birth of its slot after it (None without one)."""
        t = float(r["t"])
        if self.who is not None:
            return t + self.window, None
        if r.get("born") is not None:
            self._birth(r["agent"], float(r["born"]))
        b = self.births.get(r["agent"], ())
        k = bisect.bisect_right(b, t)
        nb = b[k] if k < len(b) else None
        return (t + self.window if nb is None else min(t + self.window, nb)), nb

    def delay(self, r: dict) -> float | None:
        """Seconds from the decision to the agent's first matching event in the window, None if there is none."""
        key = self.who(r) if self.who is not None else r["agent"]
        ts, bs = self.times.get(key, ()), self.borns.get(key, ())
        t = float(r["t"])
        end, nb = self._end(r)
        mine = r.get("born")
        for k in range(bisect.bisect_right(ts, t), len(ts)):
            x = ts[k]
            if x > t + self.window or (nb is not None and x >= nb):
                break
            if self.who is None and bs[k] is not None and bs[k] != mine:
                continue
            return x - t
        return None

    def count(self, r: dict, until: float) -> int | None:
        """The individual's matching events after the decision r (strictly after r["t"]) up to `until` (inclusive),
        or None while events are not known up to `until` (horizon)."""
        if until > self.horizon:
            return None
        key = self.who(r) if self.who is not None else r["agent"]
        ts, bs = self.times.get(key, ()), self.borns.get(key, ())
        t = float(r["t"])
        nb = None
        if self.who is None:
            if r.get("born") is not None:
                self._birth(r["agent"], float(r["born"]))
            b = self.births.get(r["agent"], ())
            k = bisect.bisect_right(b, t)
            nb = b[k] if k < len(b) else None
        mine, n = r.get("born"), 0
        for k in range(bisect.bisect_right(ts, t), len(ts)):
            x = ts[k]
            if x > until or (nb is not None and x >= nb):
                break
            if self.who is None and bs[k] is not None and bs[k] != mine:
                continue
            n += 1
        return n

    def __call__(self, r: dict) -> bool | None:
        return self.label(r)["hit"]

    def label(self, r: dict) -> dict:
        d = self.delay(r)
        hit = True if d is not None else (None if self._end(r)[0] > self.horizon else False)
        return {"hit": hit, "delay": None if d is None else round(d, 4), "window": self.window}


def label(recs: Iterable[dict], events, window: float = 60.0, match: Callable[[dict], bool] | None = None,
          agent: str = "agent", time: str = "t", horizon: float | None = None, key: str = "later", births=(),
          who: Callable[[dict], object] | None = None) -> list[dict]:
    """Label decisions (from `load` / `join`) by later events of the same individual (see Later): r[key] = {"hit",
    "delay", "window"}, in place; hit is None where the window reaches past the known events. Returns the records."""
    lab = Later(events, window, match, agent, time, horizon, births, who)
    recs = list(recs)
    lab.observe(recs)
    for r in recs:
        if r.get("agent") is not None and r.get("t") is not None:
            r[key] = lab.label(r)
    return recs


def hit_score(r: dict) -> float:
    """1 for a decision labeled hit, 0 for one labeled not, -1 for an invalid answer (preferences(score=...))."""
    if r.get("error") is not None:
        return -1.0
    return float(bool((r.get("later") or {}).get("hit")))


def sft(recs: Iterable[dict], keep: Callable[[dict], bool] = valid, target: str = "answer") -> list[dict]:
    """{"messages": input + assistant answer} for every record `keep` accepts.

    target="answer" uses the raw model output; "decision" the parsed decision as compact JSON.
    """
    out = []
    for r in recs:
        if not is_model(r) or not keep(r):
            continue
        ans = r["answer"] if target == "answer" else json.dumps(_decision_json(r), separators=(",", ":"))
        out.append({"messages": model_input(r) + [{"role": "assistant", "content": ans}], **_inputs(r), "meta": _meta(r)})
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
                                **_inputs(r), "margin": round(m, 4), "meta": {"chosen": _meta(best), "rejected": _meta(r)}})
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
                                **_inputs(bad), "margin": None,
                                "meta": {"chosen": _meta(r), "rejected": _meta(bad), "source": "retry"}})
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
                    "steps": [{"messages": model_input(r), **_inputs(r), "answer": r["answer"], "error": r.get("error"),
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


def assistant(answer: str, tools: list | None = None) -> dict:
    """The assistant message of an answer. With tools offered, a tool-call answer as a backend returns it
    ({"content", "tool_calls": [{"name", "arguments"}]}, murmind.inference.RemoteGateway) becomes a message with
    `tool_calls` (arguments as objects), the form chat templates render; any other answer is the content."""
    if tools:
        try:
            d = json.loads(answer)
        except (TypeError, ValueError):
            d = None
        if isinstance(d, dict) and isinstance(d.get("tool_calls"), list):
            calls = []
            for c in d["tool_calls"]:
                args = c.get("arguments") or {}
                if isinstance(args, str):
                    try:
                        args = json.loads(args) if args.strip() else {}
                    except ValueError:
                        return {"role": "assistant", "content": answer}
                calls.append({"type": "function", "function": {"name": c.get("name"), "arguments": args}})
            return {"role": "assistant", "content": d.get("content") or "", "tool_calls": calls}
    return {"role": "assistant", "content": answer}


def trl(rows: Iterable[dict]) -> list[dict]:
    """SFT or preference rows (from `sft` / `preferences`) as conversational prompt-completion data for TRL.

    The answer becomes an assistant message (with `tool_calls` for a tool-call answer); `tools`, `images`,
    `meta` and `margin` are kept as extra columns.
    """
    out = []
    for r in rows:
        tools = r.get("tools")
        if "chosen" in r:
            x = {"prompt": r["messages"], "chosen": [assistant(r["chosen"], tools)], "rejected": [assistant(r["rejected"], tools)]}
        else:
            x = {"prompt": r["messages"][:-1], "completion": [assistant(r["messages"][-1]["content"], tools)]}
        out.append({**x, **{k: r[k] for k in ("tools", "images", "margin", "meta") if k in r}})
    return out


def hit(r: dict) -> bool:
    """Valid, and labeled hit by `label`."""
    return valid(r) and bool((r.get("later") or {}).get("hit"))


KEEP = {"all": is_model, "valid": valid, "succeeded": succeeded, "hit": hit}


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
    ap.add_argument("--events", nargs="+", default=None,
                    help="JSON lines of later events (agent, t): label each decision by them (--keep hit)")
    ap.add_argument("--event-window", type=float, default=60.0, help="--events: seconds after a decision")
    ap.add_argument("--births", nargs="+", default=None, help="--events: birth logs (JSON lines with t, child)")
    ap.add_argument("--format", choices=["murmind", "trl"], default="murmind",
                    help="trl: prompt / completion (SFT) or prompt / chosen / rejected (preferences) chat columns")
    a = ap.parse_args()
    recs = load(a.log)
    if a.events:
        recs = label(recs, a.events, a.event_window, births=read_events(a.births) if a.births else ())
    elif a.keep == "hit":
        ap.error("--keep hit needs --events")
    if a.kind == "sft":
        rows = sft(recs, KEEP[a.keep], a.target)
    elif a.kind == "preferences":
        rows = preferences(recs, score=hit_score if a.events else default_score,
                           key=(lambda r: json.dumps(model_input(r))) if a.same_prompt else None)
    else:
        rows = trajectories(recs, top=a.top, window=a.window)
    if a.format == "trl":
        if a.kind == "trajectories":
            ap.error("--format trl is for sft and preferences")
        rows = trl(rows)
    print(f"{write_jsonl(rows, a.out)} rows -> {a.out}")


if __name__ == "__main__":
    main()
