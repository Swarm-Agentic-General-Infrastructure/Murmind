"""Do model-controlled foragers summarize different skills in different environments?

Every robot of a central-place foraging swarm (murmind.bench.foraging, 100 robots, 400 seeds,
600 s) is controlled by a language model (llm.py). The loop, per seed distribution (random,
power_law, clustered), with murmind.skilllearn:

    round0     episodes with the base foraging skills, decisions and outcomes logged
    summarize  SequenceMiner and LLMSummarizer (the same model, reading the evidence; the prompt does not
               name the distribution) propose skills; each is validated into the distribution's SkillLibrary
    abtest     base skills vs base skills plus one proposal, same seeds (round 0 is the baseline arm);
               BetterThanBaseline admits the winners, tagged with the scene {"distribution": ...}
    round1     a SceneRetriever offers each scene the skills admitted for it; compared with round 0

Episodes run as separate processes, several at a time, against the same model servers:

    python -m murmind.serve --model Qwen/Qwen3-8B --gpus 2,3 --urls-file urls.txt
    python examples/foraging/skills_by_environment.py all --urls $(cat urls.txt) --out runs/flagship --parallel 5
    python examples/foraging/skills_by_environment.py episode --distribution clustered --seed 1 --urls ... --out runs/x
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm  # noqa: E402  (registers the controller "llm")

from murmind import bench, skillkit  # noqa: E402

DISTRIBUTIONS = ("random", "power_law", "clustered")
METRIC = "delivered_per_min"


# ---- one episode ----------------------------------------------------------------------------------
def episode(a) -> None:
    from murmind.skilllearn import SceneRetriever, SkillLibrary, SkillProposal

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{a.distribution}_{a.arm}_s{a.seed}"
    scene = {"distribution": a.distribution}
    offer = None
    if a.proposal:
        prop = SkillProposal.from_dict(json.loads(Path(a.proposal).read_text()))
        prop.register(meta={"trial": True})
        offer = lambda ag, o, e: llm.BASE + [prop.name]  # noqa: E731
    elif a.library:
        lib = SkillLibrary.load(a.library)
        offer = SceneRetriever(lib, scene=scene, k=3, always=list(llm.BASE))
    llm.CONFIG.update(urls=a.urls.split(","), model=a.model, log=str(out / f"{tag}.decisions.jsonl"), offer=offer,
                      meta={"scene": scene, "round": a.arm, "seed": a.seed})
    p = {"controller": "llm", "distribution": a.distribution, "n": a.n, "seconds": a.seconds, "decide_every": 0.25}
    r = bench.run("foraging", p, seed=a.seed, device=a.device, sample_every=10.0,
                  record=str(out / f"{tag}.mrec") if a.record else None, record_fps=5.0)
    stats = llm.LAST[-1].close()
    offered = offer(0, None, None) if offer is not None else llm.BASE
    row = {"tag": tag, "distribution": a.distribution, "arm": a.arm, "seed": a.seed, "offered": offered,
           "result": r["result"], "series": r["series"], "wall_s": r["wall_s"], **stats}
    (out / f"{tag}.json").write_text(json.dumps(row, default=float))
    print(json.dumps({k: row[k] for k in ("tag", "result", "wall_s")}), flush=True)


def launch(jobs: list[list[str]], parallel: int, gpus: list[str], log_dir: Path) -> None:
    """Run episode commands, `parallel` at a time, the simulations spread over `gpus`."""
    log_dir.mkdir(parents=True, exist_ok=True)

    def one(k_job):
        k, job = k_job
        dev = gpus[k % len(gpus)]
        tag = "_".join(job[job.index("--distribution") + 1: job.index("--distribution") + 2] + [job[job.index("--arm") + 1],
                                                                                              "s" + job[job.index("--seed") + 1]])
        with open(log_dir / f"{tag}.log", "w") as f:
            return tag, subprocess.run([sys.executable, __file__, "episode", "--device", dev, *job], stdout=f,
                                       stderr=subprocess.STDOUT).returncode

    with cf.ThreadPoolExecutor(parallel) as ex:
        for tag, rc in ex.map(one, enumerate(jobs)):
            print(json.dumps({"finished": tag, "returncode": rc}), flush=True)


def common(a) -> list[str]:
    return ["--urls", a.urls, "--model", a.model, "--n", str(a.n), "--seconds", str(a.seconds)]


def result(out: Path, dist: str, arm: str, seed: int) -> dict | None:
    f = out / f"{dist}_{arm}_s{seed}.json"
    return json.loads(f.read_text()) if f.exists() else None


# ---- rounds ---------------------------------------------------------------------------------------
def round0(a) -> None:
    out = Path(a.out) / "round0"
    jobs = [["--distribution", d, "--seed", str(s), "--arm", "round0", "--out", str(out), *common(a)]
            + (["--record"] if s == a.record_seed else []) for s in a.seeds for d in a.distributions
            if result(out, d, "round0", s) is None]
    launch(jobs, a.parallel, a.gpus.split(","), out / "logs")


def summarize(a) -> None:
    from murmind.inference import RemoteGateway
    from murmind.skilllearn import LLMSummarizer, PresetMiner, SequenceMiner, SkillLibrary, from_log

    root = Path(a.out)
    gw = RemoteGateway(a.urls.split(","), a.model, max_concurrency=4, request_timeout=600.0,
                       extra_body={"chat_template_kwargs": {"enable_thinking": False}})
    for d in a.distributions:
        ev = None
        for s in a.seeds:
            e = from_log(str(root / "round0" / f"{d}_round0_s{s}.decisions.jsonl"))
            ev = e if ev is None else ev.merge(e)
        ev.scene = {"distribution": d}
        summ = LLMSummarizer(gw, template=summary_prompt, max_skills=4, max_tokens=1500, model=a.model)
        props = SequenceMiner(lengths=(2, 3), min_support=20, top=2)(ev)
        try:
            props += summ(ev)
        except ValueError as e:
            print(json.dumps({"distribution": d, "llm_summarizer_error": str(e)}), flush=True)
        presets = PresetMiner(k=1, min_calls=20)(ev) if a.presets else []
        lib = SkillLibrary()
        rows = []
        for p in props + presets:
            p.scene = {"distribution": d}
            p.tags = [d]
            e = lib.add(p, bounds={"half_size": 25.0, "max_speed": 0.625})
            rows.append({"name": p.name, "kind": p.kind, "by": p.provenance.get("summarizer"), "status": e.status,
                         "notes": e.notes, "definition": p.definition, "description": p.description})
            print(json.dumps({"distribution": d, **rows[-1]}), flush=True)
        dd = root / "summaries" / d
        dd.mkdir(parents=True, exist_ok=True)
        (dd / "llm_prompt.txt").write_text(summ.last_prompt or "")
        (dd / "llm_answer.txt").write_text(summ.last_answer or "")
        (dd / "proposals.json").write_text(json.dumps(rows, indent=1, default=float))
        (dd / "evidence.json").write_text(json.dumps({**evidence_view(ev), "sequences": sequences(ev),
                                                       "foraging": foraging_stats(ev.sources)}, indent=1, default=float))
        lib.save(str(dd / "candidates.jsonl"))
    gw.close()


def evidence_view(ev, examples: int = 2) -> dict:
    """The evidence as the summarizer is shown it: usage per skill, without global positions or the scene's name."""
    d = ev.summary(examples)
    for s in d["skills"]:
        s["mean_delta"] = {k: v for k, v in s["mean_delta"].items() if k not in ("x", "y")}
    return {"skills": d["skills"]}


def sequences(ev, top: int = 12) -> list[dict]:
    """The most frequent runs of 2 and 3 skills in the robots' histories (repeats merged), with their success."""
    cnt, ok = Counter(), Counter()
    for tr in ev.traces:
        runs = []
        for s in tr.steps:
            name = s.composite or s.skill
            if runs and runs[-1][0] == name and (s.composite is None or s.decision == runs[-1][2]):
                runs[-1][1].append(s)
            else:
                runs.append((name, [s], s.decision))
        for n in (2, 3):
            for i in range(len(runs) - n + 1):
                seq = tuple(r[0] for r in runs[i: i + n])
                cnt[seq] += 1
                steps = [x for r in runs[i: i + n] for x in r[1]]
                ok[seq] += int(not any(x.success is False for x in steps))
    return [{"sequence": list(k), "count": v, "no_failure": round(ok[k] / v, 3)} for k, v in cnt.most_common(top)]


SUMMARY = """You maintain the skill library of a swarm of foraging robots. Each robot sees only its own sensors and hears robots within a few meters; it is controlled by a language model that calls skills. The robots leave a central nest, find seeds, carry them home and go out again. Below is the experience of the swarm in this environment:
- "skills": for each skill the number of calls, how they ended, mean duration, the mean change of the robot's own delivered-seed count during the call ("delivered") and of its neighbor count, and examples;
- "sequences": the most frequent sequences of skills;
- "foraging": what happened around pick-ups and deliveries (positions are in each robot's home frame, in meters).
Propose up to {max_skills} new skills that would help the swarm deliver more seeds in this environment. A skill does not have to be one the robots already used often: use the outcomes to judge what would pay off here. Each proposal will be tested against the current skills, and only those that deliver more are kept.
A skill is either
- a preset: {{"kind": "preset", "name": ..., "description": ..., "definition": {{"base": <skill>, "values": {{<param>: <number>}}}}}}
- a composite: {{"kind": "composite", "name": ..., "description": ..., "definition": {{"steps": [{{"skill": <skill>, "args": {{...}}, "timeout": <s>, "on_timeout": "next"}}], "params": {{<name>: {{"low": .., "high": .., "default": ..}}}}}}}}
  (a step argument may be "$<param>", a parameter of the composite that the robot fills in when it calls the skill; steps run one after the other, the next when the previous is done or its timeout ran out)
Use only these skills:
{skills}
Experience (JSON):
{evidence}
Answer with one JSON object {{"skills": [...]}} and nothing else. Names are lowercase with underscores; descriptions say when to use the skill and what to fill in."""

SITE = re.compile(r"last pick-up: at \((-?[0-9.]+), (-?[0-9.]+)\), ([0-9]+) other free seeds in sight there, ([0-9]+) s ago")


def foraging_stats(paths: list[str]) -> dict:
    """Pick-ups and deliveries from decision logs (each robot's own odometry notes and its delivery count)."""
    picks, deliveries = {}, {}
    for k, path in enumerate(paths):
        for line in open(path):
            r = json.loads(line)
            if r.get("type") == "outcome":
                if (r.get("delta") or {}).get("delivered", 0) > 0:
                    deliveries.setdefault((k, r["agent"]), set()).add(round(r["t"]))
                continue
            if not r.get("messages"):
                continue
            m = SITE.search(r["messages"][0]["content"])
            if m:
                x, y, seen, ago = float(m[1]), float(m[2]), int(m[3]), float(m[4])
                lst = picks.setdefault((k, r["agent"]), [])
                if not lst or (lst[-1][0], lst[-1][1]) != (x, y):
                    lst.append((x, y, seen, r["t"] - ago))
    d_next, seen, d_back, gap = [], [], [], []
    for key, lst in picks.items():
        dl = sorted(deliveries.get(key, ()))
        for i, (x, y, k_seen, t) in enumerate(lst):
            seen.append(k_seen)
            if i:
                d_next.append(float(np.hypot(x - lst[i - 1][0], y - lst[i - 1][1])))
                before = [u for u in dl if lst[i - 1][3] < u < t]
                if before:
                    gap.append(t - before[-1])
                    d_back.append(d_next[-1])
    n_del = sum(len(v) for v in deliveries.values())
    q = lambda v: {"median": round(float(np.median(v)), 1), "mean": round(float(np.mean(v)), 1)} if v else None  # noqa: E731
    return {"robots_x_runs": len(paths) * 100, "pick_ups": len(seen), "deliveries": n_del,
            "other_free_seeds_in_sight_at_pick_up": {**(q(seen) or {}), "share_at_least_1": round(float(np.mean(np.array(seen) >= 1)), 3) if seen else None},
            "distance_between_a_robots_consecutive_pick_ups_m": {**(q(d_next) or {}),
                                                                  "share_within_2m": round(float(np.mean(np.array(d_next) < 2)), 3) if d_next else None,
                                                                  "share_within_5m": round(float(np.mean(np.array(d_next) < 5)), 3) if d_next else None},
            "seconds_from_a_delivery_to_the_next_pick_up": q(gap),
            "distance_of_that_next_pick_up_from_the_previous_pick_up_site_m": q(d_back)}


def summary_prompt(ev) -> str:
    skills = "\n".join(llm.tool_lines(llm.BASE + ["carry_home", "release", "go_home"]))
    evidence = {**evidence_view(ev), "sequences": sequences(ev), "foraging": foraging_stats(ev.sources)}
    return SUMMARY.format(max_skills=4, skills=skills, evidence=json.dumps(evidence, separators=(",", ":"), default=float))


def abtest(a) -> None:
    """Run the candidate arms (round 0 is the baseline arm), then admit by BetterThanBaseline."""
    from murmind.skilllearn import SkillLibrary

    root = Path(a.out)
    jobs = []
    for d in a.distributions:
        lib = SkillLibrary.load(str(root / "summaries" / d / "candidates.jsonl"), register=False)
        for e in lib.with_status("candidate"):
            f = root / "summaries" / d / f"proposal_{e.name}.json"
            f.write_text(json.dumps(e.proposal.to_dict()))
            for s in a.seeds:
                if result(root / "ab", d, e.name, s) is None:
                    jobs.append(["--distribution", d, "--seed", str(s), "--arm", e.name, "--proposal", str(f),
                                 "--out", str(root / "ab"), *common(a)])
    launch(jobs, a.parallel, a.gpus.split(","), root / "ab" / "logs")


def admit(a) -> None:
    from murmind.skilllearn import ABResult, Arm, BetterThanBaseline, SkillLibrary, from_log

    root = Path(a.out)
    rows = []
    for d in a.distributions:
        lib = SkillLibrary.load(str(root / "summaries" / d / "candidates.jsonl"), register=False)
        base = Arm("baseline", list(llm.BASE), [result(root / "round0", d, "round0", s)["result"][METRIC] for s in a.seeds])
        rule = BetterThanBaseline(margin=a.margin * base.mean)
        for e in lib.with_status("candidate"):
            vals = [result(root / "ab", d, e.name, s) for s in a.seeds]
            if any(v is None for v in vals):
                continue
            cand = Arm(e.name, list(llm.BASE) + [e.name], [v["result"][METRIC] for v in vals])
            r = ABResult(e.name, {"distribution": d}, METRIC, True, list(a.seeds), base, cand, rule=str(rule))
            r.admitted = bool(rule(r))
            lib.add_eval(r)
            used = [from_log(str(root / "ab" / f"{d}_{e.name}_s{s}.decisions.jsonl")).usage.get(e.name) for s in a.seeds]
            rows.append({"distribution": d, **r.to_dict(), "calls": [u.calls if u else 0 for u in used],
                         "success_rate": [None if u is None or u.success_rate is None else round(u.success_rate, 3) for u in used]})
            print(json.dumps(rows[-1]), flush=True)
        for e in list(lib):
            if e.status == "candidate":
                lib.admit(e.name)
        lib.save(str(root / "summaries" / d / "library.jsonl"))
        for e in list(lib):
            if e.name in skillkit.REGISTRY and e.status == "admitted":
                skillkit.unregister(e.name)
    (root / "ab_results.json").write_text(json.dumps(rows, indent=1, default=float))


def round1(a) -> None:
    root = Path(a.out)
    out = root / "round1"
    jobs = [["--distribution", d, "--seed", str(s), "--arm", "round1", "--library", str(root / "summaries" / d / "library.jsonl"),
             "--out", str(out), *common(a)] + (["--record"] if s == a.record_seed else [])
            for s in a.seeds for d in a.distributions if result(out, d, "round1", s) is None]
    launch(jobs, a.parallel, a.gpus.split(","), out / "logs")


def export(a) -> None:
    """Fine-tuning data from the round-0 logs (murmind.dataset, TRL format): every valid decision, and only those
    after which the same robot delivered a seed within `--within` seconds."""
    from murmind import dataset

    root = Path(a.out)
    dd = root / "finetune"
    dd.mkdir(parents=True, exist_ok=True)
    for d in a.distributions:
        every, good = [], []
        for s in a.seeds:
            path = root / "round0" / f"{d}_round0_s{s}.decisions.jsonl"
            recs = dataset.load(str(path))
            done: dict[int, list] = {}
            for line in open(path):
                r = json.loads(line)
                if r.get("type") == "outcome" and (r.get("delta") or {}).get("delivered", 0) > 0:
                    done.setdefault(r["agent"], []).append(r["t"])
            ahead = lambda r: any(r["t"] < u <= r["t"] + a.within for u in done.get(r["agent"], ()))  # noqa: E731
            every += dataset.sft(recs)
            good += dataset.sft(recs, keep=lambda r: dataset.valid(r) and ahead(r))
        n1 = dataset.write_jsonl(dataset.trl(every), str(dd / f"{d}_round0_sft_trl.jsonl"))
        n2 = dataset.write_jsonl(dataset.trl(good), str(dd / f"{d}_round0_delivered_within_{a.within:g}s_trl.jsonl"))
        print(json.dumps({"distribution": d, "decisions": n1, "followed_by_delivery": n2}), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["episode", "round0", "summarize", "abtest", "admit", "round1", "export", "all"])
    ap.add_argument("--urls", required=True, help="model servers, comma-separated")
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--out", default="runs/flagship")
    ap.add_argument("--distributions", nargs="+", default=list(DISTRIBUTIONS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seconds", type=float, default=600.0)
    ap.add_argument("--parallel", type=int, default=4, help="episodes at a time")
    ap.add_argument("--gpus", default="cuda:0", help="devices for the simulations, comma-separated")
    ap.add_argument("--record-seed", type=int, default=1, help="record this seed's round 0 and round 1 (.mrec)")
    ap.add_argument("--margin", type=float, default=0.1, help="admission margin, as a share of the baseline mean")
    ap.add_argument("--presets", action="store_true", help="also mine presets of skill parameters")
    ap.add_argument("--within", type=float, default=60.0, help="export: keep decisions followed by a delivery within this time [s]")
    # one episode
    ap.add_argument("--distribution", default="random")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--arm", default="round0")
    ap.add_argument("--proposal", default=None)
    ap.add_argument("--library", default=None)
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    if a.part == "all":
        for f in (round0, summarize, abtest, admit, round1):
            f(a)
    else:
        globals()[a.part](a)


if __name__ == "__main__":
    main()
