"""Skill libraries that evolve over many generations, with a model controlling every robot.

Central-place foraging (murmind.bench.foraging: nest at the center, no pheromones, every robot
forages, seeds placed by one of Hecker and Moses' distributions). Every robot is controlled by a
foundation model (foragers.py) and carries its own skill library (murmind.skilllearn.SkillLibraries):
it is offered the base skills plus the learned skills of its library. One generation is one episode:

    run        an episode of --seconds with the current libraries (fresh seed positions every generation)
    observe    each robot's own decisions and outcomes join its lineage's evidence
    record     one line of generations.jsonl: the task metric, decisions, library frequencies, skills that
               spread, shrank, appeared or died out, operator counts, the parents of every slot
    breed      each slot of the next generation gets a parent by tournament on the robots' own deliveries
               (selection by the experimenter, between episodes; the robots use only local information),
               inherits its library, and the operators vary the copy: Forget (skills the lineage has not
               called for 3 generations), Summarize (SequenceMiner and PresetMiner on the lineage's own
               evidence) and Chain (a composite of two skills the lineage used one after the other)

Skill transfer (--transfer): robots also pass learned skills to their neighbors during an episode,
over the local channel (murmind.skilllearn.SkillTransfer). `model`: the model decides (share_skill;
the mock model sends its longest learned skill after each delivery); `periodic`: a rule, every
--transfer-every seconds each robot sends the skill it called most; `both`. A receiver accepts by
--accept (lru: always, a full library drops its least recently used skill; higher_score: when the
sender delivered more; probability: with --accept-p). Skills then spread both ways, by inheritance
between generations and by communication inside an episode; generations.jsonl counts the transfers
and skills.jsonl has a line per accepted transfer.

Fast mode: the simulation is not paced to wall time. A model answer lands after a declared latency
(--latency fixed:2, tokens:0.3,0.02 or recorded:<decision log>) and the simulation waits for it, so
a run depends on its seed and the model's answers, not on the server's speed.

    python examples/skill_evolution/skill_evolution.py --generations 20 --device cpu --out runs/evo
    python examples/skill_evolution/skill_evolution.py --generations 20 --device cpu --transfer both --out runs/evo_tr
    python examples/skill_evolution/skill_evolution.py --urls http://h1:8000/v1 http://h2:8000/v1 \
        --model Qwen/Qwen3-8B --latency fixed:2 --generations 300 --out runs/evo_qwen
    python examples/skill_evolution/skill_evolution.py --urls ... --distribution random power_law clustered \
        --replicates 3 --out runs/islands         # nine populations side by side, one process each

Outputs in --out: generations.jsonl (one line per generation), skills.jsonl (every learned skill: what it
was built from, when, by which operator: the skill tree), summary.json, and with --keep-logs the decision
log of every generation.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import foragers  # noqa: E402  (registers the controller "evolving")

from murmind import bench  # noqa: E402
from murmind.inference import FunctionBackend, RemoteGateway, latency_model  # noqa: E402
from murmind.records import DecisionLog  # noqa: E402
from murmind.skilllearn import (Chain, Forget, HigherScore, LeastRecentlyUsed, ModelShares, Periodic, Probability,  # noqa: E402
                                SkillLibraries, SkillTransfer, Summarize, Tournament)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--generations", type=int, default=20)
    ap.add_argument("--distribution", nargs="+", default=["random"],
                    help="random, power_law, clustered; several: one population each, run side by side")
    ap.add_argument("--replicates", type=int, default=1, help="populations per distribution (seeds seed, seed+1, ...)")
    ap.add_argument("--n", type=int, default=100, help="robots")
    ap.add_argument("--seeds", type=int, default=400, help="seeds (objects) in the arena")
    ap.add_argument("--half-size", type=float, default=25.0, help="half side of the square arena [m]")
    ap.add_argument("--seconds", type=float, default=120.0, help="simulated seconds per generation")
    ap.add_argument("--seed", type=int, default=0, help="run seed; generation g uses seed*100000 + g")
    ap.add_argument("--layouts", type=int, default=0,
                    help="seed layouts to cycle through (generation g uses layout g mod L); 0: a fresh layout every generation")
    ap.add_argument("--urls", nargs="*", default=[], help="OpenAI-compatible servers (vLLM); none: the mock model")
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--latency", default="fixed:2",
                    help="fast mode: fixed:<s>, tokens:<base>,<per token> or recorded:<log>[,scale]; 'paced' (servers only): wall time")
    ap.add_argument("--heartbeat", type=float, default=60.0, help="fallback wake [s]")
    ap.add_argument("--encounter", type=int, default=0, help="also wake when the neighbor count changed by this much")
    ap.add_argument("--max-skills", type=int, default=8)
    ap.add_argument("--tournament", type=int, default=3)
    ap.add_argument("--p-summarize", type=float, default=0.1)
    ap.add_argument("--p-chain", type=float, default=0.1)
    ap.add_argument("--forget-after", type=int, default=3)
    ap.add_argument("--memory", type=int, default=2, help="generations of a lineage's evidence the operators see")
    ap.add_argument("--transfer", choices=["off", "model", "periodic", "both"], default="off",
                    help="skills sent between neighbors: the model decides, a periodic rule, or both")
    ap.add_argument("--transfer-every", type=float, default=20.0, help="periodic: seconds between a robot's sends")
    ap.add_argument("--transfer-cooldown", type=float, default=0.0, help="seconds between two sends of a robot")
    ap.add_argument("--accept", choices=["lru", "higher_score", "probability"], default="lru",
                    help="acceptance rule of a received skill")
    ap.add_argument("--accept-p", type=float, default=0.5, help="probability: chance to accept")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="runs/skill_evolution")
    ap.add_argument("--keep-logs", action="store_true", help="write each generation's decision log")
    a = ap.parse_args()
    pops = [(d, a.seed + r) for d in a.distribution for r in range(a.replicates)]
    if len(pops) > 1:
        return populations(a, pops)
    a.distribution = a.distribution[0]

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lat = latency_model(a.latency, seed=a.seed)
    half = a.half_size
    p = {"controller": "evolving", "distribution": a.distribution, "n": a.n, "seeds": a.seeds, "seconds": a.seconds,
         "half_size": half, "decide_every": 0.25}
    if a.urls:
        backend = RemoteGateway(a.urls, a.model, max_concurrency=256, latency=lat,
                                extra_body={"chat_template_kwargs": {"enable_thinking": False}})
    else:
        if lat is None:
            raise SystemExit("the mock model runs in fast mode: give --latency fixed:<s> (or tokens:..., recorded:...)")
        backend = FunctionBackend(foragers.mock_model(nest_radius(a.n), half), max_concurrency=8, model="mock", latency=lat)
    libs = SkillLibraries(a.n, foragers.BASE, max_skills=a.max_skills, memory=a.memory, seed=a.seed,
                          operators=[Forget(after=a.forget_after), Summarize(p=a.p_summarize), Chain(p=a.p_chain)],
                          log_path=str(out / "generations.jsonl"), tree_path=str(out / "skills.jsonl"))
    transfer = make_transfer(a, libs)
    select = Tournament(a.tournament)
    meta = {"scene": {"task": "foraging", "distribution": a.distribution, "n": a.n, "seeds": a.seeds},
            "timing": backend.timing, "selection": {**select.describe(), "score": "own deliveries in the episode"},
            "operators": {"forget_after": a.forget_after, "p_summarize": a.p_summarize, "p_chain": a.p_chain,
                          "max_skills": a.max_skills, "memory": a.memory}}
    if transfer is not None:
        meta["transfer"] = transfer.describe()
    (out / "run.json").write_text(json.dumps({"args": vars(a), **meta}, indent=1))
    curve = []
    t_run = time.perf_counter()
    for g in range(a.generations):
        t0 = time.perf_counter()
        log_path = str(out / f"decisions_g{g:04d}.jsonl") if a.keep_logs else None
        log = DecisionLog(None, observations=False, meta={**meta, "generation": g})
        foragers.CONFIG.update(backend=backend, libraries=libs, transfer=transfer, log=log, heartbeat=a.heartbeat, encounter=a.encounter,
                               pace=lat is None)
        r = bench.run("foraging", p, seed=a.seed * 100000 + (g % a.layouts if a.layouts else g), device=a.device,
                      sample_every=10.0)
        ctrl = foragers.LAST.pop()
        scores = ctrl.s.regions.deliveries().astype(float)
        stats = ctrl.close()
        if log_path:
            with open(log_path, "w") as f:
                for row in log.rows:
                    f.write(json.dumps(row) + "\n")
        libs.observe(log.rows)
        res = r["result"]
        from murmind.scenario import call_numbers

        row = libs.record(metric=res, **call_numbers(a.seconds, ctrl.cog.calls, np.ones(len(scores), bool)),
                          decisions=stats["decisions"], wakes=stats["wakes"], invalid=stats["invalid"],
                          by_event=stats["by_event"], score={"mean": round(float(scores.mean()), 3),
                                                             "max": int(scores.max()), "zero": int((scores == 0).sum())},
                          sim_seconds=a.seconds, wall_s=round(time.perf_counter() - t0, 2), timing=backend.timing)
        curve.append({"generation": g, "delivered": res["delivered"], "decisions": stats["decisions"],
                      "distinct_skills": row["library"]["distinct"], "mean_library": row["library"]["mean_size"]})
        top = list(row["library"]["frequency"].items())[:3]
        line = {"generation": g, "delivered": res["delivered"], "decisions": stats["decisions"], "invalid": stats["invalid"],
                "library": row["library"]["mean_size"], "distinct": row["library"]["distinct"], "new": len(row["new"]),
                "top": top, "wall_s": row["wall_s"]}
        if "transfers" in row:
            t = row["transfers"]
            curve[-1]["transfers"] = {"sent": t["sent"], "accepted": t["accepted"]}
            line["transfers"] = {"sent": t["sent"], "accepted": t["accepted"], "refused": t["refused"], "had": t["had"]}
        print(json.dumps(line), flush=True)
        if g < a.generations - 1:
            libs.next_generation(scores, select)
    libs.close()
    final = libs.frequencies()
    summary = {"generations": a.generations, "decisions": sum(c["decisions"] for c in curve),
               "decisions_per_generation": round(float(np.mean([c["decisions"] for c in curve])), 1),
               "wall_s": round(time.perf_counter() - t_run, 1), "curve": curve, "timing": backend.timing,
               "final_library": dict(final.most_common()), "pool": len(libs.pool),
               "gateway": backend.stats.summary()}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    backend.close()
    print(json.dumps({k: summary[k] for k in ("generations", "decisions", "decisions_per_generation", "wall_s", "pool")}))


def make_transfer(a, libs):
    """The skill transfer of --transfer (None: off)."""
    if a.transfer == "off":
        return None
    triggers = []
    if a.transfer in ("model", "both"):
        triggers.append(ModelShares())
    if a.transfer in ("periodic", "both"):
        triggers.append(Periodic(every=a.transfer_every, pick="most_used"))
    accept = {"lru": LeastRecentlyUsed, "higher_score": HigherScore, "probability": lambda: Probability(a.accept_p)}[a.accept]()
    cache = {}

    def own_deliveries(agent: int) -> float:  # the robot's own deliveries in the episode so far (once per tick)
        ctrl = foragers.LAST[-1]
        if cache.get("tick") != (id(ctrl), ctrl.s.world.tick):
            cache["tick"], cache["v"] = (id(ctrl), ctrl.s.world.tick), ctrl.s.regions.deliveries()
        return float(cache["v"][agent])

    return SkillTransfer(libs, triggers=triggers, accept=accept, cooldown=a.transfer_cooldown, score=own_deliveries,
                         seed=a.seed)


def populations(a, pops: list) -> None:
    """Several populations (distribution, seed) as separate processes against the same servers, all at once."""
    import subprocess

    argv = sys.argv[1:]
    drop = {"--distribution", "--replicates", "--seed", "--out"}
    keep, k = [], 0
    while k < len(argv):  # the arguments without those set per population
        if argv[k] in drop:
            k += 1
            while k < len(argv) and not argv[k].startswith("--"):
                k += 1
            continue
        keep.append(argv[k])
        k += 1
    procs = []
    for d, seed in pops:
        out = Path(a.out) / f"{d}_seed{seed}"
        out.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, __file__, *keep, "--distribution", d, "--seed", str(seed), "--out", str(out)]
        procs.append((out, subprocess.Popen(cmd, stdout=open(out / "stdout.txt", "w"), stderr=subprocess.STDOUT)))
    for out, pr in procs:
        print(json.dumps({"population": out.name, "returncode": pr.wait()}), flush=True)


def nest_radius(n: int) -> float:
    """The nest radius murmind.bench.foraging gives n robots (nest_radius=0)."""
    from murmind.bench.foraging import start_positions

    return max(2.0, float(np.hypot(*start_positions(n).T).max()) + 0.3)


if __name__ == "__main__":
    main()
