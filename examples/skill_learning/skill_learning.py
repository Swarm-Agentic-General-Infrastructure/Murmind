"""Skills summarized from experience, checked, evaluated, kept and offered by scene.

Three loops with murmind.skilllearn:

environments  Traits evolved where food stays put and where it moves every 60 s
              (examples/evolution, --env field) are summarized into one FORAGE preset per
              environment, validated, and evaluated in both environments: in a swarm with
              the random ancestral traits, half the agents switch to the preset, offspring
              inherit their parent's parameters, and the metric is the share of the
              population descended from the switched half. A preset is admitted where it wins. Model agents
              are then offered skills by scene: each gets the preset of its own environment.
composite     Model agents (mock) lead a flock to a goal while every decision and skill
              outcome is logged. Frequent successful decision sequences become a composite
              skill (and a mock LLM proposes one from a prompt), which is evaluated by A/B
              against the baseline skill set and admitted if it saves decisions without
              losing the goal.
playbook      From the same kind of logs and their outcomes, a mock LLM proposes playbooks
              (guidance on when to use the skills and messages, no new skill). They are
              validated (one is rejected by the locality check), evaluated by A/B with the
              playbook offered in full and progressively (read_skill), admitted, offered by
              scene and exported as Agent Skills folders (SKILL.md).

    python examples/skill_learning/skill_learning.py environments --genomes dev/runs/field/sweep --seeds 1 2 3
    python examples/skill_learning/skill_learning.py composite --seeds 1 2 3
    python examples/skill_learning/skill_learning.py playbook --seeds 1 2 3
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile

import numpy as np

from murmind import AgentSpec, Skill, World, WorldConfig, skillkit
from murmind.bench.core import Episode
from murmind.cognition import Cognition, CognitionConfig
from murmind.inference import Gateway, MockBackend, ModelController, ServerModel, default_prompt
from murmind.models import JsonParser
from murmind.records import DecisionLog
from murmind.skilllearn import (BetterThanBaseline, LLMSummarizer, PlaybookRules, PresetMiner, SceneRetriever, SequenceMiner,
                                SkillLibrary, evaluate, run_arm, from_genomes, from_log)

SCENES = {"fixed": {"food_size_m": 10, "food_change_s": 0}, "moving": {"food_size_m": 10, "food_change_s": 60}}


# ---- environments: evolved traits -> presets -> evaluation -> retrieval by scene ---------------------
def name_preset(spec, values, scene, info):
    """The user's naming rule: words for what the traits do."""
    if values["speed"] < 0.3 and values["cohere"] > values["align"]:
        return "settle_and_aggregate", ("Forage slowly and stay close to others where there is food: "
                                        f"speed {values['speed']:.2f}, cohesion {values['cohere']:.2f}, alignment {values['align']:.2f}.")
    if values["align"] > 0.5 and values["speed"] > 0.3:
        return "travel_with_the_food", ("Forage on the move, fast and spread out, following the food as it shifts: "
                                        f"speed {values['speed']:.2f}, alignment {values['align']:.2f}, cohesion {values['cohere']:.2f}.")
    return f"forage_{len(values)}", "Forage with evolved traits."


def forage_episode(minutes: float, n0: int = 2000, half: float = 50.0):
    """A/B episode: a swarm with random FORAGE traits (the ancestors of the evolution runs) in which half the
    agents switch to the arm's newest skill (baseline arm: nobody switches). Offspring inherit their parent's
    parameters (no mutation); the metric is the share of the population descended from that half."""
    from murmind.ecology import EcologyConfig, random_resources
    from murmind.environment import Environment
    from murmind.evolution import Lifecycle, forage_genome

    def make(scene: dict, skills: list, seed: int, device: str) -> Episode:
        rng = np.random.default_rng(seed)
        nmax = 3 * n0
        res = random_resources(half, 8000.0, scene["food_size_m"], scene["food_change_s"] or None, 0.25, 4.0, seed=seed)
        world = World(WorldConfig(half_size=half, seed=seed, device=device, ecology=EcologyConfig()),
                      AgentSpec(pos=rng.uniform(-0.95 * half, 0.95 * half, (nmax, 2)), radius=0.15, k_nearest=7, sense_radius=3.0),
                      Environment(resources=res))
        rows = np.zeros((nmax, 8), np.float32)
        rows[:n0] = forage_genome().random(n0, rng)  # the ancestral swarm: random FORAGE traits, as evolution starts
        if skills:
            rows[: n0: 2] = skillkit.get(skills[-1]).row()
        world.assign_skills(np.full(nmax, int(Skill.FORAGE)), rows)
        world.kill(np.arange(n0, nmax))
        births = tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False).name
        life = Lifecycle(world, forage_genome(0.0), log_path=births, seed=seed)
        lineage = np.zeros(nmax, bool)
        lineage[: n0: 2] = True
        reader = open(births)

        def sample():
            life._log.flush()
            for line in reader:  # births in order: a child belongs to its parent's lineage
                b = json.loads(line)
                lineage[b["child"]] = lineage[b["parent"]]
            alive = world.alive.numpy().astype(bool)
            return {"alive": int(alive.sum()), "share": float(lineage[alive].mean()) if alive.any() else 0.0}

        def close():
            life.close()
            reader.close()
            os.unlink(births)

        return Episode(world, minutes * 60, sample, lambda s: {"share": s[-1]["share"], "alive": s[-1]["alive"]},
                       close=close, info={"scene": scene})

    return make


def forage_mock(respond_skill):
    """A mock model for the retrieval check: calls the library skill it is offered (the last one listed)."""

    def respond(prompt: str) -> str:
        offered = json.loads(prompt)["observation"].get("skills") or ["flock"]
        return json.dumps({"skill_calls": [{"skill": respond_skill(offered)}]})

    return respond


def environments(args) -> None:
    lib = SkillLibrary()
    files = {"fixed": "g_L10_T0.npz", "moving": "g_L10_T60.npz"}
    miner = PresetMiner(k=1, namer=name_preset)
    for env, f in files.items():
        ev = from_genomes(os.path.join(args.genomes, f), skill="forage", scene=SCENES[env])
        for p in miner(ev):
            e = lib.add(p)
            print(json.dumps({"proposal": p.name, "scene": p.scene, "values": p.definition["values"], "status": e.status,
                              "share_of_population": p.provenance["evidence"]["share"]}), flush=True)
    cands = [e.proposal for e in lib.with_status("candidate")]
    results = evaluate(cands, forage_episode(args.minutes), [SCENES["fixed"], SCENES["moving"]], args.seeds, "share",
                       rule=BetterThanBaseline(margin=0.2), device=args.device, sample_every=60.0)
    for r in results:
        lib.add_eval(r)
        print(json.dumps({"skill": r.proposal, "scene": r.scene, "baseline": r.baseline.to_dict()["mean"],
                          "baseline_ci95": r.baseline.to_dict()["ci95"], "candidate": r.candidate.to_dict()["mean"],
                          "candidate_ci95": r.candidate.to_dict()["ci95"], "admitted": r.admitted}), flush=True)
    for e in list(lib):
        lib.admit(e.name)
    print(json.dumps({"library": lib.table()}), flush=True)
    lib.save(args.library)

    # model agents are offered skills by scene: 2000 foragers, 100 of them asking a (mock) model
    for env, scene in SCENES.items():
        retriever = SceneRetriever(lib, scene=scene, k=1)
        log = os.path.join(tempfile.gettempdir(), f"skill_learning_{env}.jsonl")
        world = forage_episode(1.0)(scene, [], args.seeds[0], args.device).world
        ids = np.arange(0, 2000, 20)
        gw = Gateway(MockBackend(forage_mock(lambda offered: offered[-1])))
        ctrl = ModelController(gw, lambda i, e, o: default_prompt(i, e, o), parse=JsonParser(schema=True))
        cog = Cognition(world, [(ids, ctrl)], CognitionConfig(heartbeat=10.0), gateway=gw, max_speed=1.0,
                        log=DecisionLog(log, meta={"scene": scene}), offer=retriever)
        world.step(int(30 * world.cfg.physics_hz))
        world.sync()
        cog.close()
        ev = from_log(log)
        lib.observe(ev, time=world.time)
        sk = world.skill.numpy()[ids]
        print(json.dumps({"scene": scene, "offered": retriever(0), "called": {k: u.calls for k, u in ev.usage.items()},
                          "running_forage": int((sk == int(Skill.FORAGE)).sum()), "model_agents": len(ids)}), flush=True)


# ---- composite: decision logs -> sequences -> composite -> A/B -> library -----------------------------
FLOCK = [1.0, 0.05, 0.05, 0.4, 0.5, 0.05, 2.0]


RELAY = "each time you wake"  # the mock model's reading of a playbook: this phrase means "send the goal at every decision"


def playbook_reaction(q: dict, base_answer: str) -> str:
    """How the mock model follows playbooks. Shown in full (or read with read_skill), a playbook that says to pass
    the goal on each time it wakes makes it send its goal at every decision, not only the first time and on
    heartbeats; it remembers that it read it. Offered by name only, it asks to read the ones it has not read."""
    mem = q["observation"]["memory"]
    texts = [p.get("instructions", "") for p in q.get("playbooks", [])] + list((q.get("playbook_text") or {}).values())
    d = json.loads(base_answer)
    relay = mem.get("relay") or any(RELAY in t for t in texts)
    unread = [p["name"] for p in q.get("playbooks", []) if "instructions" not in p and p["name"] not in mem.get("read", [])]
    if unread:
        d["read_skill"] = unread
        d["memory"] = {**(d.get("memory") or {}), "read": mem.get("read", []) + unread}
    if relay:
        d["memory"] = {**(d.get("memory") or {}), "relay": True}
        goal = (d.get("memory") or {}).get("goal") or mem.get("goal")
        if goal is not None and not d.get("messages"):
            d["messages"] = [{"text": f"goal {goal[0]:.1f} {goal[1]:.1f}"}]
    return json.dumps(d)


def informed_mock(goal_r: float, rng):
    """The informed-flock mock model; when it is offered a composite that starts with navigate_to, informed
    agents call it with their goal instead of leading waypoint by waypoint. It follows playbooks as in
    `playbook_reaction`."""
    from murmind.bench.informed import mock_model

    base = mock_model(goal_r, rng, 0.0)

    def respond(prompt: str) -> str:
        q = json.loads(prompt)
        if "playbooks" in q:
            return playbook_reaction(q, base(prompt))
        o = q["observation"]
        goal = o["memory"].get("goal")
        comp = [skillkit.REGISTRY[s] for s in o.get("skills", []) if isinstance(skillkit.REGISTRY.get(s), skillkit.Composite)
                and skillkit.get(skillkit.REGISTRY[s].steps[0].skill).name == "navigate"]
        if not comp or goal is None or np.hypot(*(np.array(goal) - o["self"]["position"])) < goal_r:
            return base(prompt)
        fill = {"x": goal[0], "y": goal[1], "speed": 0.6, "tolerance": 0.5 * goal_r}
        args = {v[1:]: fill.get(k, 0.0) for k, v in comp[0].steps[0].args.items() if isinstance(v, str) and v.startswith("$")}
        d = json.loads(base(prompt))
        d["skill_calls"] = [{"skill": comp[0].tool, "args": args}]
        return json.dumps(d)

    return respond


def informed_episode(seconds: float, n: int = 500, models: int = 60, log_dir: str | None = None):
    from murmind.comm import ChannelConfig, LocalChannel

    def make(scene: dict, skills: list, seed: int, device: str) -> Episode:
        rng = np.random.default_rng(seed)
        r0 = np.sqrt(n / np.pi)
        half = max(4.0 * r0, 40.0)
        start, goal = np.array([-0.55, -0.55]) * half, np.array([0.55, 0.55]) * half
        goal_r = 0.15 * half
        a, rad = rng.uniform(0, 2 * np.pi, n), r0 * np.sqrt(rng.uniform(0, 1, n))
        world = World(WorldConfig(half_size=half, seed=seed, device=device),
                      AgentSpec(pos=start + np.c_[rad * np.cos(a), rad * np.sin(a)], radius=0.15, k_nearest=7,
                                sense_radius=3.0, turn_rate=3.0))
        world.set_skill(slice(None), Skill.FLOCK, FLOCK)
        ids = rng.choice(n, models, replace=False)
        gw = Gateway(MockBackend(informed_mock(goal_r, rng), ServerModel()))
        ctrl = ModelController(gw, lambda i, e, o: default_prompt(i, e, o), max_tokens=96)
        log = None
        if log_dir:
            def progress(cog, k):  # outcome label only (observer side); never in the model input
                return {"to_goal": -float(np.linalg.norm(cog._full_state()["pos"][k] - goal))}
            log = DecisionLog(os.path.join(log_dir, f"informed_s{seed}.jsonl"), metrics=progress, meta={"scene": scene})
        playbooks = [s for s in skills if s in skillkit.PLAYBOOKS]  # the arm's playbook, if any, is offered
        cog = Cognition(world, [(ids, ctrl)], CognitionConfig(heartbeat=scene.get("heartbeat_s", 30.0),
                                                              playbooks=scene.get("playbooks", "full")), gateway=gw,
                        channel=LocalChannel(n, ChannelConfig(range=3.0, delay=0.2, drop=0.1), seed=seed),
                        max_speed=0.6, skill_defaults={"flock": FLOCK}, log=log,
                        offer=lambda a, o, e: [s.tool for s in skillkit.tools()] + playbooks)
        for i in ids[: int(0.3 * models)]:
            cog.memory[i]["goal"] = [float(goal[0]), float(goal[1])]

        def sample():
            d = np.linalg.norm(world.pos.numpy()[:, :2] - goal, axis=1)
            know = np.mean([cog.memory[i].get("goal") is not None for i in ids])
            return {"at_goal": float(np.mean(d < goal_r)), "decisions": cog.stats["decisions"], "know_goal": float(know),
                    "messages": cog.channel.stats["messages"]}

        def summarize(s):
            per_min = models * s[-1]["t"] / 60
            return {"at_goal": s[-1]["at_goal"], "decisions_per_agent_min": s[-1]["decisions"] / per_min,
                    "know_goal": s[-1]["know_goal"], "messages_per_agent_min": s[-1]["messages"] / per_min}

        return Episode(world, seconds, sample, summarize, close=cog.close, info={"scene": scene})

    return make


def progressed(o: dict) -> bool | None:
    """The user's success label: a call succeeded if it finished or brought the agent closer to the goal; it failed
    if its skill failed; otherwise it is undecided."""
    if o["status"] == "failed":
        return False
    return True if o["status"] == "done" or o.get("delta", {}).get("to_goal", 0.0) > 0.5 else None


def mock_summarizer_llm(prompt: str) -> str:
    """Stands in for a model that reads the evidence prompt: proposes 'drive there, then flock' if both skills
    were used successfully."""
    ev = json.loads(prompt[prompt.index("Experience (JSON):") + 18: prompt.index("Answer with")])
    ok = {s["skill"] for s in ev["skills"] if (s["success_rate"] or 0) > 0.5}
    if not {"navigate_to", "flock"} <= ok:
        return '{"skills": []}'
    return json.dumps({"skills": [{"kind": "composite", "name": "go_to_then_flock",
                                   "description": "Drive to (x, y) at the given speed; when there, flock with the neighbors.",
                                   "definition": {"steps": [{"skill": "navigate_to", "args": {"x": "$x", "y": "$y", "speed": "$speed", "tolerance": 3.0},
                                                             "timeout": 120, "on_timeout": "next"}, {"skill": "flock"}],
                                                  "params": {"x": {"low": "-half_size", "high": "half_size"},
                                                             "y": {"low": "-half_size", "high": "half_size"},
                                                             "speed": {"low": 0.0, "high": 0.6, "default": 0.6, "kind": "speed"}}}}]})


class FewerDecisions:
    """Admission rule of this example: fewer decisions (CIs apart), and at most 0.05 less of the swarm at the goal."""

    def __init__(self, at_goal: dict):
        self.at_goal = at_goal  # proposal -> (baseline mean, candidate mean)

    def __call__(self, r) -> bool:
        b, c = self.at_goal.get(r.proposal, (0.0, 0.0))
        return BetterThanBaseline()(r) and c >= b - 0.05

    def __str__(self) -> str:
        return "fewer decisions (CIs apart), at_goal not lower by more than 0.05"


def composite(args) -> None:
    scene = {"task": "informed_flock", "n": 500, "heartbeat_s": 30.0}
    logs = tempfile.mkdtemp()
    make = informed_episode(args.seconds, log_dir=logs)
    run_arm(make, scene, [], args.seeds, "at_goal", args.device, name="experience")  # runs with the current skills, logged
    ev = None
    for s in args.seeds:
        e = from_log(os.path.join(logs, f"informed_s{s}.jsonl"), success=progressed)
        ev = e if ev is None else ev.merge(e)
    print(json.dumps({"evidence": {k: {"calls": u.calls, "success_rate": round(u.success_rate or 0, 3)} for k, u in ev.usage.items()},
                      "scene": ev.scene}), flush=True)

    lib = SkillLibrary()
    llm = LLMSummarizer(Gateway(MockBackend(mock_summarizer_llm)), model="mock-summarizer")
    for p in SequenceMiner(lengths=(2,), min_support=10)(ev) + llm(ev):
        e = lib.add(p, bounds={"half_size": 60.0, "max_speed": 0.6})
        print(json.dumps({"proposal": p.name, "by": p.provenance["summarizer"], "steps": p.definition["steps"],
                          "evidence": p.provenance.get("evidence"), "status": e.status, "notes": e.notes}), flush=True)
    cands = [e.proposal for e in lib.with_status("candidate")]
    plain = informed_episode(args.seconds)
    goal = evaluate(cands, plain, [scene], args.seeds, "at_goal", device=args.device)
    rule = FewerDecisions({r.proposal: (r.baseline.mean, r.candidate.mean) for r in goal})
    dec = evaluate(cands, plain, [scene], args.seeds, "decisions_per_agent_min", higher=False, rule=rule, device=args.device)
    for g, r in zip(goal, dec):
        lib.add_eval(r)
        print(json.dumps({"skill": r.proposal, "at_goal": [g.baseline.to_dict()["mean"], g.candidate.to_dict()["mean"]],
                          "decisions_per_agent_min": [r.baseline.to_dict()["mean"], r.baseline.to_dict()["ci95"],
                                                      r.candidate.to_dict()["mean"], r.candidate.to_dict()["ci95"]],
                          "admitted": r.admitted}), flush=True)
    for e in list(lib):
        lib.admit(e.name)
    print(json.dumps({"library": lib.table()}), flush=True)
    lib.save(args.library)


# ---- playbook: decision logs + outcomes -> playbooks -> A/B (full and progressive) -> library -> SKILL.md --------
def mock_playbook_llm(prompt: str) -> str:
    """Stands in for a model that reads the playbook prompt: when few model agents ended up knowing the goal and
    few messages were sent per decision, it proposes passing the goal on at every decision; it also proposes a
    playbook that names a place in world coordinates, which the locality check rejects."""
    out = json.loads(prompt[prompt.index("Outcomes (JSON):") + 16: prompt.index("Answer with")])
    if out["know_goal"] > 0.8 or out["messages_per_decision"] > 0.5:
        return '{"skills": []}'
    return json.dumps({"skills": [
        {"kind": "playbook", "name": "relay_the_goal",
         "description": "Pass the goal on to nearby robots whenever you know it. Use when you have a goal in memory or "
                        "a neighbor told you one.",
         "definition": {"uses": ["navigate_to", "flock", "send_message"], "instructions": (
             f"1. If your memory holds a goal, or a message told you one, send it {RELAY}, with `send_message`, as the "
             "text \"goal X Y\" with the numbers you know.\n"
             "2. Keep leading towards it with `navigate_to` while you are far from it, and `flock` once you are there.\n"
             "3. Robots that do not know the goal learn it only from you, so do not wait for a heartbeat to repeat it.")}},
        {"kind": "playbook", "name": "head_for_the_center",
         "description": "Gather the swarm in the middle of the arena.",
         "definition": {"uses": ["navigate_to"], "instructions": "Drive to (0, 0) with `navigate_to` and wait there for the whole swarm."}}]})


def playbook(args) -> None:
    scene = {"task": "informed_flock", "n": 500, "heartbeat_s": 30.0}
    logs = tempfile.mkdtemp()
    make = informed_episode(args.seconds, log_dir=logs)
    exp = run_arm(make, scene, [], args.seeds, lambda r: r["result"]["know_goal"], args.device, name="experience")
    ev = None
    for s in args.seeds:
        e = from_log(os.path.join(logs, f"informed_s{s}.jsonl"), success=progressed)
        ev = e if ev is None else ev.merge(e)
    outcomes = {"know_goal": round(exp.mean, 3), "messages_per_decision": round(ev.decisions["messages"] / ev.decisions["decisions"], 3),
                **ev.decisions}
    print(json.dumps({"evidence": ev.decisions, "outcomes": outcomes}), flush=True)

    lib = SkillLibrary()
    llm = LLMSummarizer(Gateway(MockBackend(mock_playbook_llm)), mode="playbooks", outcomes=outcomes, model="mock-summarizer")
    for p in llm(ev):
        e = lib.add(p, playbook=PlaybookRules(strict_locality=True))
        print(json.dumps({"proposal": p.name, "kind": p.kind, "status": e.status, "notes": e.notes}), flush=True)
    cands = [e.proposal for e in lib.with_status("candidate")]
    plain = informed_episode(args.seconds)
    scenes = [{**scene, "playbooks": "full"}, {**scene, "playbooks": "progressive"}]
    rows: dict = {}

    def know_goal(r):  # the admission metric; the other numbers of each episode are kept for the report
        rows.setdefault((r["task"], r["scene"]["playbooks"]), []).append(r["result"])
        return r["result"]["know_goal"]

    def mean(arm, mode, key):
        return round(float(np.mean([x[key] for x in rows[(arm, mode)]])), 3)

    for r in evaluate(cands, plain, scenes, args.seeds, know_goal, device=args.device):
        lib.add_eval(r)
        mode = r.scene["playbooks"]
        print(json.dumps({"playbook": r.proposal, "offered": mode,
                          "know_goal": [r.baseline.to_dict()["mean"], r.baseline.to_dict()["ci95"], r.candidate.to_dict()["mean"],
                                        r.candidate.to_dict()["ci95"]],
                          **{k: [mean("baseline", mode, k), mean(r.proposal, mode, k)]
                             for k in ("at_goal", "messages_per_agent_min", "decisions_per_agent_min")},
                          "admitted": r.admitted}), flush=True)
    for e in list(lib):
        lib.admit(e.name)
    print(json.dumps({"library": lib.table()}), flush=True)
    lib.save(args.library)
    folders = lib.export_skills(args.skills_dir)
    print(json.dumps({"exported": folders, "imported_back": [e.name for e in SkillLibrary().import_skills(args.skills_dir)]}),
          flush=True)
    retriever = SceneRetriever(lib, scene=scene, k=0, k_playbooks=1)
    print(json.dumps({"offered_by_scene": retriever(0)[-1]}), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["environments", "composite", "playbook"])
    ap.add_argument("--genomes", default="dev/runs/field/sweep", help="environments: folder with g_L10_T0.npz and g_L10_T60.npz")
    ap.add_argument("--minutes", type=float, default=15.0, help="environments: length of each evaluation episode")
    ap.add_argument("--seconds", type=float, default=240.0, help="composite: length of each episode")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--library", default="skills.jsonl")
    ap.add_argument("--skills-dir", default="skills", help="playbook: where the SKILL.md folders go")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    {"environments": environments, "composite": composite, "playbook": playbook}[args.part](args)


if __name__ == "__main__":
    main()
