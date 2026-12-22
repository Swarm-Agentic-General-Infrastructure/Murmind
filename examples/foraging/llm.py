"""A foundation model as the foraging controller: every robot asks a language model what to do next.

Importing this module registers the controller "llm" for the `foraging` benchmark. Its settings
(model servers, decision log, which skills are offered) are in `CONFIG`, set before a run:

    import llm
    llm.CONFIG.update(urls=["http://127.0.0.1:8021/v1"], model="Qwen/Qwen3-8B", log="decisions.jsonl")
    bench.run("foraging", {"controller": "llm", "distribution": "clustered"}, seed=1, device="cuda:0")

Wake events (murmind.cognition): a skill done or failed (search is done when a free seed comes into
sight, pick_up when the robot holds it), a free seed coming into sight while the robot holds nothing
(whatever skill it runs), a seed delivered (murmind.regions), a message from a robot within
`comm_range`, and a heartbeat (30 s, growing to 120 s while the robot keeps its skill).

Observation (all local): the robot's position in its home frame (path integration), whether it
carries a seed, the free seeds within `sense_range`, the site of its last pick-up with the free
seeds it saw there (its own odometry memory), its inbox and its memory. Offered tools: the
foraging skills explore, search, pick_up, bring_home and go_to_site (murmind.foraging; carrying home
and dropping the seed only as the composite bring_home, since an 8B model often forgot the drop when
offered carry_home, go_home and release as well), or whatever `CONFIG["offer"]` returns (for
example a murmind.skilllearn.SceneRetriever); messages go to the robots within radio range. Offered
playbooks (murmind.skillkit.PLAYBOOKS) are given in full after the skills in the system text.

The prompt is the user's choice; SYSTEM and `render` below are one simple version, the same for
every seed distribution. Runs with a real model are paced to wall time, so that the model's
latency is the robots' reaction time.
"""

from __future__ import annotations

import json
import math
import time

import numpy as np

from murmind import foraging, skillkit  # noqa: F401  (foraging registers the skills)
from murmind.bench.foraging import register_controller

BASE = ["explore", "search", "pick_up", "bring_home", "go_to_site"]

CONFIG = {
    "urls": [],  # OpenAI-compatible servers (vLLM replicas); empty: no model, the run fails
    "model": "Qwen/Qwen3-8B",
    "log": None,  # decision log path (JSON lines)
    "meta": {},  # written as the log's meta line (the scene descriptor for skill summarization)
    "offer": None,  # callable(agent, obs, event) -> tool names; None offers BASE
    "heartbeat": 30.0,
    "heartbeat_max": 120.0,
    "max_tokens": 200,
    "pace": True,  # simulated time follows wall time
    "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
}
LAST: list = []  # the controller of the latest run (to close it and read its statistics)

SYSTEM = """You control one foraging robot in a swarm of {n} identical robots. The nest is a disc of radius {nest:.1f} m at (0, 0). Seeds lie in a square arena around it, up to {half:.0f} m away in x and y. The swarm's goal: bring as many seeds as possible into the nest.

What you know is in the observation: your position in the home frame (from odometry; home is (0, 0), in meters), whether you carry a seed, the free seeds within {sense:.0f} m of you, the place where you last picked up a seed and how many other free seeds you saw there, messages from robots that were within {comm:.0f} m, and your own memory. You see nothing else.

Robots find seeds with search or explore, pick one up with pick_up, and deliver it with bring_home. You are woken when something happens: a skill finished or failed, a free seed came into sight, you delivered a seed, a message arrived, or some time passed. Decide what your robot does next.

Answer with one JSON object on one line, without spaces or line breaks between items:
{{"skill_calls": [{{"skill": <name>, "args": {{...}}, "timeout": <seconds, optional>}}], "messages": [{{"text": <short text>}}], "memory": {{<key>: <value>}}}}
- skill_calls: skills from the list below, run one after the other (the next starts when the previous one is done). An empty list keeps the current skill running.
- messages: optional, received by the robots within {comm:.0f} m of you now.
- memory: optional, facts to keep; they come back in your next observation.
A seed counts once it lies inside the nest and nobody holds it: bring_home carries it home and drops it (use tolerance {tol:.1f}).

Skills you can call:
{tools}"""

EVENTS = {"skill_done": "your skill '{skill}' is done", "skill_failed": "your skill '{skill}' failed",
          "timeout": "the timeout of your skill '{skill}' ran out", "message": "a message arrived",
          "heartbeat": "some time passed", "start": "the run starts", "invalid": "your last answer was rejected"}


def tool_lines(names: list[str]) -> list[str]:
    """One line per offered tool: name, model arguments with range and default, description."""
    out = []
    for s in skillkit.tools(names):
        args = []
        for k, p in s.params.items():
            if not getattr(p, "model", True):
                continue
            rng = ""
            if isinstance(p.low, (int, float)) and isinstance(p.high, (int, float)) and math.isfinite(p.low) and math.isfinite(p.high):
                rng = f" {p.low:g}..{p.high:g}"
            dflt = f" default {p.default:g}" if isinstance(p.default, (int, float)) else (" required" if p.default is None else "")
            if p.kind == "speed":
                continue  # the body's speed by default
            args.append(f"{k}{rng}{dflt}")
        out.append(f"- {s.tool}({', '.join(args)}): {s.description}")
    return out


def render(memory: dict, nest: float, holding):
    """The observation formatter: a short text from local readings only. `memory` holds each robot's
    odometry note of its last pick-up (written by the controller, not by the model); `holding(agent)`
    is the robot's gripper state."""

    def fmt(agent_id, event, obs) -> list[dict]:
        sens = obs.sensors or {}
        home = (sens.get("home") or [{}])[0]
        objs = sens.get("objects") or []
        carrying = holding(agent_id)
        free = [o for o in objs if o["holders"] == 0 and not o.get("held_by_me")]
        ev = event.to_dict()
        kind = ev["kind"]
        if kind == "sensed" and ev.get("event") == "delivered":
            what = "you delivered a seed to the nest"
        elif kind == "sensed" and ev.get("event") == "seed_seen":
            what = "a free seed came into sight"
        else:
            what = EVENTS.get(kind, kind).format(skill=obs.skill)
        x, y = home.get("est_x", 0.0), home.get("est_y", 0.0)
        lines = [f"time: {obs.time:.0f} s", f"event: {what}",
                 f"you: {'carrying a seed' if carrying else 'not carrying'}; skill {obs.skill} ({obs.skill_status})",
                 f"position: ({x:.1f}, {y:.1f}), {home.get('distance', 0.0):.1f} m from home"
                 + (", inside the nest" if home.get("distance", 99.0) < nest else "")]
        if free:
            lines.append(f"free seeds in sight: {len(free)}, nearest {min(o['range'] for o in free):.1f} m")
        else:
            lines.append("free seeds in sight: none")
        site = memory.get("site", {}).get(agent_id)
        if site is not None:
            lines.append(f"last pick-up: at ({site[0]:.1f}, {site[1]:.1f}), {site[2]} other free seeds in sight there, "
                         f"{obs.time - site[3]:.0f} s ago")
        else:
            lines.append("last pick-up: none yet")
        lines.append("inbox: " + (json.dumps([m.text for m in obs.inbox]) if obs.inbox else "empty"))
        lines.append("memory: " + json.dumps(obs.memory, separators=(",", ":")))
        if obs.last_error:
            lines.append(f"error in your last answer: {obs.last_error}")
        return [{"role": "user", "content": "\n".join(lines)}]

    return fmt


class LLMForagers:
    """Every robot is controlled by the model through murmind.cognition and a RemoteGateway."""

    def __init__(self, scene, p: dict, seed: int):
        from murmind.cognition import Cognition, CognitionConfig
        from murmind.comm import ChannelConfig, LocalChannel
        from murmind.inference import ModelController, RemoteGateway
        from murmind.models import JsonParser
        from murmind.records import DecisionLog

        c = CONFIG
        w = scene.world
        self.s, self.p = scene, p
        nest = scene.nest_radius
        tol = max(nest - 1.0, 0.5 * nest)
        offer = c["offer"] or (lambda a, o, e: list(BASE))
        self.offered = list(offer(0, None, None))  # the same for every robot and decision here (fixed scene)
        system = SYSTEM.format(n=w.n, nest=nest, half=p["half_size"], sense=p["sense_range"], comm=p["comm_range"], tol=tol,
                               tools="\n".join(tool_lines(self.offered)))
        pbs = [skillkit.PLAYBOOKS[x] for x in self.offered if x in skillkit.PLAYBOOKS]
        if pbs:  # playbooks offered in full: their text joins the stable part of the input
            from murmind.models import render_playbooks

            system += "\n\n" + render_playbooks([{"name": b.name, "description": b.description, "instructions": b.instructions}
                                                   for b in pbs])
        self.gateway = RemoteGateway(c["urls"], c["model"], system=system, max_concurrency=256, extra_body=c["extra_body"])
        self.memory = {"site": {}}
        ctrl = ModelController(self.gateway, render(self.memory, nest, lambda a: bool(w.objects.held.numpy()[a] >= 0)), max_tokens=c["max_tokens"],
                               parse=JsonParser(schema=True), name="llm")
        self.channel = LocalChannel(w.n, ChannelConfig(range=float(p["comm_range"])), seed=seed)
        deliveries = scene.regions

        def metrics(cog, a):  # outcome labels (observer side); never in the model input
            return {"delivered": float(deliveries.deliveries()[a])}

        log = DecisionLog(c["log"], metrics=metrics, meta=c["meta"]) if c["log"] else None
        sense = {"sense": p["sense_range"], "min_home": nest}
        self.cog = Cognition(w, [(np.arange(w.n), ctrl)],
                             CognitionConfig(heartbeat=c["heartbeat"], heartbeat_max=c["heartbeat_max"], cooldown=1.0,
                                             neighbor_change=1 << 30),
                             channel=self.channel, max_speed=float(p["speed"]) / 0.8,
                             sensors={"home": scene.home.describe, "objects": scene.objects.describe},
                             skill_defaults={"search": sense, "pick_up": sense}, log=log, offer=offer)
        self.cog.add_event_source(scene.regions.event_source(("delivered",)))
        self.saw = np.zeros(w.n, bool)
        self.cog.add_event_source(self.seed_seen)
        self.held_before = np.zeros(w.n, bool)
        self.t0 = None
        LAST.append(self)

    def seed_seen(self, now: float) -> list:
        """Event source: robots that hold nothing and now see a free seed after seeing none."""
        s = self.s
        free = ((s.objects.read("id") >= 0) & (s.objects.read("holders") == 0)).any(1)
        free &= s.world.objects.held.numpy() < 0
        new = np.flatnonzero(free & ~self.saw)
        self.saw = free
        return [(new, {"event": "seed_seen"})] if len(new) else []

    def __call__(self) -> None:
        s, w = self.s, self.s.world
        self.s.messages = self.channel.stats["messages"]
        held = w.objects.held.numpy() >= 0
        got = np.flatnonzero(held & ~self.held_before)
        if len(got):  # odometry note at each pick-up: where, and how many other free seeds were in sight
            home = s.home.read("pos")
            ids, hold = s.objects.read("id"), s.objects.read("holders")
            free = ((ids >= 0) & (hold == 0)).sum(1)
            for a in got.tolist():
                self.memory["site"][a] = (float(home[a, 0]), float(home[a, 1]), int(free[a]), float(w.time))
        self.held_before = held
        if CONFIG["pace"]:
            if self.t0 is None:
                self.t0 = time.perf_counter() - w.time
            ahead = w.time - (time.perf_counter() - self.t0)
            if ahead > 0:
                time.sleep(ahead)

    def close(self) -> dict:
        stats = {"cognition": self.cog.stats, "gateway": self.gateway.stats.summary(), "servers": self.gateway.server_summary(),
                 "channel": self.channel.stats}
        self.cog.close()
        self.gateway.close()
        return stats


register_controller("llm", LLMForagers)
