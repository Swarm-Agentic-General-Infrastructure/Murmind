"""Model-controlled foragers whose skill libraries evolve: the controller, its prompt and a mock model.

Importing this module registers the foraging controller "evolving" (murmind.bench.foraging). Its
settings are in CONFIG, set before each episode: the backend (shared by all episodes), the per-agent
skill libraries (murmind.skilllearn.SkillLibraries, whose `offer` gives each robot the base skills
and then its own), the decision log and the wake settings.

Wake events (murmind.cognition): a skill done or failed (search is done when a free seed comes into
sight, pick_up when the robot holds it, bring_home when it has dropped the seed at home), a seed
delivered (murmind.regions), a free seed coming into sight while the robot carries nothing, a
message, optionally a change in the number of neighbors (an encounter), and a long fallback
heartbeat. A plan or a composite skill runs to its end without waking the model.

Model input (Formatter): the system message holds everything that is the same for every robot and
decision (the task, the answer format, the base skills); the user message starts with the robot's
own learned skills and playbooks (the same text for robots with the same library) and ends with
the observation. A server with prefix caching (vLLM) reuses the shared part.

Skill transfer (CONFIG["transfer"], a murmind.skilllearn.SkillTransfer): robots also pass learned
skills to their neighbors over the local channel. With model shares, SHARE_SYSTEM is added to the
system message, the observation lists the robot's shareable skills, and the mock model sends its
longest learned skill to the robots around it after each delivery. Skills received since the last
wake are listed in the observation.

The prompt is the user's choice; SYSTEM and Formatter are one simple version. `mock_model` stands in
for a language model when no server is used: it reads the same text and answers with the
site-fidelity behaviour of examples/foraging/rules.py, and calls the longest learned skill it is
offered that starts with the skill it would call anyway.
"""

from __future__ import annotations

import json
import math
import re
import time

import numpy as np

from murmind import foraging, genes, skillkit  # noqa: F401  (foraging registers the skills)
from murmind.bench.foraging import register_controller
from murmind.models import ModelInput, render_playbooks
from murmind.skilllearn import leaf_skills

BASE = ["explore", "search", "pick_up", "bring_home", "go_to_site"]

CONFIG = {
    "backend": None,  # a ModelBackend (FunctionBackend with mock_model, RemoteGateway), shared by the episodes
    "libraries": None,  # murmind.skilllearn.SkillLibraries; None offers BASE to everyone
    "transfer": None,  # murmind.skilllearn.SkillTransfer over the libraries, or None (no skills sent between robots)
    "log": None,  # a murmind.records.DecisionLog (rows in memory) or None
    "heartbeat": 60.0,  # fallback wake [s]
    "encounter": 0,  # wake when the neighbor count changed by this much (0: never)
    "max_tokens": 160,
    "pace": False,  # follow wall time (a real server without a latency model)
}
LAST: list = []

SYSTEM = """You control one foraging robot in a swarm of {n} identical robots. The nest is a disc of radius {nest:.1f} m at (0, 0). Seeds lie in a square arena around it, up to {half:.0f} m away in x and y. The goal: bring as many seeds as possible into the nest.

What you know is in the observation: your position in the home frame (from odometry; home is (0, 0), in meters), whether you carry a seed, the free seeds within {sense:.0f} m of you, the place where you last picked up a seed and how many other free seeds you saw there, messages from robots that were within {comm:.0f} m, and your own memory. You see nothing else.

You are woken when something happens: a skill finished or failed, a free seed came into sight, you delivered a seed, a message arrived, or a long time passed. Decide what your robot does next.

Answer with one JSON object on one line:
{{"skill_calls": [{{"skill": <name>, "args": {{...}}, "timeout": <seconds, optional>}}], "messages": [{{"text": <short text>}}], "memory": {{<key>: <value>}}}}
- skill_calls: skills from the lists below, run one after the other. An empty list keeps the current skill running.
- messages: optional, received by the robots within {comm:.0f} m of you now.
- memory: optional, facts to keep; they come back in your next observation.
A seed counts once it lies inside the nest and nobody holds it: bring_home carries it home and drops it (use tolerance {tol:.1f}).

Skills every robot has:
{tools}"""

SHARE_SYSTEM = """
You can send one of your learned skills to the robots within {comm:.0f} m of you: add "share_skill": [{{"skill": <name>}}] to your answer, with a name from "shareable skills" in the observation. A robot that accepts it can use it from its next decision on."""

EVENTS = {"skill_done": "your skill '{skill}' is done", "skill_failed": "your skill '{skill}' failed",
          "timeout": "the timeout of your skill '{skill}' ran out", "message": "a message arrived",
          "heartbeat": "some time passed", "start": "the run starts", "invalid": "your last answer was rejected",
          "neighbors": "the robots around you changed"}


def tool_lines(names: list[str]) -> list[str]:
    """One line per tool: name, model arguments with range and default, description (registration order)."""
    out = []
    for s in skillkit.tools(names):
        args = []
        for k, p in s.params.items():
            if not getattr(p, "model", True) or p.kind == "speed":
                continue
            rng = ""
            if isinstance(p.low, (int, float)) and isinstance(p.high, (int, float)) and math.isfinite(p.low) \
                    and math.isfinite(p.high):
                rng = f" {p.low:g}..{p.high:g}"
            dflt = f" default {p.default:g}" if isinstance(p.default, (int, float)) else (" required" if p.default is None else "")
            args.append(f"{k}{rng}{dflt}")
        if genes.structured(s.name):  # a gene with regulated blocks: its one-line form
            out.append(f"- {genes.line(s.name)}")
            continue
        out.append(f"- {s.tool}({', '.join(args)}): {s.description}")
    return out


class Formatter:
    """Chat input with the shared part first: system (task, format, base skills), then the robot's own skills and
    playbooks, then its observation. `memory` holds each robot's odometry note of its last pick-up (written by the
    controller); `holding(agent)` is its gripper state."""

    def __init__(self, system: str, base: list[str], memory: dict, nest: float, holding):
        self.system, self.base, self.memory, self.nest, self.holding = system, base, memory, nest, holding

    def __call__(self, agent_id, event, obs) -> ModelInput:
        own = [s for s in (obs.skills or []) if s not in self.base]
        parts = []
        if own:
            parts.append("Your learned skills:\n" + "\n".join(tool_lines(own)))
        if obs.playbooks:
            parts.append(render_playbooks(obs.playbooks))
        parts.append(self.observation(agent_id, event, obs))
        user = "\n\n".join(parts)
        return ModelInput(text=user, messages=[{"role": "system", "content": self.system}, {"role": "user", "content": user}])

    def observation(self, agent_id, event, obs) -> str:
        sens = obs.sensors or {}
        home = (sens.get("home") or [{}])[0]
        objs = sens.get("objects") or []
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
                 f"you: {'carrying a seed' if self.holding(agent_id) else 'not carrying'}; skill {obs.skill} ({obs.skill_status})",
                 f"position: ({x:.1f}, {y:.1f}), {home.get('distance', 0.0):.1f} m from home"
                 + (", inside the nest" if home.get("distance", 99.0) < self.nest else "")]
        lines.append(f"free seeds in sight: {len(free)}, nearest {min(o['range'] for o in free):.1f} m" if free
                     else "free seeds in sight: none")
        site = self.memory.get("site", {}).get(agent_id)
        lines.append(f"last pick-up: at ({site[0]:.1f}, {site[1]:.1f}), {site[2]} other free seeds in sight there, "
                     f"{obs.time - site[3]:.0f} s ago" if site is not None else "last pick-up: none yet")
        lines.append("inbox: " + (json.dumps([m.text for m in obs.inbox]) if obs.inbox else "empty"))
        if obs.skills_received:
            lines.append("skills received: " + ", ".join(f"{r['skill']} from {r['from']}" for r in obs.skills_received))
        if obs.shareable:
            lines.append("shareable skills: " + ", ".join(obs.shareable))
        lines.append("memory: " + json.dumps(obs.memory, separators=(",", ":")))
        if obs.last_error:
            lines.append(f"error in your last answer: {obs.last_error}")
        return "\n".join(lines)


# ---- a mock model ----------------------------------------------------------------------------------------
def first_base(name: str) -> str:
    """The base skill a learned skill starts with: the first step of composites, down to a base skill (a preset:
    the skill it presets)."""
    for _ in range(skillkit.MAX_DEPTH + 1):
        if name in BASE:
            return name
        s = skillkit.get(name)
        if not isinstance(s, skillkit.Composite):
            return s.runs.tool or s.runs.name
        name = s.steps[0].skill
    return name


def mock_model(nest_radius: float, half_size: float):
    """A stand-in for a language model: reads the text input, answers JSON (site fidelity, recruitment, and the
    longest offered learned skill that starts with the skill it would call). Deterministic in its input."""
    tol = max(nest_radius - 1.0, 0.5 * nest_radius)
    search = ("search", {"step": 1.0, "mu": 2.0, "max_leg": half_size}, None)
    local = ("search", {"step": 0.3, "mu": 3.0, "max_leg": 2.0}, 30)
    learned_re = re.compile(r"^- ([a-z][a-z0-9_]*)\(", re.M)

    def answer(text: str) -> dict:
        own_block = text.split("\n\n")[0] if text.startswith("Your learned skills:") else ""
        own = learned_re.findall(own_block)
        f = dict(line.split(": ", 1) for line in text.split("\n") if ": " in line and not line.startswith("- "))
        ev, me = f.get("event", ""), f.get("you", "")
        carrying = me.startswith("carrying")
        m = re.search(r"skill (\S+) \((\w+)\)", me)
        skill, status = (m.group(1), m.group(2)) if m else ("", "")
        seeds = f.get("free seeds in sight", "none")
        n_free = 0 if seeds.startswith("none") else int(seeds.split(",")[0])
        site = re.match(r"at \((-?[\d.]+), (-?[\d.]+)\), (\d+) other", f.get("last pick-up", ""))
        inbox = json.loads(f.get("inbox", "[]")) if f.get("inbox", "empty") != "empty" else []
        mem = json.loads(f.get("memory", "{}"))
        retried = "error in your last answer" in f
        shareable = [x for x in f.get("shareable skills", "").split(", ") if x]

        call, msgs, memory, share = None, [], None, None
        if carrying and skill not in ("bring_home", "carry_home"):
            call = ("bring_home", {"tolerance": tol}, None)
        elif carrying:
            return {"skill_calls": []}
        elif ev == "you delivered a seed to the nest" or (skill == "release" and status == "done"):
            if shareable and not retried:  # tell the robots around: the longest learned skill
                share = max(shareable, key=lambda s: (len(leaf_skills(s)), s))
            if site and int(site.group(3)) >= 1:
                x, y, k = float(site.group(1)), float(site.group(2)), int(site.group(3))
                call = ("go_to_site", {"x": x, "y": y}, 90)
                if k >= 2:
                    msgs = [{"text": f"site {x:.1f} {y:.1f} {k}"}]
            else:
                call = search
        elif inbox and skill in ("search", "explore") and not mem.get("site"):
            w = inbox[0].split()
            if len(w) >= 3 and w[0] == "site":
                call, memory = ("go_to_site", {"x": float(w[1]), "y": float(w[2])}, 90), {"site": [float(w[1]), float(w[2])]}
        if call is None:
            if n_free and skill != "pick_up":
                call = ("pick_up", {}, None)
            elif skill == "search" and status == "done":
                call = ("pick_up", {}, None)
            elif skill == "go_to_site" and status == "done":
                call = local
            elif status == "failed" or ev.startswith("the timeout"):
                call, memory = search, {"site": None}
            elif skill in ("search", "go_to_site", "pick_up") and status == "running":
                return {"skill_calls": []}
            else:
                call = search
        name, args, timeout = call
        if own and not retried:  # the longest learned skill that starts with the intended one
            best = None
            for s in own:
                try:
                    first, size = first_base(s), len(leaf_skills(s))
                except skillkit.SkillError:
                    continue
                if first == name and (best is None or size > best[1]):
                    best = (s, size)
            if best is not None:
                spec = skillkit.get(best[0])
                ps = {k for k, p in spec.params.items() if getattr(p, "model", True)}
                name, args, timeout = best[0], {k: v for k, v in args.items() if k in ps}, None
        c = {"skill": name, "args": args}
        if timeout:
            c["timeout"] = timeout
        out = {"skill_calls": [c]}
        if share:
            out["share_skill"] = [{"skill": share}]
        if msgs:
            out["messages"] = msgs
        if memory:
            out["memory"] = memory
        return out

    def respond(request) -> str:
        msgs = getattr(request, "messages", None)
        text = msgs[-1]["content"] if msgs else getattr(request, "prompt", request)
        return json.dumps(answer(text), separators=(",", ":"))

    return respond


# ---- the controller ----------------------------------------------------------------------------------------
class EvolvingForagers:
    """Every robot is controlled by the model through murmind.cognition, offered the base skills and its own library."""

    def __init__(self, scene, p: dict, seed: int):
        from murmind.cognition import Cognition, CognitionConfig
        from murmind.comm import ChannelConfig, LocalChannel
        from murmind.inference import ModelController
        from murmind.models import JsonParser

        c = CONFIG
        w = scene.world
        self.s, self.p = scene, p
        nest = scene.nest_radius
        tol = max(nest - 1.0, 0.5 * nest)
        libs = c["libraries"]
        offer = libs.offer if libs is not None else (lambda a, o, e: list(BASE))
        system = SYSTEM.format(n=w.n, nest=nest, half=p["half_size"], sense=p["sense_range"], comm=p["comm_range"], tol=tol,
                               tools="\n".join(tool_lines(BASE)))
        transfer = c.get("transfer")
        if transfer is not None and transfer.model:
            system += SHARE_SYSTEM.format(comm=p["comm_range"])
        self.memory = {"site": {}}
        holding = lambda a: bool(w.objects.held.numpy()[a] >= 0)  # noqa: E731
        self.gateway = c["backend"]
        ctrl = ModelController(self.gateway, Formatter(system, BASE, self.memory, nest, holding), max_tokens=c["max_tokens"],
                               parse=JsonParser(schema=True), name="forager")
        self.channel = LocalChannel(w.n, ChannelConfig(range=float(p["comm_range"])), seed=seed)
        sense = {"sense": p["sense_range"], "min_home": nest}
        self.cog = Cognition(w, [(np.arange(w.n), ctrl)],
                             CognitionConfig(heartbeat=c["heartbeat"], cooldown=1.0,
                                             neighbor_change=int(c["encounter"]) if c["encounter"] else 1 << 30),
                             channel=self.channel, max_speed=float(p["speed"]) / 0.8,
                             sensors={"home": scene.home.describe, "objects": scene.objects.describe},
                             skill_defaults={"search": sense, "pick_up": sense}, log=c["log"], offer=offer, transfer=transfer)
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
        s.messages = self.channel.stats["messages"]
        held = w.objects.held.numpy() >= 0
        got = np.flatnonzero(held & ~self.held_before)
        if len(got):  # odometry note at each pick-up: where, and how many other free seeds were in sight
            home = s.home.read("pos")
            free = ((s.objects.read("id") >= 0) & (s.objects.read("holders") == 0)).sum(1)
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
        stats = dict(self.cog.stats)
        self.cog.close()
        return stats


register_controller("evolving", EvolvingForagers)
