"""Model-controlled foragers with low-level skills: short motion primitives, one skill per answer.

Importing this module registers the foraging controller "primitive" (murmind.bench.foraging). The
robots are those of foragers.py (the same CONFIG: backend, libraries, transfer, log, heartbeat), with
three differences:

    skills     short primitives instead of whole foraging behaviours. Each runs for at most
               PRIMITIVE_S seconds of simulated time, and the robot stands still once it ends:
                 search_step straight legs in random directions; done when a free seed comes into sight
                 step_to     drive toward (x, y) in the home frame; done there
                 carry_step  carry the held seed toward the nest; done inside it, fails holding nothing
                 grab        go to the nearest seed in sight and grasp it; fails if none is in sight
                 release     let go of the seed (in the nest: delivered)
               The primitives are composites of the foraging skills (murmind.foraging) with a timeout
               and a final `halt` (done at once, zero velocity), so a learned composite of primitives
               runs them back to back without waking the model.
    one call   an answer runs one skill: only the first of its skill_calls is kept, and at most one
               of its messages is sent. A sequence of primitives runs without the model in between
               only as a learned skill.
    messages   a robot is woken by a message at most once every CONFIG["message_cooldown"] seconds;
               messages that arrive in between wait in its inbox for its next wake.

With a declared model latency (fast mode, e.g. fixed:2), a robot whose primitive has ended waits
for the answer standing still; a learned skill that chains primitives saves that wait.
"""

from __future__ import annotations

import json
import re

import numpy as np
import warp as wp

import foragers
from foragers import CONFIG, LAST, tool_lines
from murmind import skillkit
from murmind.agents import EventKind
from murmind.bench.foraging import register_controller
from murmind.cognition import Cognition
from murmind.models import ModelInput, render_playbooks
from murmind.skillkit import DONE, SkillContext, Step, composite, skill
from murmind.skilllearn import leaf_skills

PRIMITIVE_S = 3.0  # longest run of one primitive [s]
STEP_TO_MIN = 1.0  # step_to is offered when the remembered pick-up place is farther than this [m]
BASE = ["search_step", "step_to", "carry_step", "grab", "release"]
CONFIG.setdefault("message_cooldown", 10.0)


@skill(name="halt", description="Stand still; done at once.")
def halt(i: int, ctx: SkillContext):
    return wp.vec3(0.0, 0.0, 0.0), DONE


def _primitive(name: str, step: Step, params: dict | None, description: str) -> None:
    composite(name, [step, Step("halt")], params=params, description=description)


_INF = float("inf")
_primitive("search_step", Step("search", {"step": 2.0, "mu": 2.0}, timeout=PRIMITIVE_S, on_timeout="next"), None,
           f"Search: walk on in straight legs of random direction (at least 2 m each) for up to {PRIMITIVE_S:g} s; done early "
           "when a free seed comes into sight.")
_primitive("step_to", Step("go_to_site", {"x": "$x", "y": "$y"}, timeout=PRIMITIVE_S, on_timeout="next"),
           {"x": skillkit.Param("-half_size", "half_size", None), "y": skillkit.Param("-half_size", "half_size", None)},
           f"Drive toward (x, y) relative to home (your home-vector frame) for up to {PRIMITIVE_S:g} s; done early there.")
_primitive("carry_step", Step("carry_home", {"tolerance": "$tolerance"}, timeout=PRIMITIVE_S, on_timeout="next"),
           {"tolerance": skillkit.Param(0.05, _INF, 1.0)},
           f"Carry the seed you hold toward the nest for up to {PRIMITIVE_S:g} s; done early within `tolerance` of home; fails "
           "if you hold nothing.")
_primitive("grab", Step("pick_up", {}, timeout=PRIMITIVE_S, on_timeout="next"), None,
           f"Go to the nearest free seed in sight and grasp it (up to {PRIMITIVE_S:g} s); fails if none is in sight.")
# "release" is murmind.manipulation's: let go of the held object, done at once


def first_primitive(name: str) -> str:
    """The primitive a learned skill starts with (the first step of composites, down to a primitive)."""
    for _ in range(skillkit.MAX_DEPTH + 1):
        if name in BASE:
            return name
        s = skillkit.get(name)
        if not isinstance(s, skillkit.Composite):
            return s.runs.tool or s.runs.name
        name = s.steps[0].skill
    return name


SYSTEM = """You control one foraging robot in a swarm of {n} identical robots. The nest is a disc of radius {nest:.1f} m at (0, 0). Seeds lie in dense piles in a square arena around it, up to {half:.0f} m away in x and y. The goal: bring as many seeds as possible into the nest.

What you know is in the observation: your position in the home frame (from odometry; home is (0, 0), in meters), whether you carry a seed, the free seeds within {sense:.0f} m of you, the place where you last picked up a seed and how many other free seeds you saw there and messages from robots that were within {comm:.0f} m. You see nothing else.

Your robot runs one skill at a time. Each skill is short: it ends after at most {prim:g} s, or earlier when it is done, and then the robot stands still until your next answer arrives. You are woken when something happens: a skill finished or failed, a free seed came into sight, you delivered a seed, a message arrived, or some time passed. Decide what your robot does next.

How to forage: when you carry a seed, carry_step again and again until the observation says you are inside the nest, then release it. When you carry nothing: grab if a free seed is in sight; else step_to your last pick-up place if other free seeds were there and you are not there yet; else search_step. Only the skills that apply now are offered to you, in the list "skills you can use now".

Answer with one JSON object on one line:
{{"skill_calls": [{{"skill": <name>, "args": {{...}}}}], "messages": [{{"text": <short text>}}]}}
- skill_calls: one skill from the lists below (only the first is run). An empty list keeps the current skill running, or the robot standing still if it has ended.
- messages: optional, at most one, received by the robots within {comm:.0f} m of you now.
A seed counts once it lies inside the nest and nobody holds it: carry it home with carry_step (use tolerance {tol:.1f}), then release it.

Base skills:
{tools}"""

EVENTS = {"skill_done": "your skill '{skill}' is done", "skill_failed": "your skill '{skill}' failed",
          "timeout": "your skill '{skill}' ended", "message": "a message arrived",
          "heartbeat": "some time passed", "start": "the run starts", "invalid": "your last answer was rejected",
          "neighbors": "the robots around you changed"}


class Formatter(foragers.Formatter):
    """foragers.Formatter, naming the skill the robot was told to run (a primitive or a learned skill), not the
    kernel that runs it: `called[agent]` is the name of the robot's latest accepted call."""

    def __init__(self, system, base, memory, nest, holding, called: dict):
        super().__init__(system, base, memory, nest, holding)
        self.called = called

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
        name = self.called.get(agent_id, "none yet")
        if obs.skill_status == "failed":
            status = "failed"
        elif obs.skill in ("halt", "release", "stop") or obs.skill_status == "done":
            status = "ended"
        else:
            status = "running"
        ev = event.to_dict()
        kind = ev["kind"]
        if kind == "sensed" and ev.get("event") == "delivered":
            what = "you delivered a seed to the nest"
        elif kind == "sensed" and ev.get("event") == "seed_seen":
            what = "a free seed came into sight"
        else:
            what = EVENTS.get(kind, kind).format(skill=name)
        x, y = home.get("est_x", 0.0), home.get("est_y", 0.0)
        lines = [f"time: {obs.time:.0f} s", f"event: {what}",
                 f"you: {'carrying a seed' if self.holding(agent_id) else 'not carrying'}; skill {name} ({status})",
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
        lines.append("skills you can use now: " + ", ".join(obs.skills or []))
        if obs.last_error:
            lines.append(f"error in your last answer: {obs.last_error}")
        return "\n".join(lines)


class OneCall(Cognition):
    """Cognition with one skill call and at most one message per answer, and message wakes rate-limited per robot.
    `called[a]`: the name of a's latest accepted call (for the observation)."""

    def __init__(self, *a, message_cooldown: float = 10.0, **k):
        self.message_cooldown = float(message_cooldown)
        self.called: dict = {}
        self.msg_t = np.full(a[0].n, -np.inf)
        super().__init__(*a, **k)
        self.stats["message_wakes_held"] = 0

    def _raise(self, agents, kind, info=None) -> None:
        if EventKind(kind) == EventKind.MESSAGE and len(agents):
            agents = np.asarray(agents, int)
            ok = self.world.time - self.msg_t[agents] >= self.message_cooldown - 1e-9
            self.stats["message_wakes_held"] += int((~ok).sum())
            agents = agents[ok]
            self.msg_t[agents] = self.world.time
        super()._raise(agents, kind, info)

    def _resolve(self, a, dec, ev, refs, prompt, ticket) -> None:
        dec.skill_calls = dec.skill_calls[:1]
        dec.messages = dec.messages[:1]
        before = self.stats["decisions"]
        super()._resolve(a, dec, ev, refs, prompt, ticket)
        if self.stats["decisions"] > before and dec.skill_calls:
            self.called[a] = dec.skill_calls[0].skill

    def on_spawn(self, world, ids) -> None:
        super().on_spawn(world, ids)
        for a in np.asarray(ids, int).tolist():
            self.called.pop(a, None)
            self.msg_t[a] = -np.inf

    def extra_state(self) -> dict:
        return {"called": {str(k): v for k, v in self.called.items()}, "msg_t": self.msg_t.tolist(),
                "held": self.stats["message_wakes_held"]}

    def load_extra_state(self, d: dict) -> None:
        self.called = {int(k): v for k, v in d["called"].items()}
        self.msg_t = np.asarray(d["msg_t"], float)
        self.stats["message_wakes_held"] = int(d["held"])


# ---- a mock model ----------------------------------------------------------------------------------------
def mock_model(nest_radius: float, half_size: float):
    """A stand-in for a language model over the primitives: go back to the last pick-up site when it had other
    seeds, else search; grab what is in sight; step home and release in the nest. It calls the longest learned
    skill it is offered that starts with the primitive it would call."""
    tol = max(nest_radius - 1.0, 0.5 * nest_radius)
    learned_re = re.compile(r"^- ([a-z][a-z0-9_]*)\(", re.M)

    def answer(text: str) -> dict:
        own_block = text.split("\n\n")[0] if text.startswith("Your learned skills:") else ""
        own = learned_re.findall(own_block)
        f = dict(line.split(": ", 1) for line in text.split("\n") if ": " in line and not line.startswith("- "))
        me = f.get("you", "")
        carrying = me.startswith("carrying")
        inside = "inside the nest" in f.get("position", "")
        m = re.search(r"skill (\S+) \((\w+)\)", me)
        status = m.group(2) if m else ""
        seeds = f.get("free seeds in sight", "none")
        n_free = 0 if seeds.startswith("none") else int(seeds.split(",")[0])
        site = re.match(r"at \((-?[\d.]+), (-?[\d.]+)\), (\d+) other", f.get("last pick-up", ""))
        pos = re.match(r"\((-?[\d.]+), (-?[\d.]+)\)", f.get("position", ""))
        mem = {}
        retried = "error in your last answer" in f
        if status == "running":
            return {"skill_calls": []}
        msgs, memory = [], None
        if carrying:
            call = ("release", {}) if inside else ("carry_step", {"tolerance": tol})
        elif n_free:
            call = ("grab", {})
        else:
            target = None
            if site and int(site.group(3)) >= 1 and not mem.get("done_site"):
                target = (float(site.group(1)), float(site.group(2)))
            if target is not None and pos and np.hypot(float(pos.group(1)) - target[0], float(pos.group(2)) - target[1]) > STEP_TO_MIN + 0.05:
                call = ("step_to", {"x": target[0], "y": target[1]})
            else:
                call = ("search_step", {})
        name, args = call
        if own and not retried:
            best = None
            for s in own:
                try:
                    first, size = first_primitive(s), len(leaf_skills(s))
                except skillkit.SkillError:
                    continue
                if first == name and (best is None or size > best[1]):
                    best = (s, size)
            if best is not None:
                spec = skillkit.get(best[0])
                name, args = best[0], {k: v for k, v in args.items() if k in spec.params}
        out = {"skill_calls": [{"skill": name, "args": args}]}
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
class PrimitiveForagers(foragers.EvolvingForagers):
    """foragers.EvolvingForagers over the primitives, one call per answer, message wakes rate-limited."""

    def __init__(self, scene, p: dict, seed: int):
        from murmind.cognition import CognitionConfig
        from murmind.comm import ChannelConfig, LocalChannel
        from murmind.inference import ModelController
        from murmind.models import JsonParser

        c = CONFIG
        w = scene.world
        self.s, self.p = scene, p
        nest = scene.nest_radius
        tol = max(nest - 1.0, 0.5 * nest)
        libs = c["libraries"]
        self.libs = libs
        system = SYSTEM.format(n=w.n, nest=nest, half=p["half_size"], sense=p["sense_range"], comm=p["comm_range"], tol=tol,
                               prim=PRIMITIVE_S, tools="\n".join(tool_lines(BASE)))
        transfer = c.get("transfer")
        if transfer is not None and transfer.model:
            system += foragers.SHARE_SYSTEM.format(comm=p["comm_range"])
        self.memory = {"site": {}}
        holding = lambda a: bool(w.objects.held.numpy()[a] >= 0)  # noqa: E731
        self.gateway = c["backend"]
        called: dict = {}
        self.formatter = Formatter(system, BASE, self.memory, nest, holding, called)
        ctrl = ModelController(self.gateway, self.formatter, max_tokens=c["max_tokens"], parse=JsonParser(schema=True),
                               name="forager")
        self.channel = LocalChannel(w.n, ChannelConfig(range=float(p["comm_range"])), seed=seed)
        sense = {"sense": p["sense_range"], "min_home": nest}
        self.cog = OneCall(w, [(np.arange(w.n), ctrl)],
                           CognitionConfig(heartbeat=c["heartbeat"], cooldown=1.0,
                                           neighbor_change=int(c["encounter"]) if c["encounter"] else 1 << 30),
                           channel=self.channel, max_speed=float(p["speed"]) / 0.8,
                           sensors={"home": scene.home.describe, "objects": scene.objects.describe},
                           skill_defaults={"search": sense, "pick_up": sense}, log=c["log"], offer=self.offer, transfer=transfer,
                           message_cooldown=c["message_cooldown"])
        self.formatter.called = self.cog.called
        self.cog.add_event_source(scene.regions.event_source(("delivered",)))
        self.saw = np.zeros(w.n, bool)
        self.cog.add_event_source(self.seed_seen)
        self.held_before = np.zeros(w.n, bool)
        self.t0 = None
        LAST.append(self)


    def offer(self, a: int, obs=None, event=None) -> list[str]:
        """The skills that apply in the robot's own situation: carrying, carry_step and release; not carrying,
        search_step, grab when a free seed is in sight, step_to when it remembers a pick-up place farther than
        STEP_TO_MIN meters. A learned skill
        applies when its first primitive does."""
        held = bool(self.s.world.objects.held.numpy()[a] >= 0)
        if held:
            ok = {"carry_step", "release"}
        else:
            ok = {"search_step"}
            objs = ((obs.sensors or {}).get("objects") or []) if obs is not None else []
            if any(o["holders"] == 0 and not o.get("held_by_me") for o in objs):
                ok.add("grab")
            site = self.memory["site"].get(a)
            home = (((obs.sensors or {}).get("home") or [{}])[0]) if obs is not None else {}
            if site is not None and np.hypot(home.get("est_x", 0.0) - site[0], home.get("est_y", 0.0) - site[1]) > STEP_TO_MIN:
                ok.add("step_to")
        names = self.libs.offer(a, obs, event) if self.libs is not None else list(BASE)
        out = []
        for n in names:
            try:
                if first_primitive(n) in ok:
                    out.append(n)
            except skillkit.SkillError:
                pass
        return out


register_controller("primitive", PrimitiveForagers)
