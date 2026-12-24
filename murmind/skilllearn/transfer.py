"""Skills that pass between agents through local messages, besides inheritance at births.

An agent sends one of its own learned skills to its neighbors over the local channel (murmind.comm:
range, delay, loss). The message carries the skill's name, kind and definition, so a receiver
takes the skill from the shared pool by its definition, or registers it again from the definition
when the pool no longer holds it. A receiver's acceptance rule decides whether the skill joins its
library; an accepted skill is offered from the receiver's next wake on (`offer` of SkillLibraries)
and listed in that wake's observation (`obs.skills_received`). Skills then spread only from
neighbor to neighbor.

    libs = SkillLibraries(n, base=BASE, tree_path="skills.jsonl")
    tr = SkillTransfer(libs, triggers=[ModelShares(), Periodic(every=30)], accept=LeastRecentlyUsed())
    cog = Cognition(world, controllers, channel=LocalChannel(n), offer=libs.offer, transfer=tr)

Triggers (when an agent sends), any number of them:

    ModelShares  model controllers are offered a `share_skill` tool over their own learned skills
                 (Observation.shareable; murmind.models), addressed like send_message: every neighbor in
                 range, or one neighbor handle
    Periodic     a rule: every `every` seconds of an agent's life each agent sends one skill of its library
                 to the neighbors in range (`pick`: most_used, newest, random, value)
    any callable trigger(transfer, agents, now, rng) -> [(agent, skill)] (the agents are the living ones)

Acceptance rules, rule(transfer, receiver, message, rng) -> bool (message: skill, kind, definition,
description and, with a `score`, the sender's own score):

    LeastRecentlyUsed  accept; a full library first drops the skill it used least recently (default);
                       evict=False accepts only with room
    HigherScore        accept when the sender's score exceeds the receiver's own by more than `margin`
    Probability        accept with probability p
    ValueAtLeast       accept when the skill's carried hit rate reaches its reference or a fixed rate
                       (murmind.skilllearn.value)

Limits: `max_tokens` (a skill whose message is longer is not sent), `per_decision` (skills one
decision or one trigger may send per agent) and `cooldown` (seconds between two sends of an agent).

Records: every send and every received skill (accepted, refused, already held, invalid, receiver
dead) goes into the libraries' record (`transfers` in each line of SkillLibraries.record: counts and
the skills accepted by transfer); each accepted transfer is also a line of the skill tree
(`tree_path`) with "event": "transfer", time, generation, sender, receiver and skill, so that
spread by communication and spread by inheritance can be told apart.

Dead agents send and receive nothing; a newborn's sends, uses and received list start empty. The
state (uses, send times, received skills, the random generator) is saved with checkpoints.
"""

from __future__ import annotations

import json
from collections import Counter
from typing import Callable

import numpy as np

from murmind import registry, skillkit
from murmind.inference import count_tokens
from murmind.skilllearn.libraries import SkillLibraries, _key
from murmind.skilllearn.proposals import SkillProposal


# ---- triggers ---------------------------------------------------------------------------------------
class ModelShares:
    """Model controllers decide: a share_skill tool over the agent's own learned skills, addressed like send_message."""

    name = "model"

    def describe(self) -> dict:
        return {"trigger": "model"}


class Periodic:
    """Every `every` seconds of an agent's life (from its birth or the start of the episode), each living agent sends one
    skill of its library to every neighbor in range. pick: "most_used" (the one it called most, if it called any),
    "newest" (the last to join its library), "random", or "value" (the best hit rate by the libraries' SkillValue,
    among skills with a rate that are not judged worse than their reference)."""

    name = "periodic"

    def __init__(self, every: float = 30.0, pick: str = "most_used"):
        if pick not in ("most_used", "newest", "random", "value"):
            raise ValueError("Periodic.pick must be most_used, newest, random or value")
        self.every, self.pick = float(every), pick

    def __call__(self, tr: "SkillTransfer", agents: np.ndarray, now: float, rng: np.random.Generator) -> list:
        if not len(agents) or tr.prev is None:
            return []
        age, before = now - tr.start[agents], tr.prev - tr.start[agents]
        due = agents[(age >= self.every) & (np.floor(age / self.every) > np.floor(np.maximum(before, 0.0) / self.every))]
        out = []
        for a in due.tolist():
            lib = tr.libs.libs[a]
            if not lib:
                continue
            if self.pick == "newest":
                out.append((a, lib[-1]))
            elif self.pick == "random":
                out.append((a, lib[int(rng.integers(len(lib)))]))
            elif self.pick == "value":
                v = tr.libs.value
                if v is None:
                    raise ValueError('Periodic(pick="value") needs a SkillValue on the libraries')
                rated = [(r["rate"], -k, s) for k, s in enumerate(lib)
                         if (r := v.of(a, s)) is not None and r["rate"] is not None and not v.worse(a, s)]
                if rated:
                    out.append((a, max(rated)[2]))
            else:
                used = tr.uses[a]
                best = max(lib, key=lambda s: (used.get(s, 0), -lib.index(s)))
                if used.get(best, 0):
                    out.append((a, best))
        return out

    def describe(self) -> dict:
        return {"trigger": "periodic", "every": self.every, "pick": self.pick}


# ---- acceptance -------------------------------------------------------------------------------------
class LeastRecentlyUsed:
    """Accept; a full library first drops the skill the agent used least recently (never used: the earliest in it).
    evict=False: accept only while the library has room."""

    name = "lru"

    def __init__(self, evict: bool = True):
        self.evict = evict

    def __call__(self, tr: "SkillTransfer", agent: int, message: dict, rng: np.random.Generator) -> bool:
        return self.evict or len(tr.libs.libs[agent]) < tr.libs.max_skills

    def describe(self) -> dict:
        return {"accept": "lru", "evict": self.evict}


class HigherScore:
    """Accept when the sender's own score, carried in the message, exceeds the receiver's own by more than `margin`
    (needs SkillTransfer(score=...))."""

    name = "higher_score"
    needs_score = True

    def __init__(self, margin: float = 0.0):
        self.margin = float(margin)

    def __call__(self, tr: "SkillTransfer", agent: int, message: dict, rng: np.random.Generator) -> bool:
        s = message.get("score")
        return s is not None and float(s) > tr.own_score(agent) + self.margin

    def describe(self) -> dict:
        return {"accept": "higher_score", "margin": self.margin}


class Probability:
    """Accept with probability p (the transfer's random generator)."""

    name = "probability"

    def __init__(self, p: float = 0.5):
        self.p = float(p)

    def __call__(self, tr: "SkillTransfer", agent: int, message: dict, rng: np.random.Generator) -> bool:
        return bool(rng.random() < self.p)

    def describe(self) -> dict:
        return {"accept": "probability", "p": self.p}


# ---- the transfer -----------------------------------------------------------------------------------
def _spec(libs: SkillLibraries, name: str) -> tuple[str, dict, str] | None:
    """(kind, definition, description) of a learned skill: from the pool, else from the skill registry; None for a code
    skill."""
    rec = libs.pool.get(name) or {}
    if "definition" in rec and "kind" in rec:
        return rec["kind"], rec["definition"], rec.get("description", "")
    try:
        r = dict(skillkit.to_dict(name))
    except (skillkit.SkillError, KeyError):
        return None
    kind, desc = r.pop("kind"), r.pop("description", "")
    for k in ("name", "tool", "meta"):
        r.pop(k, None)
    return kind, r, desc


def _same(a: tuple, b: tuple) -> bool:
    return _key(SkillProposal(a[0], "", "", a[1])) == _key(SkillProposal(b[0], "", "", b[1]))


class SkillTransfer:
    """Skills sent between neighbors over a Cognition's local channel (see the module text).

    libs: the SkillLibraries. triggers: ModelShares, Periodic or callables (default [ModelShares()]). accept: the
    acceptance rule (default LeastRecentlyUsed()). score: fn(agent) -> float, the agent's own score, carried in its
    messages (for HigherScore). wake: an accepted skill also wakes the receiver (a MESSAGE event, info {"skill"}).
    """

    def __init__(self, libs: SkillLibraries, triggers: list | None = None, accept: Callable | None = None,
                 max_tokens: int = 512, per_decision: int = 1, cooldown: float = 0.0,
                 score: Callable[[int], float] | None = None, wake: bool = False, seed: int = 0):
        self.libs = libs
        self.triggers = [ModelShares()] if triggers is None else list(triggers)
        self.accept = accept or LeastRecentlyUsed()
        if getattr(self.accept, "needs_score", False) and score is None:
            raise ValueError(f"the acceptance rule {type(self.accept).__name__} needs SkillTransfer(score=...)")
        self.model = any(isinstance(t, ModelShares) for t in self.triggers)
        self.rules = [t for t in self.triggers if not isinstance(t, ModelShares)]
        self.max_tokens, self.per_decision, self.cooldown = int(max_tokens), int(per_decision), float(cooldown)
        self.score, self.wake = score, wake
        self.rng = np.random.default_rng(seed)
        self.stats: Counter = Counter()
        if libs.transfers is None:
            libs.transfers = []
        self.cog = self.channel = None
        self._episode(0.0)

    # ---- binding --------------------------------------------------------------------------------------
    def _episode(self, now: float) -> None:
        n = self.libs.n
        self.uses: list[Counter] = [Counter() for _ in range(n)]  # own learned skills called
        self.last_used: list[dict] = [{} for _ in range(n)]  # skill -> time of its latest call
        self.last_sent = np.full(n, -np.inf)
        self.start = np.full(n, float(now))  # start of each agent's life (or of the episode)
        self.received: dict[int, list] = {}  # agent -> [[skill, sender id]] since its latest wake
        self.prev: float | None = None  # time of the previous check

    def bind(self, cog) -> None:
        """Called by Cognition(transfer=...): sends go over its channel; per-agent state starts afresh (a new episode)."""
        if cog.channel is None:
            raise ValueError("skill transfer needs a local channel: Cognition(channel=...)")
        if cog.world.n != self.libs.n:
            raise ValueError(f"the world has {cog.world.n} agent slots, the libraries {self.libs.n}")
        self.cog, self.channel = cog, cog.channel
        self._episode(cog.world.time)

    def forget(self, ids, now: float) -> None:
        """Dead agents and newborns: their uses, send times and received skills are cleared."""
        for a in np.asarray(ids, int).tolist():
            self.uses[a] = Counter()
            self.last_used[a] = {}
            self.received.pop(a, None)
            self.last_sent[a] = -np.inf
            self.start[a] = now

    # ---- what the agent sees and does ---------------------------------------------------------------
    def shareable(self, agent: int, now: float) -> list[str]:
        """The agent's own learned skills it may send now (empty during its cooldown)."""
        if now - self.last_sent[agent] < self.cooldown:
            return []
        return list(self.libs.libs[agent])

    def used(self, agent: int, names, now: float) -> None:
        """The agent called these skills (counted for its own learned skills)."""
        own = self.libs.libs[agent]
        for s in names:
            if s in own:
                self.uses[agent][s] += 1
                self.last_used[agent][s] = now

    def take_received(self, agent: int, refs: dict) -> list[dict] | None:
        """Skills accepted since the agent's latest wake, the sender as the agent knows it (a neighbor handle or
        "unknown")."""
        got = self.received.pop(agent, None)
        if not got:
            return None
        seen = {v: k for k, v in refs.items()}
        return [{"skill": s, "from": seen.get(snd, "unknown")} for s, snd in got]

    def own_score(self, agent: int) -> float:
        return float(self.score(agent)) if self.score is not None else 0.0

    def message(self, agent: int, name: str) -> dict | None:
        """The message that carries a skill: name, kind, definition, description (and the sender's score)."""
        sp = _spec(self.libs, name)
        if sp is None:
            return None
        m = {"skill": name, "kind": sp[0], "description": sp[2], "definition": json.loads(json.dumps(sp[1], default=str))}
        if self.score is not None:
            m["score"] = self.own_score(agent)
        if self.libs.value is not None and (v := self.libs.value.of(agent, name)) is not None:
            m["value"] = v
        return m

    def send(self, now: float, agent: int, name: str, recipients, via: str) -> str:
        """Send one of the agent's own skills to these recipients; returns "sent" or why not (not_own, cooldown,
        too_large, no_definition, no_recipients)."""
        if name not in self.libs.libs[agent]:
            status = "not_own"
        elif now - self.last_sent[agent] < self.cooldown:
            status = "cooldown"
        elif not len(recipients):
            status = "no_recipients"
        else:
            m = self.message(agent, name)
            if m is None:
                status = "no_definition"
            else:
                tokens = count_tokens(json.dumps(m, sort_keys=True, default=str))
                if tokens > self.max_tokens:
                    status = "too_large"
                else:
                    self.channel.send_skill(now, agent, m, recipients)
                    self.last_sent[agent] = now
                    status = "sent"
        self.stats[status] += 1
        self.libs.transferred({"event": "sent" if status == "sent" else "not_sent", "time": round(float(now), 4),
                               "sender": int(agent), "skill": name, "via": via,
                               **({"recipients": len(recipients)} if status == "sent" else {"why": status})})
        return status

    # ---- every check ----------------------------------------------------------------------------------
    def step(self, now: float, alive: np.ndarray) -> None:
        """At a Cognition check: take the skills that arrived, then let the rule triggers send."""
        accepted = self.receive(now, alive)
        if accepted and self.wake:
            from murmind.agents import EventKind

            for a, name in accepted:
                self.cog.raise_event([a], EventKind.MESSAGE, {"skill": name})
        if self.rules:
            ids = np.flatnonzero(alive != 0)
            for rule in self.rules:
                by: dict[int, int] = {}
                for a, name in rule(self, ids, now, self.rng):
                    if by.get(a, 0) >= self.per_decision:
                        continue
                    by[a] = by.get(a, 0) + 1
                    self.send(now, a, name, self.cog._recipients(a, None, {}), getattr(rule, "name", type(rule).__name__))
        self.prev = now

    def receive(self, now: float, alive: np.ndarray) -> list:
        """Arrived skill messages: the acceptance rule decides, an accepted skill joins the receiver's library."""
        out = []
        self.alive = alive  # for acceptance rules that look at the living population (maintain.Rare)
        for m in self.channel.take_skills():
            r, msg = int(m.to), m.skill
            name, status, rebuilt = msg.get("skill"), None, False
            libs = self.libs
            sp = (msg.get("kind"), msg.get("definition") or {})
            lib = libs.libs[r]
            if not alive[r]:
                status = "dead"
            elif name in lib and (own := _spec(libs, name)) is not None and _same(own[:2], sp):
                status = "had"
            elif not self.accept(self, r, msg, self.rng) or (
                    libs.rules is not None and libs.rules.refuses(*sp)):
                status = "refused"
            else:
                name, rebuilt = self._resolve(r, msg)
                if name is None:
                    status = "invalid"
                elif name in lib or name in libs.base:
                    status = "had"
                else:
                    if len(lib) >= libs.max_skills:  # the least recently used goes first
                        last = self.last_used[r]
                        victim = min(range(len(lib)), key=lambda k: (last.get(lib[k], -np.inf), k))
                        gone = lib[victim]
                        libs.remove(r, gone)
                        libs.events.append({"op": "transfer", "agent": r, "removed": gone})
                    libs.add(r, name)
                    if libs.value is not None:
                        libs.value.received(r, name, int(m.sender), msg)
                    libs.events.append({"op": "transfer", "agent": r, "added": name, "from": int(m.sender)})
                    self.received.setdefault(r, []).append([name, int(m.sender)])
                    status = "accepted"
                    out.append((r, name))
            self.stats[status] += 1
            rec = {"event": status, "time": round(float(now), 4), "sent": round(float(m.sent), 4),
                   "sender": int(m.sender), "receiver": r, "skill": name}
            if rebuilt:
                rec["rebuilt"] = True
            libs.transferred(rec, tree=status == "accepted")
        return out

    def _resolve(self, agent: int, msg: dict) -> tuple[str | None, bool]:
        """The pool's name for the message's skill; registered again from its definition if the pool lacks it."""
        libs, name = self.libs, msg.get("skill")
        sp = (msg.get("kind"), msg.get("definition") or {})
        if name in libs.pool and (own := _spec(libs, name)) is not None and _same(own[:2], sp):
            return name, False
        k = _key(SkillProposal(sp[0], "", "", sp[1]))
        if libs._keys.get(k) in libs.pool:
            return libs._keys[k], False
        try:
            p = SkillProposal(sp[0], str(name), msg.get("description", ""), dict(sp[1]))
            return libs.adopt(p, agent, "transfer"), True
        except (KeyError, TypeError, ValueError, skillkit.SkillError):
            return None, False

    def describe(self) -> dict:
        d = lambda o: o.describe() if hasattr(o, "describe") else {"name": getattr(o, "name", type(o).__name__)}  # noqa: E731
        return {"triggers": [d(t) for t in self.triggers], "accept": d(self.accept), "max_tokens": self.max_tokens,
                "per_decision": self.per_decision, "cooldown": self.cooldown, "wake": self.wake,
                "score": self.score is not None}

    # ---- checkpoints (murmind.checkpoint) ------------------------------------------------------------
    def state_dict(self) -> dict:
        return {"n": self.libs.n, "uses": {a: dict(u) for a, u in enumerate(self.uses) if u},
                "last_used": {a: dict(u) for a, u in enumerate(self.last_used) if u}, "last_sent": self.last_sent.copy(),
                "start": self.start.copy(), "received": {a: [list(x) for x in v] for a, v in self.received.items()},
                "prev": self.prev, "rng": self.rng.bit_generator.state, "stats": dict(self.stats),
                "triggers": [t.state_dict() if hasattr(t, "state_dict") else None for t in self.triggers],
                "accept": self.accept.state_dict() if hasattr(self.accept, "state_dict") else None}

    def load_state_dict(self, d: dict) -> None:
        if int(d["n"]) != self.libs.n:
            raise ValueError(f"the saved transfer has {d['n']} slots, this one {self.libs.n}")
        n = self.libs.n
        self.uses = [Counter() for _ in range(n)]
        for a, u in d["uses"].items():
            self.uses[int(a)] = Counter({k: int(v) for k, v in u.items()})
        self.last_used = [{} for _ in range(n)]
        for a, u in d["last_used"].items():
            self.last_used[int(a)] = {k: float(v) for k, v in u.items()}
        self.last_sent = np.array(d["last_sent"], float)
        self.start = np.array(d["start"], float)
        self.received = {int(a): [[s, int(x)] for s, x in v] for a, v in d["received"].items()}
        self.prev = None if d["prev"] is None else float(d["prev"])
        self.rng.bit_generator.state = d["rng"]
        self.stats = Counter(d["stats"])
        for t, s in zip(self.triggers, d["triggers"]):
            if s is not None and hasattr(t, "load_state_dict"):
                t.load_state_dict(s)
        if d["accept"] is not None and hasattr(self.accept, "load_state_dict"):
            self.accept.load_state_dict(d["accept"])


for _k, _o in (("transfer_trigger", ModelShares), ("transfer_trigger", Periodic), ("transfer_accept", LeastRecentlyUsed),
               ("transfer_accept", HigherScore), ("transfer_accept", Probability)):
    registry.register(_k, _o.name, _o, description=(_o.__doc__ or "").strip().split("\n")[0])
