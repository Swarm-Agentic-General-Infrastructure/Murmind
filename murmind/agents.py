"""Cognitive-layer data types: events, local observations, skill calls, decisions, controllers.

A controller is woken by an event, reads the agent's local observation, and returns a decision:
skill calls for the skill layer and messages for the local channel. A controller may answer at
once (rules) or hand back a pending result that the inference gateway fills in later (models).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, Union

import numpy as np

from murmind import registry

MAX_EVENT_KIND = 98  # event kinds have values 0..98; 99 means "no event" in Cognition
NO_PRIORITY = 1.0e9


class _EventKinds(type):
    def __iter__(cls):
        return iter(sorted(cls._by_value.values()))

    def __len__(cls) -> int:
        return len(cls._by_value)

    def __getitem__(cls, name: str) -> "EventKind":
        return cls._by_name[name]

    def __contains__(cls, x) -> bool:
        return (x in cls._by_name) if isinstance(x, str) else (int(x) in cls._by_value)


class EventKind(int, metaclass=_EventKinds):
    """Why an agent is woken. Lower value = higher priority when events are merged.

    The built-in kinds are below; more are defined with `event_kind(name)`. An EventKind is an int with a
    `name`; `EventKind(value)`, `EventKind("name")` and `EventKind["NAME"]` look up a defined kind."""

    _by_value: dict = {}
    _by_name: dict = {}
    _priorities = np.full(MAX_EVENT_KIND + 2, 1.0e9)  # by value; the last entry stands for "no event"
    name: str
    description: str
    priority: float  # lower wins; the built-in kinds: their value

    def __new__(cls, value):
        if isinstance(value, EventKind):
            return value
        if isinstance(value, str):
            if value.upper() not in cls._by_name and not registry.registry._discovered:
                registry.discover()
            try:
                return cls._by_name[value.upper()]
            except KeyError:
                raise ValueError(f"no EventKind {value!r}; defined: {[x.name for x in cls]}") from None
        k = cls._by_value.get(int(value))
        if k is None and not registry.registry._discovered:
            registry.discover()  # a plugin's kind, e.g. from a checkpoint
            k = cls._by_value.get(int(value))
        if k is None:
            raise ValueError(f"{value} is not a defined EventKind; defined: {[f'{x.name}={int(x)}' for x in cls]}")
        return k

    def __reduce__(self):
        return EventKind, (int(self),)

    @property
    def value(self) -> int:
        return int(self)

    def __repr__(self) -> str:
        return f"<EventKind.{self.name}: {int(self)}>"

    def __str__(self) -> str:
        return f"EventKind.{self.name}"

    @classmethod
    def _define(cls, name: str, value: int, description: str = "", priority: float | None = None) -> "EventKind":
        k = int.__new__(cls, value)
        k.name, k.description = name, description
        k.priority = float(value if priority is None else priority)
        cls._priorities[value] = k.priority
        cls._by_value[value], cls._by_name[name] = k, k
        setattr(cls, name, k)
        return k

    # built-in kinds, set below by _define (listed for readers and type checkers)
    SAFETY: "EventKind"
    MESSAGE: "EventKind"
    SKILL_FAILED: "EventKind"
    SKILL_DONE: "EventKind"
    TIMEOUT: "EventKind"
    NEIGHBORS: "EventKind"
    INVALID: "EventKind"
    HEARTBEAT: "EventKind"
    START: "EventKind"
    SENSED: "EventKind"
    READ: "EventKind"


for _v, (_n, _d) in enumerate([
        ("SAFETY", "a safety condition"),
        ("MESSAGE", "a message arrived"),
        ("SKILL_FAILED", "the running skill failed"),
        ("SKILL_DONE", "the running skill is done"),
        ("TIMEOUT", "a skill call's timeout passed"),
        ("NEIGHBORS", "local surroundings changed (neighbor count jumped)"),
        ("INVALID", "the previous decision failed validation; the error is in the observation"),
        ("HEARTBEAT", "longest allowed gap between decisions"),
        ("START", "the first wake, a newborn's wake or a switch of controller"),
        ("SENSED", "raised by an event source (a sensor or region, see Cognition.add_event_source); details in info"),
        ("READ", "the agent asked to read a playbook (read_skill); its text is in this observation")]):
    registry.register("event_kind", _n.lower(), EventKind._define(_n, _v, _d), description=_d)


def event_kind(name: str, priority: float | None = None, description: str = "") -> EventKind:
    """Define a kind of event that wakes agents (or return the kind already defined under `name`, if it matches).

    `priority`: lower wins when several events wait for one agent. The built-in kinds have the priorities 0 (SAFETY)
    to 10 (READ), their values; a new kind may sit between them (e.g. 2.5, after SKILL_FAILED and before SKILL_DONE)
    or after them. Without it the kind comes after every kind defined so far. Its value (the int, kept in
    checkpoints) is the next free one from 11. The kind is registered in murmind.registry under "event_kind" (its
    name in lower case), so plugins define kinds when they are imported. Raise it with
    Cognition.add_event_source(fn, kind) or Cognition.raise_event(agents, kind, info)."""
    name = name.upper()
    if not name.isidentifier():
        raise ValueError(f"event kind name {name!r} is not an identifier")
    old = EventKind._by_name.get(name)
    if old is not None:
        if priority is not None and float(priority) != old.priority:
            raise ValueError(f"event kind {name} is already defined with priority {old.priority:g}")
        return old
    value = max(EventKind._by_value) + 1
    if value > MAX_EVENT_KIND:
        raise ValueError(f"at most {MAX_EVENT_KIND + 1} event kinds")
    if priority is None:
        priority = max(k.priority for k in EventKind) + 1
    priority = float(priority)
    if not priority >= 0 or priority >= NO_PRIORITY:
        raise ValueError(f"event priority must be in [0, {NO_PRIORITY})")
    taken = [k.name for k in EventKind if k.priority == priority]
    if taken:
        raise ValueError(f"priority {priority:g} is taken by {taken[0]}")
    k = EventKind._define(name, value, description, priority)
    registry.register("event_kind", name.lower(), k, description=description or f"priority {priority:g}")
    return k


def priorities() -> np.ndarray:
    """Priority of every event kind value, 0..MAX_EVENT_KIND + 1 (the last: no event, NO_PRIORITY)."""
    return EventKind._priorities


@dataclass
class Event:
    kind: EventKind
    time: float
    info: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"kind": self.kind.name.lower(), "time": round(self.time, 3), **self.info}


@dataclass
class Neighbor:
    ref: str  # local handle, e.g. "neighbor:2" (nearest first); never a global id
    type: int
    rel: tuple[float, float]  # position relative to the agent [m]
    distance: float
    heading: tuple[float, float]


@dataclass
class Message:
    sender: str  # local handle of the sender as the receiver saw it, or "unknown"
    text: str
    time: float


@dataclass
class Observation:
    """Everything an agent may know: its own state, its neighbors, its inbox, its memory."""

    time: float
    type: int
    position: tuple[float, float]  # self-localization
    heading: tuple[float, float]
    speed: float
    skill: str
    skill_status: str
    neighbors: list[Neighbor]
    inbox: list[Message]
    memory: dict
    last_error: str | None = None
    sensors: dict | None = None  # sensor readings by sensor name, agent ids already mapped to local handles
    skills: list | None = None  # tool names offered for this decision (when Cognition has a retriever); None: all
    # playbooks offered for this decision, ordered by name: {"name", "description"} and, when shown in full,
    # "instructions". Not part of to_dict(): formatters place them (stable, ahead of the observation).
    playbooks: list | None = None
    playbook_text: dict | None = None  # name -> instructions of playbooks the agent asked to read (read_skill)
    # skill transfer (murmind.skilllearn.SkillTransfer): the agent's own learned skills it may send (share_skill), and
    # the skills it received since its last wake, [{"skill", "from"}] ("from": a neighbor handle or "unknown")
    shareable: list | None = None
    skills_received: list | None = None

    def to_dict(self) -> dict:
        r = lambda v: [round(float(x), 2) for x in v]
        return {
            "time": round(self.time, 2),
            "self": {"type": self.type, "position": r(self.position), "heading": r(self.heading),
                     "speed": round(self.speed, 2), "skill": self.skill, "status": self.skill_status},
            "neighbors": [{"ref": n.ref, "type": n.type, "rel": r(n.rel), "distance": round(n.distance, 2),
                           "heading": r(n.heading)} for n in self.neighbors],
            "inbox": [{"from": m.sender, "text": m.text, "time": round(m.time, 2)} for m in self.inbox],
            "memory": self.memory,
            **({"error": self.last_error} if self.last_error else {}),
            **({"sensors": self.sensors} if self.sensors else {}),
            **({"skills": self.skills} if self.skills is not None else {}),
            **({"shareable": self.shareable} if self.shareable else {}),
            **({"skills_received": self.skills_received} if self.skills_received else {}),
        }


@dataclass
class SkillCall:
    skill: str
    args: dict = field(default_factory=dict)
    timeout: float | None = None  # seconds of simulated time


@dataclass
class OutgoingMessage:
    text: str
    to: str | None = None  # a neighbor handle, or None for a local broadcast


@dataclass
class OutgoingSkill:
    skill: str  # one of the agent's own learned skills (Observation.shareable)
    to: str | None = None  # a neighbor handle, or None for every neighbor in range


@dataclass
class Decision:
    skill_calls: list[SkillCall] = field(default_factory=list)
    messages: list[OutgoingMessage] = field(default_factory=list)
    memory_update: dict | None = None
    read: list[str] = field(default_factory=list)  # playbooks to read (their text comes in the next observation)
    share: list[OutgoingSkill] = field(default_factory=list)  # skills sent to neighbors (share_skill)

    @staticmethod
    def from_dict(d: dict) -> "Decision":
        calls = d.get("skill_calls")
        read = d.get("read_skill") or []
        share = d.get("share_skill") or []
        if calls is None and "skill" in d:  # a single call is also accepted
            calls = [d]
        return Decision(
            skill_calls=[SkillCall(c["skill"], dict(c.get("args", {})), c.get("timeout")) for c in calls or []],
            messages=[OutgoingMessage(m["text"], m.get("to")) for m in d.get("messages", [])],
            memory_update=d.get("memory"),
            read=[read] if isinstance(read, str) else [str(x) for x in read],
            share=[OutgoingSkill(str(x)) if isinstance(x, str) else OutgoingSkill(str(x.get("skill", x.get("name", ""))), x.get("to"))
                   for x in ([share] if isinstance(share, (str, dict)) else share)],
        )


class Pending(Protocol):
    """A decision that is not ready yet (a request in flight at the inference gateway)."""

    @property
    def done(self) -> bool: ...

    def result(self) -> Decision: ...


class Controller(Protocol):
    kind: str  # "rule", "rl", "small_model", "llm", "vlm", "vla"

    def on_event(self, agent_id: int, event: Event, obs: Observation) -> Union[Decision, Pending]: ...


class RuleController:
    """A controller backed by a plain Python function; answers immediately."""

    kind = "rule"

    def __init__(self, fn):
        self.fn = fn

    def on_event(self, agent_id: int, event: Event, obs: Observation) -> Decision:
        return self.fn(agent_id, event, obs)


Json = dict[str, Any]
