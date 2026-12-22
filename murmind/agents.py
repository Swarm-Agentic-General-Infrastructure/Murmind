"""Cognitive-layer data types: events, local observations, skill calls, decisions, controllers.

A controller is woken by an event, reads the agent's local observation, and returns a decision:
skill calls for the skill layer and messages for the local channel. A controller may answer at
once (rules) or hand back a pending result that the inference gateway fills in later (models).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Protocol, Union


class EventKind(IntEnum):
    """Why an agent is woken. Lower value = higher priority when events are merged."""

    SAFETY = 0
    MESSAGE = 1
    SKILL_FAILED = 2
    SKILL_DONE = 3
    TIMEOUT = 4
    NEIGHBORS = 5  # local surroundings changed (neighbor count jumped)
    INVALID = 6  # the previous decision failed validation; the error is in the observation
    HEARTBEAT = 7  # longest allowed gap between decisions
    START = 8
    SENSED = 9  # raised by an event source (a sensor or region, see Cognition.add_event_source); details in info
    READ = 10  # the agent asked to read a playbook (read_skill); its text is in this observation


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
class Decision:
    skill_calls: list[SkillCall] = field(default_factory=list)
    messages: list[OutgoingMessage] = field(default_factory=list)
    memory_update: dict | None = None
    read: list[str] = field(default_factory=list)  # playbooks to read (their text comes in the next observation)

    @staticmethod
    def from_dict(d: dict) -> "Decision":
        calls = d.get("skill_calls")
        read = d.get("read_skill") or []
        if calls is None and "skill" in d:  # a single call is also accepted
            calls = [d]
        return Decision(
            skill_calls=[SkillCall(c["skill"], dict(c.get("args", {})), c.get("timeout")) for c in calls or []],
            messages=[OutgoingMessage(m["text"], m.get("to")) for m in d.get("messages", [])],
            memory_update=d.get("memory"),
            read=[read] if isinstance(read, str) else [str(x) for x in read],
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
