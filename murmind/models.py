"""Foundation models as controllers: three replaceable parts and how to switch them.

A model controller (inference.ModelController) is put together from

    ModelBackend         where the request goes: submit(request) -> ticket, poll(now) -> answered tickets
    ObservationFormatter local observation -> model input (prompt text, chat messages, images)
    DecisionParser       model output -> Decision (skill calls, messages, memory)

Each part can be replaced without touching the others. Prompts stay the user's choice: the
formatters here are defaults and examples. Backends, formatters and parsers are registered in
murmind.registry (kinds "backend", "formatter", "parser"), so that configuration files can name them:

    backend = make_backend("openai", servers=urls, model="Qwen/Qwen3-8B")
    ctrl = ModelController(backend, ChatFormatter(system=SYSTEM), parse=JsonParser(schema=True), max_tokens=256)
    cog.assign(ids, ctrl)                    # these agents now use it (also while running)
    cog.assign(ids, model="Qwen/Qwen3-32B")  # the same controller, another model of the backend

Constrained decoding schemas and tool definitions are built from the skills offered to models
(murmind.skillkit), so a newly registered skill, preset or composite shows up in them without further work.

Playbooks (murmind.skillkit.Playbook) offered for a decision come in `obs.playbooks`, ordered by
name. The formatters put them ahead of the changing part of the input (ChatFormatter: in the
system message), so that a server's prefix cache keeps them: in full, or, in progressive mode,
by name and description with a `read_skill` tool (JSON: a "read_skill" list) whose text comes
back in the next observation (`obs.playbook_text`, placed after the observation).

Skill transfer (murmind.skilllearn.SkillTransfer with model shares): the agent's own learned skills
come in `obs.shareable`, and the parsers offer a `share_skill` tool over them (JSON: a "share_skill"
list of {"skill", "to"}); skills received from neighbors come in `obs.skills_received`.
"""

from __future__ import annotations

import dataclasses
import json
import re
from dataclasses import dataclass
from typing import Callable, Protocol

from murmind import registry
from murmind.agents import Decision, Event, Observation
from murmind.inference import ModelController, Request, Ticket, decision_schema, default_prompt, parse_json_decision

__all__ = ["ModelBackend", "ObservationFormatter", "DecisionParser", "ModelInput", "JsonFormatter", "TextFormatter",
           "ChatFormatter", "JsonParser", "ToolCallParser", "skill_schemas", "decision_schema", "skill_tools",
           "register_backend", "make_backend", "ModelController", "render_playbooks", "READ_TOOL", "SHARE_TOOL"]


# ---- the three protocols -------------------------------------------------------------------
class ModelBackend(Protocol):
    """Takes requests and returns answers later, mapped to simulated time.

    `poll(now)` returns the tickets whose answers are available at simulated time `now` (and
    marks them done); `drain(now)` waits for every request (synchronous mode).
    """

    name: str
    model: str | None

    def submit(self, request: Request) -> Ticket: ...

    def poll(self, now: float) -> list[Ticket]: ...

    def drain(self, now: float) -> list[Ticket]: ...

    @property
    def busy(self) -> int: ...

    def close(self) -> None: ...


@dataclass
class ModelInput:
    """What a formatter may return besides plain prompt text."""

    text: str | None = None  # prompt text (also used to count tokens)
    messages: list[dict] | None = None  # chat messages, e.g. [{"role": "system", ...}, {"role": "user", ...}]
    images: list | None = None  # URLs, data URLs, encoded bytes or uint8 arrays


class ObservationFormatter(Protocol):
    def __call__(self, agent_id: int, event: Event, obs: Observation) -> str | list[dict] | ModelInput: ...


class DecisionParser(Protocol):
    """`parse(text) -> Decision`; raise ValueError for an answer that cannot be used.

    Optional attributes: `schema` (JSON schema for constrained decoding) and `tools` (tool
    definitions); a request carries them to the backend.
    """

    def __call__(self, text: str) -> Decision: ...


# ---- formatters ----------------------------------------------------------------------------
def render_playbooks(playbooks: list[dict] | None, text: dict | None = None) -> str:
    """Markdown for offered playbooks (in full, or name and description with a note on read_skill), or for the
    texts an agent read (`text`: name -> instructions)."""
    if text:
        return "\n\n".join(f"Playbook {k} (you asked to read it):\n{v}" for k, v in text.items())
    if not playbooks:
        return ""
    out = ["Playbooks: guidance on when and how to use your skills and messages."]
    for p in playbooks:
        out.append(f"## {p['name']}\n{p['description']}" + (f"\n\n{p['instructions']}" if "instructions" in p else ""))
    if any("instructions" not in p for p in playbooks):
        out.append(f"To read a playbook, call {READ_TOOL} with its name; its text comes with your next observation.")
    return "\n\n".join(out)


class JsonFormatter:
    """The observation as one compact JSON object (same text as inference.default_prompt): system, playbooks and the
    offered skills ahead of the event and the observation (stable_first=False: the skills inside the observation)."""

    def __init__(self, system: str = "", stable_first: bool = True):
        self.system = system
        self.stable_first = stable_first

    def __call__(self, agent_id: int, event: Event, obs: Observation) -> str:
        return default_prompt(agent_id, event, obs, self.system, self.stable_first)


class TextFormatter:
    """The observation as short plain-text lines, for models that read prose better than JSON."""

    def __init__(self, system: str = ""):
        self.system = system

    def __call__(self, agent_id: int, event: Event, obs: Observation) -> str:
        o = obs.to_dict()
        s = o["self"]
        ev = event.to_dict()
        kind, _ = ev.pop("kind"), ev.pop("time")
        lines = [self.system] if self.system else []
        if obs.playbooks:
            lines.append(render_playbooks(obs.playbooks))
        lines.append(f"Time {o['time']} s. Woken by: {kind}" + (f" {json.dumps(ev)}" if ev else "") + ".")
        lines.append(f"You: type {s['type']}, position {s['position']}, heading {s['heading']}, speed {s['speed']} m/s, "
                     f"skill {s['skill']} ({s['status']}).")
        if o["neighbors"]:
            lines.append("Neighbors (position relative to you):")
            lines += [f"- {n['ref']}: type {n['type']}, at {n['rel']}, {n['distance']} m away, heading {n['heading']}"
                      for n in o["neighbors"]]
        else:
            lines.append("No neighbors in sight.")
        lines += [f"Message from {m['from']} at {m['time']} s: {m['text']}" for m in o["inbox"]]
        if o["memory"]:
            lines.append(f"Memory: {json.dumps(o['memory'])}")
        for name, readings in o.get("sensors", {}).items():
            lines.append(f"{name}: {json.dumps(readings)}")
        if "error" in o:
            lines.append(f"Your last answer was rejected: {o['error']}")
        if obs.skills_received:
            lines.append("Skills received: " + ", ".join(f"{r['skill']} from {r['from']}" for r in obs.skills_received) + ".")
        if obs.shareable:
            lines.append(f"Skills you can send to neighbors ({SHARE_TOOL}): {', '.join(obs.shareable)}.")
        if obs.playbook_text:
            lines.append(render_playbooks(None, obs.playbook_text))
        return "\n".join(lines)


class ChatFormatter:
    """Chat messages: an optional system message and a user message from another formatter.

    `images(agent_id, event, obs) -> list | None` adds images (e.g. from a camera sensor) for
    vision-language models.
    """

    def __init__(self, inner: Callable | None = None, system: str = "", images: Callable | None = None):
        self.inner = inner or JsonFormatter()
        self.system = system
        self.images = images

    def __call__(self, agent_id: int, event: Event, obs: Observation) -> ModelInput:
        system = self.system
        if system and obs.playbooks:  # in the system message, where a prefix cache keeps them
            system = f"{system}\n\n{render_playbooks(obs.playbooks)}"
            obs = dataclasses.replace(obs, playbooks=None)
        user = self.inner(agent_id, event, obs)
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
        return ModelInput(text=user, messages=msgs, images=self.images(agent_id, event, obs) if self.images else None)


# ---- skill schemas -------------------------------------------------------------------------
def skill_schemas(names: list[str] | None = None, **bounds) -> list[dict]:
    """Skills offered to models: [{"name", "description", "parameters"}] (murmind.skillkit.skill_schemas)."""
    from murmind import skillkit

    return skillkit.skill_schemas(names, **bounds)


MESSAGE_TOOL = "send_message"
MEMORY_TOOL = "remember"
READ_TOOL = "read_skill"
SHARE_TOOL = "share_skill"


def skill_tools(names: list[str] | None = None, messages: bool = True, memory: bool = True, readable: list | None = None,
                shareable: list | None = None, **bounds) -> list[dict]:
    """Tool definitions (OpenAI format): one tool per skill, plus sending a message and remembering facts, read_skill
    over the `readable` playbooks (progressive disclosure) and share_skill over the `shareable` skills (skill transfer)."""
    tools = []
    for s in skill_schemas(names, **bounds):
        p = json.loads(json.dumps(s["parameters"]))
        p.setdefault("properties", {})["timeout"] = {"type": "number", "description": "seconds before you are woken again"}
        tools.append({"type": "function", "function": {"name": s["name"], "description": s.get("description", ""),
                                                       "parameters": p}})
    if messages:
        tools.append({"type": "function", "function": {
            "name": MESSAGE_TOOL, "description": "Send a short text to nearby robots (or to one neighbor handle).",
            "parameters": {"type": "object", "properties": {"text": {"type": "string"}, "to": {"type": "string"}},
                           "required": ["text"]}}})
    if memory:
        tools.append({"type": "function", "function": {
            "name": MEMORY_TOOL, "description": "Keep facts; they come back in your observation next time.",
            "parameters": {"type": "object"}}})
    if readable:
        tools.append({"type": "function", "function": {
            "name": READ_TOOL, "description": "Read the full text of a playbook; it comes with your next observation.",
            "parameters": {"type": "object", "properties": {"name": {"type": "string", "enum": list(readable)}},
                           "required": ["name"]}}})
    if shareable:
        tools.append({"type": "function", "function": {
            "name": SHARE_TOOL, "description": "Send one of your learned skills to nearby robots (or to one neighbor handle).",
            "parameters": {"type": "object", "properties": {"skill": {"type": "string", "enum": list(shareable)},
                                                            "to": {"type": "string"}}, "required": ["skill"]}}})
    return tools


# ---- parsers -------------------------------------------------------------------------------
class _Offered:
    """Rebuilds a schema when the set of skills offered to models changes (a skill registered while running)."""

    def __init__(self, names, build):
        self.names, self.build, self.key, self.value = names, build, None, None

    def get(self):
        from murmind import skillkit

        key = tuple((s.name, s.tool) for s in skillkit.tools(self.names))
        if key != self.key:
            self.key, self.value = key, self.build()
        return self.value


class JsonParser:
    """A JSON object with skill_calls / messages / memory (or a single call).

    schema=True sends `decision_schema(skills)` with each request for constrained decoding (kept
    up to date with the registered skills); a dict is used as the schema; None sends none.
    """

    def __init__(self, schema: bool | dict | None = None, skills: list[str] | None = None, strict_args: bool = False,
                 readable: list[str] | None = None, shareable: list[str] | None = None, **bounds):
        self._fixed = None if schema is True else (schema or None)
        self._live = _Offered(skills, lambda: decision_schema(skills, strict_args, readable=readable, shareable=shareable,
                                                              **bounds)) if schema is True else None
        self._args = (schema, strict_args, bounds)
        self._restricted: dict = {}

    def restrict(self, names: list[str] | None, readable: list[str] | None = None,
                 shareable: list[str] | None = None) -> JsonParser:
        """The same parser with the schema over only these skills (None: all), a read_skill list over the
        `readable` playbooks and a share_skill list over the `shareable` skills (a live schema only; a fixed one is kept)."""
        if self._live is None:
            return self
        key = (tuple(names) if names is not None else None, tuple(readable)) if readable else tuple(names)
        if shareable:
            key = (key, tuple(shareable))
        if key not in self._restricted:
            schema, strict_args, bounds = self._args
            self._restricted[key] = JsonParser(schema, None if names is None else list(names), strict_args,
                                               list(readable) if readable else None,
                                               list(shareable) if shareable else None, **bounds)
        return self._restricted[key]

    @property
    def schema(self) -> dict | None:
        return self._live.get() if self._live is not None else self._fixed

    def __call__(self, text: str) -> Decision:
        return parse_json_decision(text)


_TOOL_TAG = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


class ToolCallParser:
    """Tool calls -> Decision: one call per skill tool, `send_message`, `remember`, `read_skill` and `share_skill`
    (see skill_tools).

    Accepts the backend's tool-call JSON ({"tool_calls": [{"name", "arguments"}]}), text with
    <tool_call>{...}</tool_call> tags (Hermes / Qwen style), or a bare {"name", "arguments"} object.
    """

    schema = None

    def __init__(self, skills: list[str] | None = None, tools: list[dict] | None = None, **bounds):
        self._fixed = tools
        self._live = _Offered(skills, lambda: skill_tools(skills, **bounds)) if tools is None else None
        self._bounds = bounds
        self._restricted: dict = {}

    def restrict(self, names: list[str] | None, readable: list[str] | None = None,
                 shareable: list[str] | None = None) -> ToolCallParser:
        """The same parser with tool definitions for only these skills (None: all), read_skill over the
        `readable` playbooks and share_skill over the `shareable` skills (live tools only)."""
        if self._live is None:
            return self
        key = (tuple(names) if names is not None else None, tuple(readable)) if readable else tuple(names)
        if shareable:
            key = (key, tuple(shareable))
        if key not in self._restricted:
            if readable or shareable:
                n, r, sh = None if names is None else list(names), list(readable or []), list(shareable or [])
                p = ToolCallParser(n, tools=None, **self._bounds)
                p._live = _Offered(n, lambda: skill_tools(n, readable=r or None, shareable=sh or None, **self._bounds))
                self._restricted[key] = p
            else:
                self._restricted[key] = ToolCallParser(list(names), **self._bounds)
        return self._restricted[key]

    @property
    def tools(self) -> list[dict]:
        return self._live.get() if self._live is not None else self._fixed

    @staticmethod
    def _calls(text: str) -> list[dict]:
        s = text.strip()
        if s.startswith("{"):
            try:
                d = json.loads(s)
            except json.JSONDecodeError:
                d = None
            if isinstance(d, dict):
                if "tool_calls" in d:
                    return list(d["tool_calls"] or [])
                if "name" in d:
                    return [d]
        found = _TOOL_TAG.findall(s)
        if not found:
            raise ValueError("answer has no tool call")
        try:
            return [json.loads(f) for f in found]
        except json.JSONDecodeError as e:
            raise ValueError(f"tool call is not valid JSON: {e.msg}") from None

    def __call__(self, text: str) -> Decision:
        calls, messages, memory, read, share = [], [], None, [], []
        for c in self._calls(text):
            args = c.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args) if args.strip() else {}
                except json.JSONDecodeError as e:
                    raise ValueError(f"arguments of {c.get('name')} are not valid JSON: {e.msg}") from None
            if not isinstance(args, dict) or not isinstance(c.get("name"), str):
                raise ValueError("a tool call needs a name and an arguments object")
            if c["name"] == MESSAGE_TOOL:
                messages.append({"text": str(args.get("text", "")), "to": args.get("to")})
            elif c["name"] == MEMORY_TOOL:
                memory = {**(memory or {}), **args}
            elif c["name"] == READ_TOOL:
                read.append(str(args.get("name", "")))
            elif c["name"] == SHARE_TOOL:
                share.append({"skill": str(args.get("skill", args.get("name", ""))), "to": args.get("to")})
            else:
                args = dict(args)
                timeout = args.pop("timeout", None)
                calls.append({"skill": c["name"], "args": args, "timeout": timeout})
        return Decision.from_dict({"skill_calls": calls, "messages": messages, "memory": memory, "read_skill": read,
                                   "share_skill": share})


# ---- registry ------------------------------------------------------------------------------
for _name, _obj in (("json", JsonFormatter), ("text", TextFormatter), ("chat", ChatFormatter)):
    registry.register("formatter", _name, _obj)
registry.register("parser", "json", JsonParser)
registry.register("parser", "tool_calls", ToolCallParser)


def register_backend(name: str, factory: Callable[..., ModelBackend], **meta) -> None:
    """Make a backend available by name (e.g. to scenario files): factory(**options) -> backend."""
    registry.register("backend", name, factory, **meta)


def make_backend(name: str, **options) -> ModelBackend:
    """A backend by its registered name: "mock", "openai", "function" or a plugin's."""
    return registry.get("backend", name)(**options)
