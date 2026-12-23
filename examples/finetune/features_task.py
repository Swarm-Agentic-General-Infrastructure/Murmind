"""Plugin for features.yaml: a deterministic mock model for tool calls, and per-robot skill libraries to start from.

The mock answers from the request alone (its tools, its chat messages and the model name), so a run in fast mode
depends only on its seed: the same situation gets the same answer when it is replayed. A request to the adapter
model ("mock-lora-v1") is answered by a different rule, so a switch shows up in the decisions.
"""

from __future__ import annotations

import json
import zlib

from murmind.models import MEMORY_TOOL, MESSAGE_TOOL, READ_TOOL


def _text(request) -> str:
    msgs = request.messages or [{"role": "user", "content": request.prompt}]
    return "\n".join(m["content"] if isinstance(m["content"], str) else json.dumps(m["content"]) for m in msgs)


def mock_model(adapter: str = "mock-lora-v1"):
    """fn(request) -> answer text for a FunctionBackend: one tool call, chosen by a hash of the input."""

    def fn(request) -> str:
        names = [t["function"]["name"] for t in request.tools or []]
        skills = [n for n in names if n not in (MESSAGE_TOOL, MEMORY_TOOL, READ_TOOL)]
        text = _text(request)
        h = zlib.crc32(text.encode())
        calls = []
        if READ_TOOL in names and "playbook_text" not in text and h % 3 == 0:
            readable = next(t for t in request.tools if t["function"]["name"] == READ_TOOL)
            calls.append({"name": READ_TOOL, "arguments": {"name": readable["function"]["parameters"]["properties"]["name"]["enum"][0]}})
        if request.model == adapter:  # the adapter prefers the robot's own learned skills
            own = [s for s in skills if s not in ("explore", "search", "pick_up", "bring_home", "go_to_site")]
            skill = own[0] if own else "search"
        else:
            skill = skills[h % len(skills)] if skills else "explore"
        calls.append({"name": skill, "arguments": {"timeout": 8.0}})
        if h % 5 == 0:
            calls.append({"name": MESSAGE_TOOL, "arguments": {"text": f"doing {skill}"}})
        return json.dumps({"content": "", "tool_calls": calls})

    return fn


class GiveLibraries:
    """At build time: put `skill` into the own library of every `every`-th robot (so robots are offered different tools)."""

    def __init__(self, run, skill: str, every: int = 2):
        for a in range(0, run.world.n, every):
            run.libraries.add(a, skill)
