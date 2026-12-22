"""Murmind: large-scale agent-based simulator for embodied swarms with foundation-model-based controllers."""

import importlib

# Loaded on first use, so that light tools (murmind.serve, murmind.loadtest) run without the GPU stack.
_EXPORTS = {"AgentSpec": "world", "World": "world", "WorldConfig": "world", "Skill": "skills",
            "Recorder": "recording", "Recording": "recording", "FieldGrid": "fields", "skill": "skillkit",
            "Param": "skillkit", "SkillContext": "skillkit"}

__all__ = sorted(_EXPORTS)
__version__ = "0.0.1"


def __getattr__(name):
    if name in _EXPORTS:
        return getattr(importlib.import_module(f"murmind.{_EXPORTS[name]}"), name)
    raise AttributeError(f"module 'murmind' has no attribute {name!r}")
