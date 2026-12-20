"""Murmind: large-scale embodied swarm simulation, powered by foundation models."""

from murmind.world import AgentSpec, World, WorldConfig
from murmind.skills import Skill
from murmind.recording import Recorder, Recording

__all__ = ["AgentSpec", "Recorder", "Recording", "Skill", "World", "WorldConfig"]
__version__ = "0.0.1"
