"""Local communication: messages reach only nearby agents, late, and sometimes not at all.

A broadcast goes to the sender's current neighbors within the channel range; a direct message
goes to one neighbor. There is no global channel. Every message is counted in tokens, as a
communication cost.

Skills travel on the same channel (`send_skill`, murmind.skilllearn.SkillTransfer): the message
carries a skill's name, kind and definition, with the same range, delay and loss as text. A skill
message is not cut (a cut definition is useless); it goes into a separate inbox (`skill_inbox`),
does not wake the receiver by itself and is counted in its own statistics (`skill_messages`,
`skill_deliveries`, `skill_dropped`, `skill_tokens`).
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from murmind import registry
from murmind.inference import count_tokens


@dataclass
class ChannelConfig:
    range: float = 3.0  # meters
    delay: float = 0.1  # seconds of simulated time
    drop: float = 0.0  # probability that one delivery is lost
    max_tokens: int = 64  # longer messages are cut


@dataclass
class _Mail:
    sender: int
    text: str
    sent: float
    arrive: float
    to: int
    skill: dict | None = None  # a skill message (send_skill): name, kind, definition, ...


class LocalChannel:
    def __init__(self, n_agents: int, cfg: ChannelConfig | None = None, seed: int = 0):
        self.cfg = cfg or ChannelConfig()
        self.rng = np.random.default_rng(seed)
        self.in_transit: list[_Mail] = []
        self.inbox: list[list[_Mail]] = [[] for _ in range(n_agents)]
        self.stats = {"messages": 0, "deliveries": 0, "dropped": 0, "tokens": 0}
        self.skill_inbox: dict[int, list[_Mail]] = {}  # agent -> skill messages arrived, in order

    def send(self, now: float, sender: int, text: str, recipients: np.ndarray) -> None:
        text = text[: self.cfg.max_tokens * 4]
        self.stats["messages"] += 1
        self.stats["tokens"] += count_tokens(text)
        for r in np.asarray(recipients, int):
            if self.rng.random() < self.cfg.drop:
                self.stats["dropped"] += 1
                continue
            self.in_transit.append(_Mail(sender, text, now, now + self.cfg.delay, int(r)))

    def send_skill(self, now: float, sender: int, skill: dict, recipients: np.ndarray) -> int:
        """Send a skill (a JSON-able dict) to these recipients; returns its size in tokens. Each delivery may be
        lost like a text message's."""
        tokens = count_tokens(json.dumps(skill, sort_keys=True, default=str))
        st = self.stats
        st["skill_messages"] = st.get("skill_messages", 0) + 1
        st["skill_tokens"] = st.get("skill_tokens", 0) + tokens
        for r in np.asarray(recipients, int):
            if self.rng.random() < self.cfg.drop:
                st["skill_dropped"] = st.get("skill_dropped", 0) + 1
                continue
            self.in_transit.append(_Mail(sender, "", now, now + self.cfg.delay, int(r), skill))
        return tokens

    def deliver(self, now: float) -> np.ndarray:
        """Move arrived messages into inboxes (skill messages into skill_inbox); return the agents that got text."""
        got, keep, skills = [], [], 0
        for m in self.in_transit:
            if m.arrive <= now:
                if m.skill is not None:
                    self.skill_inbox.setdefault(m.to, []).append(m)
                    skills += 1
                    continue
                self.inbox[m.to].append(m)
                got.append(m.to)
            else:
                keep.append(m)
        self.in_transit = keep
        self.stats["deliveries"] += len(got)
        if skills:
            self.stats["skill_deliveries"] = self.stats.get("skill_deliveries", 0) + skills
        return np.unique(np.array(got, int))

    def take(self, agent: int) -> list[_Mail]:
        mail, self.inbox[agent] = self.inbox[agent], []
        return mail

    def take_skills(self) -> list[_Mail]:
        """Every skill message arrived since the last call, by receiver (in agent order), each in arrival order."""
        out = [m for a in sorted(self.skill_inbox) for m in self.skill_inbox[a]]
        self.skill_inbox = {}
        return out

    # ---- checkpoints (murmind.checkpoint) ----------------------------------------------------
    def state_dict(self) -> dict:
        d = {"rng": self.rng.bit_generator.state, "stats": self.stats,
             "in_transit": [_dump(m) for m in self.in_transit],
             "inbox": {a: [_dump(m) for m in box] for a, box in enumerate(self.inbox) if box}}
        if self.skill_inbox:
            d["skill_inbox"] = {a: [_dump(m) for m in box] for a, box in self.skill_inbox.items()}
        return d

    def load_state_dict(self, d: dict) -> None:
        self.rng.bit_generator.state = d["rng"]
        self.stats = dict(d["stats"])
        self.in_transit = [_Mail(**m) for m in d["in_transit"]]
        self.inbox = [[] for _ in range(len(self.inbox))]
        for a, box in d["inbox"].items():
            self.inbox[int(a)] = [_Mail(**m) for m in box]
        self.skill_inbox = {int(a): [_Mail(**m) for m in box] for a, box in d.get("skill_inbox", {}).items()}


def _dump(m: _Mail) -> dict:
    """A mail as a dict; text mails without the skill key (checkpoints as before skills travelled)."""
    from dataclasses import asdict

    d = asdict(m)
    if d["skill"] is None:
        del d["skill"]
    return d


def local_channel(n_agents: int, seed: int = 0, range: float = 3.0, delay: float = 0.1, drop: float = 0.0,
                  max_tokens: int = 64) -> LocalChannel:
    """A LocalChannel for n_agents with the given ChannelConfig."""
    return LocalChannel(n_agents, ChannelConfig(range, delay, drop, max_tokens), seed=seed)


registry.register("channel", "local", local_channel, description="text messages to neighbors in range, late and lossy")
