"""Local communication: messages reach only nearby agents, late, and sometimes not at all.

A broadcast goes to the sender's current neighbors within the channel range; a direct message
goes to one neighbor. There is no global channel. Every message is counted in tokens, as a
communication cost.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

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


class LocalChannel:
    def __init__(self, n_agents: int, cfg: ChannelConfig | None = None, seed: int = 0):
        self.cfg = cfg or ChannelConfig()
        self.rng = np.random.default_rng(seed)
        self.in_transit: list[_Mail] = []
        self.inbox: list[list[_Mail]] = [[] for _ in range(n_agents)]
        self.stats = {"messages": 0, "deliveries": 0, "dropped": 0, "tokens": 0}

    def send(self, now: float, sender: int, text: str, recipients: np.ndarray) -> None:
        text = text[: self.cfg.max_tokens * 4]
        self.stats["messages"] += 1
        self.stats["tokens"] += count_tokens(text)
        for r in np.asarray(recipients, int):
            if self.rng.random() < self.cfg.drop:
                self.stats["dropped"] += 1
                continue
            self.in_transit.append(_Mail(sender, text, now, now + self.cfg.delay, int(r)))

    def deliver(self, now: float) -> np.ndarray:
        """Move arrived messages into inboxes; return the agents that got mail."""
        got, keep = [], []
        for m in self.in_transit:
            if m.arrive <= now:
                self.inbox[m.to].append(m)
                got.append(m.to)
            else:
                keep.append(m)
        self.in_transit = keep
        self.stats["deliveries"] += len(got)
        return np.unique(np.array(got, int))

    def take(self, agent: int) -> list[_Mail]:
        mail, self.inbox[agent] = self.inbox[agent], []
        return mail
