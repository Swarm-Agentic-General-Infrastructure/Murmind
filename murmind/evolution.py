"""Evolution inside a run: agents that have gathered enough energy reproduce next to themselves.

The simulator provides the mechanism; the rule is the user's. Deaths happen on the GPU when an
agent's energy runs out (murmind.ecology). Births happen here, a few times per simulated
second: every living agent whose energy is at least `reproduce_at` may have one offspring,
placed beside it in a free (dead) slot. The `reproduce` function decides the offspring's
traits and how energy is split; the default copies the parent's traits with Gaussian
mutation and halves the energy. Energy and generation are agent attributes (World.attr). Nothing global is used to choose a parent: an agent
reproduces from its own energy, at its own position.

The traits are the agent's skill parameters (8 numbers, see Skill). A Genome names them and
gives their bounds and mutation sizes. Other heritable properties follow births through
`on_birth` callbacks (children, parents); murmind.skilllearn.SkillLibraries passes each agent's
skill library on this way. Each birth is logged (time, child, parent, generation),
so lineages can be rebuilt, and `stats()` summarizes the traits of the living.

For evolution by generations instead (run, score every agent, breed the next population
outside the simulator), use World.agent_state() after a run and World.spawn() to start the
next one; no Lifecycle is needed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from murmind.ecology import GENERATION
from murmind.skills import N_PARAMS, Skill


@dataclass
class Genome:
    names: list[str]
    low: np.ndarray
    high: np.ndarray
    sigma: np.ndarray  # mutation size per trait (standard deviation); 0 keeps a trait fixed

    def __post_init__(self):
        for k in ("low", "high", "sigma"):
            setattr(self, k, np.asarray(getattr(self, k), np.float32))
        assert len(self.names) == len(self.low) == len(self.high) == len(self.sigma) <= N_PARAMS

    def mutate(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        y = x[..., : len(self.names)] + rng.normal(0, 1, x[..., : len(self.names)].shape) * self.sigma
        out = x.copy()
        out[..., : len(self.names)] = np.clip(y, self.low, self.high)
        return out

    def random(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.uniform(self.low, self.high, (n, len(self.names))).astype(np.float32)


def forage_genome(sigma_scale: float = 0.05) -> Genome:
    """Traits of the FORAGE skill, all free to evolve except obstacle avoidance."""
    names = ["align", "cohere", "separate", "speed", "noise", "w_obstacle", "w_resource", "slow_on_food"]
    low = [0.0, 0.0, 0.0, 0.1, 0.0, 3.0, 0.0, 0.0]
    high = [2.0, 1.0, 1.0, 1.0, 0.5, 3.0, 3.0, 1.0]
    sigma = [(h - lo) * sigma_scale for lo, h in zip(low, high)]
    return Genome(names, low, high, sigma)


def default_reproduce(genome: Genome) -> Callable:
    """Offspring copies the parent's traits with mutation; parent and child share its energy."""

    def reproduce(parent_params: np.ndarray, parent_energy: np.ndarray, rng: np.random.Generator):
        child = genome.mutate(parent_params, rng)
        e = parent_energy / 2
        return child, e, e  # child traits, child energy, parent energy afterwards

    return reproduce


@dataclass
class Lifecycle:
    world: object
    genome: Genome
    skill: Skill = Skill.FORAGE
    reproduce_at: float = 4.0  # energy needed to have an offspring
    birth_radius: float = 0.6  # offspring appear this far from the parent
    rate_hz: float = 2.0  # how often births are processed (simulated time)
    reproduce: Callable | None = None  # (parent params, parent energy, rng) -> (child params, child energy, parent energy)
    log_path: str | None = None  # births as JSON lines
    seed: int = 0
    # called after each round of births with (children, parents) slot arrays, e.g. to pass on other heritable
    # properties such as a skill library (murmind.skilllearn.SkillLibraries.attach)
    on_birth: list = field(default_factory=list)
    births: int = field(init=False, default=0)
    deaths_seen: int = field(init=False, default=0)

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)
        self.reproduce = self.reproduce or default_reproduce(self.genome)
        self.world.add_attribute("generation", **GENERATION)
        self.every = max(1, round(self.world.cfg.physics_hz / self.rate_hz))
        self._log = open(self.log_path, "w") if self.log_path else None
        self._was_alive = self.world.alive.numpy().astype(bool)
        self.world.attach(self)

    def on_tick(self, world) -> None:
        if world.tick % self.every == 0 and world.tick > 0:
            self.step()

    def step(self) -> None:
        w = self.world
        alive = w.alive.numpy().astype(bool)
        self.deaths_seen += int((self._was_alive & ~alive).sum())
        energy = w.energy.numpy()
        free = np.nonzero(~alive)[0]
        parents = np.nonzero(alive & (energy >= self.reproduce_at))[0]
        if len(free) and len(parents):
            parents = self.rng.permutation(parents)[: len(free)]  # more parents than room: a random subset
            slots = free[: len(parents)]
            params = w.params.numpy().reshape(w.n, -1)
            child_p, child_e, parent_e = self.reproduce(params[parents], energy[parents], self.rng)
            a = self.rng.uniform(0, 2 * np.pi, len(parents))
            pos = w.pos.numpy()[parents, :2] + self.birth_radius * np.c_[np.cos(a), np.sin(a)]
            h = w.cfg.half_size - 0.3
            pos = np.clip(pos, -h, h)
            e = w.energy.numpy()
            e[parents] = parent_e
            w.energy.assign(e)
            gen = self.generation[parents] + 1
            w.spawn(slots, pos, self.skill, child_p, energy=child_e, generation=gen)
            self.births += len(slots)
            if self._log:
                for c, p_, g in zip(slots, parents, gen):
                    self._log.write(json.dumps({"t": round(w.time, 2), "child": int(c), "parent": int(p_), "gen": int(g)}) + "\n")
            alive[slots] = True
            for fn in self.on_birth:
                fn(slots, parents)
        self._was_alive = alive

    # ---- checkpoints (murmind.checkpoint) ----------------------------------------------------
    def state_dict(self) -> dict:
        return {"rng": self.rng.bit_generator.state, "births": self.births, "deaths_seen": self.deaths_seen,
                "was_alive": self._was_alive}

    def load_state_dict(self, d: dict) -> None:
        self.rng.bit_generator.state = d["rng"]
        self.births, self.deaths_seen = int(d["births"]), int(d["deaths_seen"])
        self._was_alive = np.asarray(d["was_alive"], bool)

    def reseed(self, seed: int) -> None:
        self.rng = np.random.default_rng([self.seed, seed])

    @property
    def generation(self) -> np.ndarray:
        """Number of ancestors of each agent slot (a copy of the world's "generation" attribute)."""
        return self.world.attr["generation"].numpy()

    def stats(self) -> dict:
        """Population and the traits of the living: mean and standard deviation of each."""
        w = self.world
        alive = w.alive.numpy().astype(bool)
        out = {"alive": int(alive.sum()), "births": self.births, "deaths": self.deaths_seen}
        if not alive.any():
            return out
        x = w.params.numpy().reshape(w.n, -1)[alive, : len(self.genome.names)]
        for k, name in enumerate(self.genome.names):
            if self.genome.sigma[k] > 0:
                out[name] = float(x[:, k].mean())
                out[name + "_sd"] = float(x[:, k].std())
        g = self.generation[alive]
        out["generation_mean"] = float(g.mean())
        out["generation_max"] = int(g.max())
        out["energy_mean"] = float(w.energy.numpy()[alive].mean())
        return out

    def close(self) -> None:
        if self._log:
            self._log.close()
            self._log = None
        self.world.detach(self)
