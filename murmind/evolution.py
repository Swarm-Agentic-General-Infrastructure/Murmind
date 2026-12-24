"""Evolution inside a run: agents that meet a reproduction rule have offspring next to themselves.

The simulator provides the mechanism; the rule is the user's. Deaths happen on the GPU when an
agent's energy runs out (murmind.ecology) or when the user kills it. Births happen here, a few times
per simulated second: every living agent for which the reproduction rule `ready` holds may have one
offspring, placed beside it in a free (dead) slot. The default rule is the agent's own energy:
`energy >= reproduce_at`. Any other rule is a function of the world that marks the agents that may
reproduce (`at_least("collected", 5)` or the user's own); a rule that reads only each agent's own
quantities, such as its attributes, keeps selection local. Nothing global is used to choose a parent:
when there are more parents than free slots, a random subset of them reproduces.

The `reproduce` function decides the offspring's traits and how energy is split; the default copies
the parent's traits with Gaussian mutation and halves the energy. The offspring's skill is `skill`,
the parent's own skill (`offspring_skill="inherit"`), or what a user function chooses
(`offspring_skill=fn(world, parents, rng) -> skill per child`).

The traits are the leading parameters of a skill, as many as the skill declares (murmind.skillkit). A
Genome names them and gives their bounds and mutation sizes; `Genome.for_skill` builds one from the
skill's declared parameters. A population that runs several skills has one Genome per skill
(`genome={"forage": ..., "graze": ...}`): a child that runs its parent's skill gets the parent's traits
mutated by that skill's genome, a child that runs another skill gets that skill's default parameters.
Other heritable properties follow births through `on_birth` callbacks (children, parents);
murmind.skilllearn.SkillLibraries passes each agent's skill library on this way. Each birth is logged
(time, child, parent, generation), so lineages can be rebuilt, and `stats()` summarizes the traits of
the living.

A population policy (`population=`, a PopulationPolicy) bounds the number alive while selection by the
reproduction rule goes on. At each birth round, after deaths, with N alive:

    fixed     births earned by the rule are allowed up to the target (default: the number alive when
              the Lifecycle starts); the slots still free below the target are refilled
    floor     earned births as without a policy; below the minimum, slots are refilled up to it
    cap       earned births only up to the maximum; no refills
    logistic  earned births only up to the capacity K; each round adds r * N * (1 - N / K) * dt to a
              running sum (dt the time between rounds), and its whole part is the number of agents
              the round brings in, refilled where earned births fall short

A refill is a birth without the rule: its parent is chosen among the living by a parent rule (kind
"parent": uniform, fitness, tournament, local, or the user's own). Refills go through the same
`reproduce` and `on_birth` path as earned births, so traits, skill libraries and generation are
inherited; they are logged with "refill": true, and `reproduce` or an `on_birth` callback that takes the
keyword `refill` gets a boolean mask of them. Earned births come first; a population with no living
agent cannot be refilled.

For evolution by generations instead (run, score every agent, breed the next population
outside the simulator), use World.agent_state() after a run and World.spawn() to start the
next one; no Lifecycle is needed.
"""

from __future__ import annotations

import inspect
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from murmind import registry, skillkit
from murmind.ecology import GENERATION
from murmind.skills import Skill


@dataclass
class Genome:
    names: list[str]
    low: np.ndarray
    high: np.ndarray
    sigma: np.ndarray  # mutation size per trait (standard deviation); 0 keeps a trait fixed

    def __post_init__(self):
        for k in ("low", "high", "sigma"):
            setattr(self, k, np.asarray(getattr(self, k), np.float32))
        assert len(self.names) == len(self.low) == len(self.high) == len(self.sigma), "one bound and sigma per trait"

    def __len__(self) -> int:
        return len(self.names)

    def mutate(self, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        y = x[..., : len(self.names)] + rng.normal(0, 1, x[..., : len(self.names)].shape) * self.sigma
        out = x.copy()
        out[..., : len(self.names)] = np.clip(y, self.low, self.high)
        return out

    def random(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.uniform(self.low, self.high, (n, len(self.names))).astype(np.float32)

    @classmethod
    def for_skill(cls, skill, sigma_scale: float = 0.05, fixed=(), bounds: dict | None = None,
                  half_size: float | None = None, max_speed: float | None = None) -> "Genome":
        """The traits of a skill: all of its declared parameters, in order, with their declared bounds.

        A bound that is infinite or names the agent's context ("max_speed") needs a value: from `bounds`
        ({name: (low, high)}) or from `half_size` and `max_speed`. Mutation size is `sigma_scale` times a trait's
        range; the traits in `fixed` do not mutate."""
        spec = skillkit.get(skill)
        if isinstance(spec, skillkit.Composite):
            raise skillkit.SkillError(f"'{spec.name}' is a composite skill; traits belong to code skills and presets")
        ctx = type("Ctx", (), {"half_size": half_size, "max_speed": max_speed})()
        bounds = dict(bounds or {})
        unknown = (set(bounds) | set(fixed)) - set(spec.runs.params)
        if unknown:
            raise skillkit.SkillError(f"skill '{spec.name}' has no parameter {', '.join(sorted(unknown))}")
        names, low, high, sigma = [], [], [], []
        for name, p in spec.runs.params.items():
            lo, hi = bounds.get(name, (p.low, p.high))
            lo, hi = skillkit._resolve(lo, ctx), skillkit._resolve(hi, ctx)
            if not (math.isfinite(lo) and math.isfinite(hi)):
                raise skillkit.SkillError(f"trait '{name}' of '{spec.name}' has the bounds ({lo}, {hi}); give finite ones "
                                          f"in bounds={{'{name}': (low, high)}}")
            names.append(name)
            low.append(lo)
            high.append(hi)
            sigma.append(0.0 if name in fixed else (hi - lo) * sigma_scale)
        return cls(names, low, high, sigma)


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


def at_least(attribute: str, threshold: float) -> Callable:
    """Reproduction rule: an agent may reproduce when its own `attribute` is at least `threshold`."""

    def ready(world) -> np.ndarray:
        return world.attr[attribute].numpy() >= threshold

    return ready


def _accepts(fn, name: str) -> bool:
    try:
        ps = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return name in ps or any(p.kind == p.VAR_KEYWORD for p in ps.values())


# ---- population control ------------------------------------------------------------------------
# A parent rule is registered under kind "parent" as a factory(**options) -> rule; the rule is
# rule(world, living, slots, rng) -> parents: one living agent (slot id) for each free slot to refill.
def _scores(world, score) -> np.ndarray:
    if callable(score):
        return np.asarray(score(world), float)
    a = world.attr[score] if score in world.attr else getattr(world, score)
    return np.asarray(a.numpy(), float)


def deliberation(scores: np.ndarray, calls, call_cost: float = 0.0) -> np.ndarray:
    """Scores minus a deliberation cost: call_cost per model call (`calls`: per agent; None or cost 0: unchanged)."""
    s = np.asarray(scores, float)
    if calls is None or not call_cost:
        return s
    return s - float(call_cost) * np.asarray(calls, float)


def best_of(draw: np.ndarray, scores: np.ndarray, calls=None, lexicographic: float | None = None) -> np.ndarray:
    """The winner of each row of drawn candidates (indices into scores): the highest score (ties: the first drawn);
    with `lexicographic` (a relative tolerance) and `calls`, among the candidates within that share of the best
    score, the one with the fewest model calls (ties: the higher score, then the first drawn)."""
    s = scores[draw]
    if lexicographic is None or calls is None:
        return draw[np.arange(len(draw)), s.argmax(1)]
    c = np.asarray(calls, float)[draw]
    top = s.max(1, keepdims=True)
    near = s >= top - float(lexicographic) * np.abs(top)
    out = np.empty(len(draw), dtype=draw.dtype)
    for i in range(len(draw)):
        cand = np.flatnonzero(near[i])
        j = cand[np.lexsort((np.arange(len(cand)), -s[i, cand], c[i, cand]))[0]]
        out[i] = draw[i, j]
    return out


def _calls_of(world, calls):
    if calls is None:
        return None
    return _scores(world, calls)


@registry.register("parent", "uniform")
def uniform_parent():
    """Each refill's parent: a living agent drawn uniformly (with replacement)."""
    def rule(world, living, slots, rng):
        return living[rng.integers(0, len(living), len(slots))]
    return rule


@registry.register("parent", "fitness")
def fitness_parent(score, calls=None, call_cost: float = 0.0):
    """Each refill's parent drawn with probability proportional to its score (negative scores count as 0; all 0:
    uniform). `score`: an attribute name or fn(world) -> (N,) array. calls / call_cost: each agent's model calls (as
    score) and a deliberation cost per call subtracted from its score."""
    def rule(world, living, slots, rng):
        s = np.maximum(deliberation(_scores(world, score), _calls_of(world, calls), call_cost)[living], 0.0)
        p = s / s.sum() if s.sum() > 0 else None
        return living[rng.choice(len(living), len(slots), p=p)]
    return rule


@registry.register("parent", "tournament")
def tournament_parent(score, k: int = 3, calls=None, call_cost: float = 0.0, lexicographic: float | None = None):
    """Each refill's parent: the best of k living agents drawn uniformly (with replacement; ties: the first drawn).
    `score`: an attribute name or fn(world) -> (N,) array. calls: each agent's model calls (as score); call_cost: a
    deliberation cost per call subtracted from the score; lexicographic: among the drawn agents within this share of
    the best score, the one with the fewest calls wins (`best_of`)."""
    assert k >= 1, "tournament size k must be at least 1"

    def rule(world, living, slots, rng):
        pick = rng.integers(0, len(living), (len(slots), k))
        c = _calls_of(world, calls)
        if c is None and lexicographic is None and not call_cost:
            s = _scores(world, score)[living][pick]
            return living[pick[np.arange(len(slots)), s.argmax(1)]]
        s = deliberation(_scores(world, score), c, call_cost)[living]
        return living[best_of(pick, s, None if c is None else c[living], lexicographic)]
    return rule


@registry.register("parent", "local")
def local_parent(radius: float = 3.0):
    """Each refill's parent: a living agent drawn uniformly among those within `radius` of the free slot's last
    position (where its agent died), else the living agent nearest to it. The child appears beside that parent."""
    def rule(world, living, slots, rng):
        pos = world.pos.numpy()[:, :2]
        q, p = pos[slots], pos[living]
        out = np.empty(len(slots), np.int64)
        step = max(1, 4_000_000 // max(len(living), 1))
        for i in range(0, len(slots), step):
            d2 = ((q[i:i + step, None, :] - p[None, :, :]) ** 2).sum(-1)
            for j, row in enumerate(d2):
                near = np.flatnonzero(row <= radius * radius)
                out[i + j] = living[near[rng.integers(len(near))]] if len(near) else living[row.argmin()]
        return out
    return rule


POPULATION_MODES = ("fixed", "floor", "cap", "logistic")


@dataclass
class PopulationPolicy:
    """How many agents a Lifecycle keeps alive (see the module docstring): mode fixed, floor, cap or logistic."""

    mode: str
    size: int | None = None  # fixed: the target (default the number alive at the start); floor: the minimum;
    # cap: the maximum; logistic: the capacity K
    growth: float = 0.05  # logistic: growth rate r [1/s]
    # refill parents: a parent rule name (kind "parent"), {"type": name, **options}, or rule(world, living, slots, rng)
    parent: str | dict | Callable = "uniform"

    def __post_init__(self):
        if self.mode not in POPULATION_MODES:
            raise ValueError(f"population mode {self.mode!r}: expected one of {', '.join(POPULATION_MODES)}")
        if self.size is None and self.mode != "fixed":
            raise ValueError(f"population mode {self.mode!r} needs a size")
        if self.size is not None and self.size < 0:
            raise ValueError("population size must be at least 0")
        if self.mode == "logistic" and not self.growth > 0:
            raise ValueError("population growth must be positive")

    def parent_rule(self) -> Callable:
        p = self.parent
        if callable(p):
            return p
        if isinstance(p, str):
            return registry.get("parent", p)()
        opts = dict(p)
        return registry.get("parent", opts.pop("type"))(**opts)

    @classmethod
    def of(cls, v) -> "PopulationPolicy | None":
        """None, a PopulationPolicy, a mode name or a mapping of its fields."""
        if v is None or isinstance(v, cls):
            return v
        return cls(v) if isinstance(v, str) else cls(**v)


@dataclass
class Lifecycle:
    world: object
    genome: Genome | dict  # one Genome, or {skill name: Genome} for a population running several skills
    skill: Skill = Skill.FORAGE  # the offspring's skill (unless offspring_skill says otherwise)
    reproduce_at: float = 4.0  # energy needed to have an offspring (the default rule)
    birth_radius: float = 0.6  # offspring appear this far from the parent
    rate_hz: float = 2.0  # how often births are processed (simulated time)
    # (parent params, parent energy, rng) -> (child params, child energy, parent energy); it may also take the keywords
    # parents (slots), skills (the children's skill ids) and world
    reproduce: Callable | None = None
    log_path: str | None = None  # births as JSON lines
    seed: int = 0
    # called after each round of births with (children, parents) slot arrays, e.g. to pass on other heritable
    # properties such as a skill library (murmind.skilllearn.SkillLibraries.attach)
    on_birth: list = field(default_factory=list)
    # reproduction rule: world -> (N,) bool, the agents that may reproduce (only living ones do); None: energy >= reproduce_at
    ready: Callable | None = None
    # None: `skill`; "inherit": the parent's current skill; or fn(world, parents, rng) -> skill (name or id) per child
    offspring_skill: str | Callable | None = None
    # None: births as the rule allows; or a PopulationPolicy (or its mode name, or a mapping of its fields): fixed,
    # floor, cap, logistic
    population: PopulationPolicy | str | dict | None = None
    births: int = field(init=False, default=0)  # every birth, refills included
    deaths_seen: int = field(init=False, default=0)
    refills: int = field(init=False, default=0)

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)
        genomes = self.genome if isinstance(self.genome, dict) else {self.skill: self.genome}
        self._genomes = {skillkit.get(k).runs.id: g for k, g in genomes.items()}
        for sid, g in self._genomes.items():
            spec = skillkit.get(sid)
            if len(g) > len(spec.params):
                raise skillkit.SkillError(f"a genome of {len(g)} traits for skill '{spec.name}', which has {len(spec.params)} "
                                          "parameters")
        assert self.offspring_skill in (None, "inherit") or callable(self.offspring_skill), \
            "offspring_skill must be None, 'inherit' or a function"
        if self.reproduce is not None:  # the user's: the keywords it takes
            self._kw = [k for k in ("parents", "skills", "world", "refill") if _accepts(self.reproduce, k)]
        elif isinstance(self.genome, dict) or self.offspring_skill is not None:
            self.reproduce, self._kw = self._reproduce, ["parents", "skills"]
        else:
            self.reproduce, self._kw = default_reproduce(self.genome), []
        self.world.add_attribute("generation", **GENERATION)
        self.every = max(1, round(self.world.cfg.physics_hz / self.rate_hz))
        self._log = open(self.log_path, "w") if self.log_path else None
        self._was_alive = self.world.alive.numpy().astype(bool)
        self.population = PopulationPolicy.of(self.population)
        if self.population is not None:
            p = self.population
            self.target = int(self._was_alive.sum()) if p.size is None else int(p.size)
            self._parent = p.parent_rule()
            self._carry = 0.0  # logistic: growth not yet realized
        self.world.attach(self)

    def on_tick(self, world) -> None:
        if world.tick % self.every == 0 and world.tick > 0:
            self.step()

    def _ready(self, w, energy) -> np.ndarray:
        if self.ready is None:
            return energy >= self.reproduce_at
        return np.asarray(self.ready(w), bool)

    def _child_skills(self, w, parents: np.ndarray) -> np.ndarray | None:
        """Skill ids of the children, or None when every child runs `skill`."""
        if self.offspring_skill is None:
            return None
        if self.offspring_skill == "inherit":
            return w.skill.numpy()[parents]
        out = self.offspring_skill(w, parents, self.rng)
        out = [out] * len(parents) if isinstance(out, (str, int, Skill)) else out
        return np.array([skillkit.get(s).runs.id for s in out], np.int32)

    def _reproduce(self, parent_params, parent_energy, rng, parents=None, skills=None):
        """Default with several genomes or a chosen offspring skill: a child of the parent's skill mutates the parent's traits by that skill's
        genome; a child of another skill starts from that skill's default parameters."""
        w = self.world
        own = w.skill.numpy()[parents]
        kids = np.full(len(parents), skillkit.get(self.skill).runs.id) if skills is None else skills
        child = parent_params.copy()
        for sid in np.unique(kids):
            same = (kids == sid) & (own == sid)
            g = self._genomes.get(int(sid))
            if same.any() and g is not None:
                child[same] = g.mutate(parent_params[same], rng)
            other = (kids == sid) & (own != sid)
            if other.any():
                row = np.zeros(child.shape[1], np.float32)
                d = skillkit.get(int(sid)).row()
                row[: len(d)] = d
                child[other] = row
        e = parent_energy / 2
        return child, e, e

    def step(self) -> None:
        w = self.world
        alive = w.alive.numpy().astype(bool)
        self.deaths_seen += int((self._was_alive & ~alive).sum())
        has_energy = "energy" in w.attr
        energy = w.energy.numpy() if has_energy else np.zeros(w.n, np.float32)
        free = np.nonzero(~alive)[0]
        parents = np.nonzero(alive & self._ready(w, energy))[0]
        refill = None
        if self.population is not None:
            parents, refill = self._policy(w, alive, free, parents)
        elif len(free) and len(parents):
            parents = self.rng.permutation(parents)[: len(free)]  # more parents than room: a random subset
        if len(free) and len(parents):
            slots = free[: len(parents)]
            params = w.params.numpy().reshape(w.n, -1)
            kids = self._child_skills(w, parents)
            extra = {"parents": parents, "skills": kids, "world": w, "refill": refill}
            kw = {k: extra[k] for k in self._kw}
            child_p, child_e, parent_e = self.reproduce(params[parents], energy[parents], self.rng, **kw)
            a = self.rng.uniform(0, 2 * np.pi, len(parents))
            pos = w.pos.numpy()[parents, :2] + self.birth_radius * np.c_[np.cos(a), np.sin(a)]
            h = w.cfg.half_size - 0.3
            pos = np.clip(pos, -h, h)
            if has_energy:
                e = w.energy.numpy()
                e[parents] = parent_e
                w.energy.assign(e)
            gen = self.generation[parents] + 1
            w.spawn(slots, pos, self.skill if kids is None else kids, child_p,
                    energy=child_e if has_energy else None, generation=gen)
            self.births += len(slots)
            if self._log:
                for j, (c, p_, g) in enumerate(zip(slots, parents, gen)):
                    row = {"t": round(w.time, 2), "child": int(c), "parent": int(p_), "gen": int(g)}
                    if refill is not None and refill[j]:
                        row["refill"] = True
                    self._log.write(json.dumps(row) + "\n")
            alive[slots] = True
            mask = np.zeros(len(slots), bool) if refill is None else refill
            for fn in self.on_birth:
                if _accepts(fn, "refill"):
                    fn(slots, parents, refill=mask)
                else:
                    fn(slots, parents)
        self._was_alive = alive

    def _policy(self, w, alive, free, ready) -> tuple[np.ndarray, np.ndarray]:
        """Parents of this round under the population policy: earned births first (a random subset of the ready
        agents when the policy or the free slots allow fewer), then refill parents; and the refill mask."""
        p, n, room = self.population, int(alive.sum()), len(free)
        size = self.target
        goal = None  # number alive after the round that refills aim for
        if p.mode == "fixed":
            limit, goal = size - n, size
        elif p.mode == "floor":
            limit, goal = room, size
        elif p.mode == "cap":
            limit = size - n
        else:  # logistic
            limit = size - n
            dt = self.every / w.cfg.physics_hz
            self._carry += max(p.growth * n * (1.0 - n / size) * dt, 0.0) if size > 0 else 0.0
            m = int(self._carry)
            self._carry -= m
            goal = min(size, n + m)
        earn = max(0, min(len(ready), limit, room))
        parents = self.rng.permutation(ready)[:earn] if earn else ready[:0]
        k = 0 if goal is None or n == 0 else max(0, min(goal - n - earn, room - earn))
        if k:
            living = np.nonzero(alive)[0]
            extra = np.asarray(self._parent(w, living, free[earn:earn + k], self.rng), np.int64)
            assert extra.shape == (k,), f"a parent rule returned {extra.shape} parents for {k} slots"
            parents = np.concatenate([parents.astype(np.int64), extra])
            self.refills += k
        refill = np.zeros(len(parents), bool)
        refill[earn:] = True
        return parents, refill

    # ---- checkpoints (murmind.checkpoint) ----------------------------------------------------
    def state_dict(self) -> dict:
        d = {"rng": self.rng.bit_generator.state, "births": self.births, "deaths_seen": self.deaths_seen,
             "was_alive": self._was_alive}
        if self.population is not None:
            d["population"] = {"target": self.target, "refills": self.refills, "carry": self._carry}
        return d

    def load_state_dict(self, d: dict) -> None:
        self.rng.bit_generator.state = d["rng"]
        self.births, self.deaths_seen = int(d["births"]), int(d["deaths_seen"])
        self._was_alive = np.asarray(d["was_alive"], bool)
        if self.population is not None and "population" in d:
            p = d["population"]
            self.target, self.refills, self._carry = int(p["target"]), int(p["refills"]), float(p["carry"])

    def reseed(self, seed: int) -> None:
        self.rng = np.random.default_rng([self.seed, seed])

    @property
    def generation(self) -> np.ndarray:
        """Number of ancestors of each agent slot (a copy of the world's "generation" attribute)."""
        return self.world.attr["generation"].numpy()

    def flush(self) -> None:
        """Write the births logged so far to `log_path` (they are buffered)."""
        if self._log:
            self._log.flush()

    def stats(self) -> dict:
        """Population and the traits of the living: mean and standard deviation of each. With one genome per skill
        the traits are keyed "<skill>.<trait>", over the living agents that run that skill."""
        w = self.world
        alive = w.alive.numpy().astype(bool)
        out = {"alive": int(alive.sum()), "births": self.births, "deaths": self.deaths_seen}
        if self.population is not None:
            out["refills"] = self.refills
        if not alive.any():
            return out
        x = w.params.numpy().reshape(w.n, -1)
        if isinstance(self.genome, dict):
            sk = w.skill.numpy()
            for sid, g in self._genomes.items():
                m = alive & (sk == sid)
                out[f"{skillkit.name_of(sid)}.alive"] = int(m.sum())
                if m.any():
                    self._trait_stats(out, g, x[m, : len(g)], f"{skillkit.name_of(sid)}.")
        else:
            self._trait_stats(out, self.genome, x[alive, : len(self.genome.names)], "")
        g = self.generation[alive]
        out["generation_mean"] = float(g.mean())
        out["generation_max"] = int(g.max())
        if "energy" in w.attr:
            out["energy_mean"] = float(w.energy.numpy()[alive].mean())
        return out

    @staticmethod
    def _trait_stats(out: dict, genome: Genome, x: np.ndarray, prefix: str) -> None:
        for k, name in enumerate(genome.names):
            if genome.sigma[k] > 0:
                out[prefix + name] = float(x[:, k].mean())
                out[prefix + name + "_sd"] = float(x[:, k].std())

    def close(self) -> None:
        if self._log:
            self._log.close()
            self._log = None
        self.world.detach(self)
