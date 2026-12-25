"""Skill libraries that evolve in one continuing world: local reproduction, overlapping generations.

The same model-controlled foragers as skill_evolution.py (foragers.py: every robot is controlled by a
foundation model and carries its own skill library), in one world that never resets:

    food       seeds lie in dense piles (Hecker and Moses' clustered distribution); a seed taken
               home grows back at a random spot of its own pile, so every pile keeps its size
               (--regrow: each pile regrows at a fixed rate up to its first size)
    death      every robot lives --lifespan simulated seconds (the first robots: a random part of it)
    birth      a robot with --credit own deliveries not yet spent may have one offspring in a free
               slot beside it (murmind.evolution.Lifecycle with the reproduction rule `ready`); the
               offspring spends the credit. More parents than free slots: a random subset of them.
               With --population the Lifecycle's population policy bounds the population
               (fixed, floor:N, cap:N, logistic:K[:r]); free slots it refills get a parent by
               --parent (uniform, fitness, tournament[:k], local[:radius], scored by own
               deliveries) and cost nobody credit. --replace: fixed, no earned births, refill
               parents by own deliveries in the last --replace-window seconds
    heredity   the offspring inherits its parent's library and the parent's recent evidence, and the
               operators vary the copy (SkillLibraries.attach): Forget, Summarize, Chain

Selection is local and continuous: a robot reproduces from its own deliveries only, generations
overlap, and nothing compares robots. Every --window simulated seconds each robot's own decisions and
outcomes join its lineage's evidence and one line goes to generations.jsonl. With --control the
libraries are never varied (Forget only): the same world, the same rules, base skills only.
With --frozen no operator runs at all, and --library gives every robot the same fixed library.
--controller primitive runs the short motion primitives of primitives.py, one skill per answer;
with --social the robots also see the robots within --neighbor-range meters and get the primitives
toward_carrier, follow and spread.

    python examples/skill_evolution/continuous.py --n 60 --seeds 400 --half-size 15 --clusters 4 \
        --lifespan 120 --hours 0.1 --device cpu --out runs/cont_mock
    python examples/skill_evolution/continuous.py --urls $(cat urls.txt) --model Qwen/Qwen3-8B --out runs/evo
    python examples/skill_evolution/continuous.py --urls $(cat urls.txt) --model Qwen/Qwen3-8B --control --out runs/ctl

Outputs in --out: generations.jsonl (one line per window: deliveries, population, births, deaths,
lineage generations, decisions, library frequencies, skills that spread, appeared or died out, the
speed numbers of murmind.speed under "speed", wall_t0 / wall_t1, t0 / t and the joins of the window; with
--loop-ends, --p-handle or --handle-ratio also loop_ends: loop ends by cause and handlers added and kept),
skills.jsonl (the skill tree), births.jsonl (child, parent, time, generation), deliveries.jsonl (time,
robot, seeds), run.json, summary.json, decisions_w<k>.jsonl.gz every --keep-logs windows,
checkpoint.mckpt every --checkpoint-every wall seconds (--resume continues from it) and with
--record-at a replay.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import foragers  # noqa: E402  (registers the controller "evolving")
import primitives  # noqa: E402  (registers the controller "primitive")

from murmind.bench.foraging import Foraging, build_scene  # noqa: E402
from murmind.evolution import Genome, Lifecycle, PopulationPolicy  # noqa: E402
from murmind.inference import FunctionBackend, RemoteGateway, latency_model  # noqa: E402
from murmind.records import DecisionLog  # noqa: E402
from murmind.skilllearn import (Chain, Forget, LeastRecentlyUsed, Periodic, SkillLibraries, SkillTransfer,  # noqa: E402
                                Summarize)
from murmind.skilllearn.edits import Edit  # noqa: E402
from murmind.skilllearn.handlers import Handle, LoopEnds, take_ends  # noqa: E402
from murmind.skilllearn.value import SkillValue, ValueAtLeast  # noqa: E402
from murmind.skilllearn.libraries import _depth  # noqa: E402


class Gateway(RemoteGateway):
    """RemoteGateway that also counts its failed requests by reason (records only)."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.reasons: Counter = Counter()

    def _post(self, s, r):
        try:
            return super()._post(s, r)
        except Exception as e:
            msg = f"{type(e).__name__}: {e}"[:120]
            with self.lock:
                self.reasons[msg] += 1
            raise


class Demography:
    """Ages, deaths, credit from own deliveries and the regrowing piles (host side, checkpointed as `extra`)."""

    def __init__(self, scene, ctrl, a, pile_xy: np.ndarray, sizes: list[int], seed: int):
        self.s, self.ctrl, self.a = scene, ctrl, a
        w = scene.world
        n = w.n
        self.rng = np.random.default_rng(seed * 7919 + 5)
        owner = np.repeat(np.arange(len(sizes)), sizes)
        self.centers = np.array([pile_xy[owner == j].mean(0) for j in range(len(sizes))])
        self.sigma = np.array([0.3 * np.sqrt(k / np.pi) / 2.0 for k in sizes])
        self.pile = {int(o): int(j) for o, j in zip(scene.seed_ids, owner)}  # object -> its pile
        self.cap = np.array(sizes, int)  # a pile regrows up to its first size
        self.acc = np.zeros(len(sizes))  # regrowth owed to each pile [seeds]
        self.t_last = 0.0
        self.regrown = 0
        self.val = [dict() for _ in range(n)]  # lineage value per skill: [calls, calls followed by an own delivery in 60 s]
        self.dtimes: dict = {}  # robot -> its delivery times (this life)
        self.pending: list = []  # decisions waiting 60 s for their outcome
        self.trade: list = []  # per window: the score-versus-calls numbers (summary.json "tradeoff")
        self.replaced = 0
        self.value_forgotten = 0
        self.new_births: list = []  # (slot, time) since the last window (--value shared: the outcome signal's births)
        self.new_deliveries: list = []  # (robot, time) since the last window (--value shared: the outcome signal's events)
        self.deliveries_log = None  # an open file: one line per robot delivery (t, agent, n)
        self.idle_sum = 0.0  # robot-samples standing still after a skill ended (waiting for the model), this window
        self.alive_sum = 0.0
        self.credit = np.zeros(n)
        self.last = np.zeros(n)
        self.born = np.zeros(n)
        self.death = self.rng.uniform(*a.first_life, n) * a.lifespan  # the first robots: staggered
        self.seen = 0  # deliveries in the regions log handled
        self.births = self.deaths = self.refills = 0
        self.died = np.zeros(n)
        self.window = 0
        self.t_window = 0.0
        self.delivered_window = 0
        self.stats_before = {"decisions": 0, "invalid": 0, "wakes": 0, "births": 0, "deaths": 0, "http": 0}
        self.prev_call: dict = {}  # robot -> [time, skill, born] of its last decision that called a skill
        self.spans: dict = {}  # skill -> [calls with a known span, simulated seconds to the next decision]
        self.loops_before = {"loops": 0, "loop_cycles": 0}
        self.loop_calls = 0  # decisions whose first skill runs a loop (all windows)
        self.call_rows = 0  # decisions that called a skill (all windows)
        from murmind import skillkit
        self.idle_ids = [int(skillkit.get(k).runs.id) for k in ("halt", "release", "stop")] if a.controller == "primitive" else []

    # checkpoint
    KEYS = ("val", "dtimes", "pending", "replaced", "value_forgotten", "credit", "last", "born", "death", "died", "refills", "seen", "births", "deaths", "window", "t_window", "delivered_window",
            "stats_before", "pile", "acc", "t_last", "regrown", "idle_sum", "alive_sum", "prev_call", "spans",
            "loops_before", "loop_calls", "call_rows")

    def state_dict(self) -> dict:
        d = {k: getattr(self, k) for k in self.KEYS + (("new_births", "new_deliveries") if self.a.value == "shared" else ())}
        d["pile"] = {str(k): v for k, v in self.pile.items()}
        d["dtimes"] = {str(k): v for k, v in self.dtimes.items()}
        d["rng"] = self.rng.bit_generator.state
        d["ctrl"] = {"site": {str(k): list(v) for k, v in self.ctrl.memory["site"].items()}, "saw": self.ctrl.saw,
                     "held_before": self.ctrl.held_before}
        if hasattr(self.ctrl.cog, "extra_state"):
            d["cog_extra"] = self.ctrl.cog.extra_state()
        return d

    def load_state_dict(self, d: dict) -> None:
        for k in self.KEYS + ("new_births", "new_deliveries"):
            if k in d:  # a checkpoint of an earlier version lacks the newer keys
                setattr(self, k, d[k])
        self.pile = {int(k): int(v) for k, v in d["pile"].items()}
        self.dtimes = {int(k): v for k, v in self.dtimes.items()}
        self.prev_call = {int(k): v for k, v in self.prev_call.items()}
        for k in ("credit", "last", "born", "death", "died", "acc"):
            setattr(self, k, np.asarray(getattr(self, k), float))
        self.rng.bit_generator.state = d["rng"]
        c = d["ctrl"]
        self.ctrl.memory["site"].clear()
        self.ctrl.memory["site"].update({int(k): tuple(v) for k, v in c["site"].items()})
        self.ctrl.saw = np.asarray(c["saw"], bool)
        self.ctrl.held_before = np.asarray(c["held_before"], bool)
        if "cog_extra" in d:
            self.ctrl.cog.load_extra_state(d["cog_extra"])

    # the reproduction rule (Lifecycle.ready): the robot's own unspent credit; a slot free for longer than --refill
    # seconds lets every living robot reproduce (a birth without credit), so the population cannot die out
    def ready(self, world) -> np.ndarray:
        if self.a.replace:  # no earned births: the population policy refills every free slot (population())
            return np.zeros(world.n, bool)
        ok = self.credit >= self.a.credit
        if self.a.refill > 0:
            dead = world.alive.numpy() == 0
            if (dead & (world.time - self.died >= self.a.refill)).any():
                self.refills += 1
                return np.ones_like(ok)
        return ok

    def recent(self, world) -> np.ndarray:
        """--replace: each robot's own deliveries in the last --replace-window seconds plus --replace-eps."""
        t0 = world.time - self.a.replace_window
        return np.array([sum(1 for x in self.dtimes.get(k, ()) if x >= t0) for k in range(world.n)], float) + self.a.replace_eps

    def on_birth(self, children, parents, refill=None) -> None:
        w = self.s.world
        for c, q in zip(np.asarray(children).tolist(), np.asarray(parents).tolist()):
            self.val[c] = {k: list(v) for k, v in self.val[q].items()}
            self.dtimes.pop(c, None)
            if self.a.value == "shared":
                self.new_births.append((int(c), float(w.time)))
        paid = parents if refill is None or not refill.any() else parents[~refill]  # refills cost no credit
        self.credit[paid] = np.maximum(self.credit[paid] - self.a.credit, 0.0)
        self.credit[children] = 0.0
        self.last[children] = self.s.regions.deliveries()[children]
        self.born[children] = w.time
        self.death[children] = w.time + self.a.lifespan
        for c in np.asarray(children).tolist():
            self.ctrl.memory["site"].pop(c, None)
        self.births += len(children)

    def step(self) -> None:
        """Every decision tick: credit new deliveries, regrow delivered seeds in their piles, retire the old."""
        s, w = self.s, self.s.world
        d = s.regions.deliveries().astype(float)
        got = np.flatnonzero(d > self.last)
        for k in got.tolist():
            self.dtimes.setdefault(k, []).append(w.time)
            if self.a.value == "shared":
                self.new_deliveries.append((k, w.time))
        if len(got) and self.deliveries_log is not None:  # who delivered, when (records only)
            for k in got.tolist():
                self.deliveries_log.write(json.dumps({"t": round(w.time, 2), "agent": k, "n": int(d[k] - self.last[k])}) + "\n")
        self.credit += d - self.last
        self.last = d
        log = s.regions.log()
        new = log[self.seen:]
        self.seen = len(log)
        piles = []
        if new:
            self.delivered_window += len(new)
            gone = [self.pile.pop(int(e["object"]), None) for e in new]
            if self.a.regrow <= 0:  # each delivered seed grows back at once in its own pile
                draw = [int(self.rng.integers(len(self.centers))) for _ in gone]  # one draw per seed, as before --regrow
                piles = [r if j is None else j for j, r in zip(gone, draw)]
        if self.a.regrow > 0:  # every pile regrows at a fixed rate, up to its first size
            self.acc += self.a.regrow * max(w.time - self.t_last, 0.0)
            have = np.bincount(np.fromiter(self.pile.values(), int, len(self.pile)), minlength=len(self.cap))
            for j in range(len(self.cap)):
                k = int(self.acc[j])
                self.acc[j] -= k
                piles += [j] * max(min(k, self.cap[j] - have[j]), 0)
            self.regrown += len(piles)
        self.t_last = w.time
        if piles:
            half, keep = w.cfg.half_size - 0.6, s.nest_radius + 1.0
            pos = []
            for j in piles:
                while True:
                    q = self.centers[j] + self.sigma[j] * self.rng.standard_normal(2)
                    if np.all(np.abs(q) < half) and np.hypot(*q) > keep:
                        break
                pos.append(q)
            p = s.params
            ids = w.objects.add(np.array(pos, np.float32), radius=p["seed_radius"], mass=p["seed_mass"],
                                friction=p["seed_friction"], damping=1.0, type_id=0)
            self.pile.update({int(o): j for o, j in zip(ids, piles)})
        alive = w.alive.numpy().astype(bool)
        if self.idle_ids:  # standing still after a skill ended, not yet given a new one
            sk = w.skill.numpy()
            self.idle_sum += float((alive & np.isin(sk, self.idle_ids)).sum())
            self.alive_sum += float(alive.sum())
        old = np.flatnonzero(alive & (self.death <= w.time))
        if len(old):
            w.objects.release(old)
            w.kill(old)
            self.credit[old] = 0.0
            self.died[old] = w.time
            self.deaths += len(old)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000, help="robot slots (the population is at most this)")
    ap.add_argument("--seeds", type=int, default=4000)
    ap.add_argument("--clusters", type=int, default=40, help="piles of the clustered distribution")
    ap.add_argument("--half-size", type=float, default=45.0)
    ap.add_argument("--lifespan", type=float, default=300.0, help="simulated seconds a robot lives")
    ap.add_argument("--first-life", type=float, nargs=2, default=(0.25, 1.25),
                    help="the first robots live a uniform random share of --lifespan in this range")
    ap.add_argument("--credit", type=float, default=1.0, help="own deliveries one offspring costs")
    ap.add_argument("--refill", type=float, default=0.0,
                    help="seconds a slot may stay free before any living robot may fill it (0: never)")
    ap.add_argument("--population", default=None,
                    help="population policy: fixed[:N] | floor:N | cap:N | logistic:K[:r] (default none)")
    ap.add_argument("--parent", default="uniform",
                    help="parent of a refill: uniform | fitness | tournament[:k] | local[:radius] (scores: own deliveries)")
    ap.add_argument("--window", type=float, default=60.0, help="simulated seconds between evidence updates and records")
    ap.add_argument("--hours", type=float, default=10.0, help="simulated hours to run")
    ap.add_argument("--target-call-interval", type=float, default=None,
                    help="skill-length gate: end the run after the first window whose call_interval_s (simulated seconds "
                         "per model call) reaches this; summary.json gate says whether it did")
    ap.add_argument("--wall-limit", type=float, default=0.0, help="stop after this many wall seconds (0: no limit)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--urls", nargs="*", default=[])
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--latency", default="fixed:2")
    ap.add_argument("--max-concurrency", type=int, default=128, help="requests in flight per server")
    ap.add_argument("--routing", choices=["least_busy", "sticky"], default="least_busy",
                    help="sticky: each robot's requests go to the same server, which keeps its prompt prefix cached")
    ap.add_argument("--heartbeat", type=float, default=60.0)
    ap.add_argument("--max-tokens", type=int, default=None,
                    help="most output tokens per answer (default foragers.CONFIG's 160); fewer cut the wall latency")
    ap.add_argument("--thinking", action="store_true",
                    help="let the model think before it answers (Qwen3 chat template); off by default for short answers")
    ap.add_argument("--server-rps", type=float, default=None,
                    help="measured requests per second one server answers (murmind loadtest), for the speed numbers' "
                         "robots_per_server_realtime (default: the observed rate, a lower bound)")
    ap.add_argument("--max-skills", type=int, default=8)
    ap.add_argument("--p-summarize", type=float, default=0.5)
    ap.add_argument("--p-chain", type=float, default=0.5)
    ap.add_argument("--min-steps", type=int, default=2, help="Summarize: shortest call sequence it mines")
    ap.add_argument("--max-steps", type=int, default=3, help="Summarize: longest call sequence it mines")
    ap.add_argument("--chain-max-length", type=int, default=None, help="Chain: most the two chained skills add up to "
                    "(counted as --length)")
    ap.add_argument("--max-blocks", type=int, default=None, help="blocks of a new composite (raises the global 16 if above)")
    ap.add_argument("--max-repeat", type=int, default=None)
    ap.add_argument("--max-alts", type=int, default=None)
    ap.add_argument("--max-conds", type=int, default=None)
    ap.add_argument("--max-depth", type=int, default=None, help="levels of composites within composites")
    ap.add_argument("--max-loop-time", type=float, default=None,
                    help="simulated seconds a loop runs at most before it wakes the model: the cap of a loop without "
                         "max_time and the ceiling of every max_time (skillkit.set_limits; default 300)")
    ap.add_argument("--p-loop", type=float, default=0.0,
                    help="Summarize: probability that a call first makes a segment the robot ran at least twice back to "
                         "back into a looped skill (0: never)")
    ap.add_argument("--loop-until", nargs="*", default=[], metavar="COND",
                    help="--p-loop: conditions that end such a loop (e.g. seed_in_sight); without any, the time cap")
    ap.add_argument("--loop-time", type=float, default=None,
                    help="--p-loop and --edit-loops: the time cap of a new loop (default --max-loop-time)")
    ap.add_argument("--edit-loops", type=float, default=0.0,
                    help="Edit (--p-edit): weight of each loop edit (wrap_loop, unwrap_loop, set_max_time, loop until)")
    ap.add_argument("--min-length", type=int, default=None, help="length of a new composite (counted as --length)")
    ap.add_argument("--max-length", type=int, default=None)
    ap.add_argument("--length", choices=["blocks", "primitives"], default="blocks",
                    help="lengths counted as top-level blocks or as primitives (every level expanded, repeats included)")
    ap.add_argument("--call-cost", type=float, default=0.0,
                    help="deliberation cost per model call subtracted from a refill parent's score (fitness, tournament)")
    ap.add_argument("--lexicographic", type=float, default=None,
                    help="tournament parents: within this share of the best score, fewer model calls win")
    ap.add_argument("--forget-after", type=int, default=4, help="windows a learned skill may go uncalled")
    ap.add_argument("--memory", type=int, default=4, help="windows of a lineage's evidence the operators see")
    ap.add_argument("--control", action="store_true", help="no variation (Forget only): libraries stay empty")
    ap.add_argument("--replace", action="store_true",
                    help="constant population (--population fixed, no earned births): every free slot is refilled by the "
                         "offspring of a living robot drawn with probability proportional to its deliveries in the last "
                         "--replace-window s plus --replace-eps")
    ap.add_argument("--replace-window", type=float, default=300.0)
    ap.add_argument("--replace-eps", type=float, default=0.1)
    ap.add_argument("--value-forget", action="store_true",
                    help="a learned skill whose own-lineage rate of deliveries within 60 s of a call is below that of the "
                         "primitive it starts with leaves the library (needs --value-min calls of both)")
    ap.add_argument("--value-min", type=float, default=5.0)
    ap.add_argument("--value-decay", type=float, default=0.9, help="per window")
    ap.add_argument("--value", choices=["lineage", "shared"], default="lineage",
                    help="lineage: each robot's own lineage tally per skill (value_update); shared: the framework SkillValue, "
                         "one tally per origin pooled over every holder of its copies (murmind.skilllearn.value), outcome "
                         "an own delivery within --value-horizon s; --value-forget then forgets every window")
    ap.add_argument("--value-against", choices=["holders", "others", "all"], default="holders",
                    help="--value shared: whose calls of the first primitive set a skill's reference rate")
    ap.add_argument("--value-margin", type=float, default=0.0, help="--value shared: worse means below the reference by more")
    ap.add_argument("--value-horizon", type=float, default=60.0, help="--value shared: seconds after a call a delivery counts")
    ap.add_argument("--value-per", choices=["call", "time"], default="call",
                    help="--value shared: a skill's value is its hit rate per call (call), or its own deliveries per "
                         "simulated second from each call to the robot's next decision (time)")
    ap.add_argument("--frozen", action="store_true", help="no operators at all (not even Forget): libraries never change")
    ap.add_argument("--library", default="",
                    help="JSON file {skills: [{name, kind, description, definition}, ...] in dependency order, library: "
                         "[names]}: the skills are registered and every library starts as `library`")
    ap.add_argument("--controller", choices=["evolving", "primitive"], default="evolving",
                    help="evolving: the foraging skills (foragers.py); primitive: short motion primitives, one call per "
                         "answer (primitives.py)")
    ap.add_argument("--regrow", type=float, default=0.0,
                    help="seeds per second each pile regrows, up to its first size (0: a delivered seed grows back at once)")
    ap.add_argument("--message-cooldown", type=float, default=10.0,
                    help="primitive: seconds between two message wakes of a robot")
    ap.add_argument("--transfer", choices=["off", "periodic"], default="off",
                    help="periodic: every --transfer-every seconds each robot sends the learned skill it called most to "
                         "its neighbors (accepted, least recently used evicted)")
    ap.add_argument("--transfer-every", type=float, default=30.0)
    ap.add_argument("--transfer-pick", choices=["most_used", "newest", "random", "value"], default="most_used",
                    help="the skill a robot sends (value: best hit rate not judged worse, needs --value shared)")
    ap.add_argument("--transfer-accept", choices=["lru", "value"], default="lru",
                    help="lru: accept, the least recently used skill evicted; value: accept only skills whose carried hit "
                         "rate reaches their reference (ValueAtLeast, needs --value shared)")
    ap.add_argument("--sense-range", type=float, default=None, help="robots see free seeds within this many meters "
                                                                    "(default: murmind.bench.foraging's)")
    ap.add_argument("--social", action="store_true",
                    help="primitive: robots see the robots near them (position, heading, carrying a seed) and get the "
                         "primitives toward_carrier, follow and spread")
    ap.add_argument("--neighbor-range", type=float, default=3.0, help="--social: meters within which a robot sees others")
    ap.add_argument("--alone", action="store_true",
                    help="primitive: the prompt says nothing of other robots or messages, and no message is sent")
    ap.add_argument("--p-edit", type=float, default=0.0,
                    help="Edit operator (murmind.skilllearn.edits) after the others, with this probability (0: none); it "
                         "follows the phase of --stage")
    ap.add_argument("--p-handle", type=float, default=0.0,
                    help="Handle operator (murmind.skilllearn.handlers) after the others, with this probability (0: none): "
                         "the end of a loop the robot's lineage saw most often (a condition, or a failed block) becomes a "
                         "handler of that loop, running the skill the model chose most often right after such an end; the "
                         "loop goes on instead of waking the model. Follows the phase of --stage")
    ap.add_argument("--handle-ratio", type=float, default=0.0,
                    help="Edit (--p-edit): odds of a handler over an until condition. An edit that would add an until "
                         "condition to a looped skill adds a handler on it instead with probability r / (1 + r) (0: never)")
    ap.add_argument("--max-handlers", type=int, default=2, help="--p-handle and --handle-ratio: most handlers per loop")
    ap.add_argument("--handle-min-ends", type=int, default=2,
                    help="--p-handle: ends of one cause a lineage must have seen before it becomes a handler")
    ap.add_argument("--loop-ends", action="store_true",
                    help="record loop ends by cause in generations.jsonl (on with --p-handle or --handle-ratio)")
    ap.add_argument("--create-needs", nargs="*", default=None, metavar="CATEGORY",
                    help="Summarize and Chain: a new skill must use content of one of these categories (e.g. environment "
                         "social)")
    ap.add_argument("--stage", default="",
                    help="JSON file of one round of a stage (murmind stages with stage_round): {skills: [pool records in "
                         "dependency order], slots: [{library, alleles}] (robots there at the start), joins: [{t, library, "
                         "alleles}] (newcomers spawned one at a time), rules: {allowed, forbidden, keep}}; --n is slots plus "
                         "joins. Writes members.json (every slot's library, alleles and own deliveries) at the end")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="runs/skill_evolution_continuous")
    ap.add_argument("--keep-logs", type=int, default=0, help="write the decision log of every k-th window")
    ap.add_argument("--checkpoint-every", type=float, default=1800.0, help="wall seconds between checkpoints (0: none)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--record-at", type=float, default=0.0, help="simulated second to start a replay recording")
    ap.add_argument("--record-seconds", type=float, default=120.0)
    a = ap.parse_args(argv)
    if a.replace and a.population:
        ap.error("--replace is --population fixed with its own parent rule: give one of them")
    if a.social and a.controller != "primitive":
        ap.error("--social needs --controller primitive")
    if a.value != "shared" and (a.transfer_pick == "value" or a.transfer_accept == "value"):
        ap.error("--transfer-pick value and --transfer-accept value need --value shared")
    if a.value != "shared" and a.value_per != "call":
        ap.error("--value-per time needs --value shared")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lat = latency_model(a.latency, seed=a.seed)
    p = dict(Foraging.defaults)
    p.update(controller=a.controller, n=a.n, seeds=a.seeds, half_size=a.half_size, distribution="clustered",
             clusters=a.clusters, decide_every=0.25)
    if a.sense_range is not None:
        p["sense_range"] = a.sense_range
    if a.urls:
        backend = Gateway(a.urls, a.model, max_concurrency=a.max_concurrency, latency=lat, routing=a.routing,
                          extra_body={"chat_template_kwargs": {"enable_thinking": bool(a.thinking)}})
    else:
        from skill_evolution import nest_radius

        mock = primitives.mock_model(nest_radius(a.n), a.half_size, social=a.social) if a.controller == "primitive" \
            else foragers.mock_model(nest_radius(a.n), a.half_size)
        backend = FunctionBackend(mock, max_concurrency=8, model="mock", latency=lat)
    ops = [] if a.frozen else \
        [Forget(after=a.forget_after)] + ([] if a.control else [
            Summarize(p=a.p_summarize, min_steps=a.min_steps, max_steps=a.max_steps, needs=a.create_needs,
                      p_loop=a.p_loop, loop_until=a.loop_until, loop_time=a.loop_time),
            Chain(p=a.p_chain, max_length=a.chain_max_length, length=a.length, needs=a.create_needs)]
            + ([Edit(p=a.p_edit, compress_on_full=True, loops=a.edit_loops, loop_time=a.loop_time,
                     **({"prefer_handle": a.handle_ratio, "max_handlers": a.max_handlers} if a.handle_ratio > 0 else {}))]
               if a.p_edit > 0 else [])
            + ([Handle(p=a.p_handle, max_handlers=a.max_handlers, min_ends=a.handle_min_ends)] if a.p_handle > 0 else []))
    limits = {"max_blocks": a.max_blocks, "max_repeat": a.max_repeat, "max_alts": a.max_alts, "max_conds": a.max_conds,
              "max_depth": a.max_depth, "min_length": a.min_length, "max_length": a.max_length,
              "max_loop_time": a.max_loop_time}
    limits = {k: v for k, v in limits.items() if v is not None}
    if limits:
        limits["length"] = a.length
    base = primitives.base(a.social) if a.controller == "primitive" else foragers.BASE
    libs = SkillLibraries(a.n, base, max_skills=a.max_skills, memory=a.memory, seed=a.seed, operators=ops,
                          limits=limits or None)
    if a.library:
        from murmind import skillkit

        spec = json.loads(Path(a.library).read_text())
        for e in spec["skills"]:
            d = e["definition"]
            skillkit.from_dict({"kind": e["kind"], "name": e["name"], "description": e.get("description", ""), **d})
            libs._enter(e["name"], e["kind"], "fixed", -1, d, e.get("description", ""), True)
        for k in range(a.n):
            libs.libs[k] = list(spec["library"])
            libs.idle[k] = dict.fromkeys(spec["library"], 0)
    stage = load_stage(a, libs) if a.stage else None
    if a.loop_ends or a.p_handle > 0 or a.handle_ratio > 0:  # loop ends by cause, mined by Handle, in the records
        LoopEnds(libs)
    value = None  # --value shared: built once the world exists (its clock)
    transfer = None
    if a.transfer == "periodic":
        transfer = SkillTransfer(libs, triggers=[Periodic(every=a.transfer_every, pick=a.transfer_pick)],
                                 accept=ValueAtLeast() if a.transfer_accept == "value" else LeastRecentlyUsed(), seed=a.seed)
    log = DecisionLog(None, observations=False, meta={"scene": {"task": "foraging", "distribution": "clustered"}})
    foragers.CONFIG.update(backend=backend, libraries=libs, transfer=transfer, log=log, heartbeat=a.heartbeat, encounter=0,
                           pace=False, message_cooldown=a.message_cooldown, social=a.social, neighbor_range=a.neighbor_range)
    if a.alone:
        foragers.CONFIG["alone"] = True
    if a.max_tokens is not None:
        foragers.CONFIG["max_tokens"] = a.max_tokens
    scene = build_scene(p, a.seed, a.device)
    w = scene.world
    if stage is not None and stage["present"] < a.n:  # the newcomers' slots stay empty until they join
        w.kill(np.arange(stage["present"], a.n))
    if a.value == "shared":
        from murmind.dataset import Later

        value = SkillValue(libs, min_calls=a.value_min, decay=a.value_decay, margin=a.value_margin, shared=True,
                           clock=lambda: w.time, against=a.value_against,
                           measure="per_second" if a.value_per == "time" else "rate")
        value.later = Later(window=a.value_horizon)
        if stage is not None and stage.get("values"):  # a stage's value_carry: skill values of the rounds before
            value.seed(stage["values"])
    ctrl = (primitives.PrimitiveForagers if a.controller == "primitive" else foragers.EvolvingForagers)(scene, p, a.seed)
    sizes = [a.seeds // a.clusters + (1 if j < a.seeds % a.clusters else 0) for j in range(a.clusters)]
    xy = w.objects.pos.numpy()[scene.seed_ids, :2]
    demo = Demography(scene, ctrl, a, xy, sizes, a.seed)
    k = 0
    births_path = out / "births.jsonl"
    while a.resume and births_path.exists():
        k += 1
        births_path = out / f"births_{k}.jsonl"
    life = Lifecycle(w, Genome([], [], [], []), skill="stop", ready=demo.ready, birth_radius=0.6, rate_hz=2.0,
                     seed=a.seed, log_path=str(births_path), population=population(a, scene, demo))
    libs.attach(life, vary=True)
    life.on_birth.append(demo.on_birth)
    extra = {"demography": demo}
    ckpt = out / "checkpoint.mckpt"
    meta = {"design": "continuous", "control": a.control, "timing": backend.timing, "controller": a.controller,
            "base": base, "primitive_s": primitives.PRIMITIVE_S if a.controller == "primitive" else None,
            "transfer": transfer.describe() if transfer is not None else None, "frozen": a.frozen,
            **({"social": {"neighbor_range": a.neighbor_range, "k": primitives.NEIGHBOR_K}} if a.social else {}),
            "library": json.loads(Path(a.library).read_text())["library"] if a.library else None,
            "food": {"regrow_per_pile_s": a.regrow, "piles": a.clusters, "seeds": a.seeds},
            "selection": {"rule": "local reproduction", "ready": f"own unspent deliveries >= {a.credit}",
                          "lifespan_s": a.lifespan, "parents": "a random subset of the ready robots when slots are fewer"},
            "operators": [type(o).__name__ for o in ops], "p_summarize": 0.0 if a.control else a.p_summarize,
            **({"value": {"tally": "shared", "against": a.value_against, "min_calls": a.value_min, "decay": a.value_decay,
                          "margin": a.value_margin, "horizon_s": a.value_horizon, "forget": a.value_forget,
                          **({"per": "time"} if a.value_per == "time" else {})}}
               if a.value == "shared" else {}),
            "p_chain": 0.0 if a.control else a.p_chain}
    if a.resume and ckpt.exists():
        w.restore(str(ckpt), extra=extra)
        done = demo.window
        rows = [r for r in (json.loads(x) for x in open(out / "generations.jsonl")) if r["window"] < done]
        with open(out / "generations.jsonl", "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        dpath = out / "deliveries.jsonl"  # records past the checkpoint are written again
        if dpath.exists():
            keep = [x for x in open(dpath) if x.strip() and json.loads(x)["t"] <= w.time + 1e-6]
            dpath.write_text("".join(keep))
        for f in out.glob("decisions_w*.jsonl.gz"):
            if int(f.name[len("decisions_w"):].split(".")[0]) >= done:
                f.unlink()
        print(json.dumps({"resumed": str(ckpt), "window": done, "t": w.time}), flush=True)
    else:
        (out / "run.json").write_text(json.dumps({"args": vars(a), **meta}, indent=1))
    mode = "a" if a.resume else "w"
    demo.deliveries_log = open(out / "deliveries.jsonl", mode, buffering=1)
    libs._log = open(out / "generations.jsonl", mode)
    libs._tree = open(out / "skills.jsonl", mode)
    if stage is not None:
        for r in stage["skills"]:
            libs._tree.write(json.dumps(r, default=str) + "\n")
        libs._tree.flush()

    from murmind.speed import SpeedMeter

    demo.meter = SpeedMeter(backend, server_rps=a.server_rps)
    demo.label = stage["label"] if stage is not None else {}
    demo.robot_s = getattr(demo, "robot_s", 0.0)
    t_sim0 = w.time
    tps = w.ticks_per_skill
    every = max(1, int(round(p["decide_every"] * w.cfg.physics_hz / tps))) * tps
    end_t = a.hours * 3600.0
    t_wall0 = t_ckpt = time.perf_counter()
    t_win_wall = t_wall0
    rec = None
    while w.time < end_t - 1e-6:
        if w.tick % every == 0:
            while stage is not None and stage["joins"] and stage["joins"][0]["t"] <= w.time + 1e-9:
                join(stage["joins"].pop(0), w, scene, libs, life, demo, a)
            ctrl()
            demo.step()
        w.step(every - w.tick % every)
        if a.record_at and rec is None and w.time >= a.record_at and w.time < a.record_at + a.record_seconds:
            from murmind.recording import Recorder

            sizes_fn = lambda: np.array([len(x) for x in libs.libs], np.int32)  # noqa: E731
            rec = Recorder(w, out / f"replay_t{int(w.time)}.mrec", fps=10,
                           extra={"held": (lambda: w.objects.held.numpy().astype(np.int32), np.int32),
                                  "library": (sizes_fn, np.int32)},
                           info={"example": "skill_evolution/continuous", "control": a.control})
        if rec and w.time >= a.record_at + a.record_seconds:
            rec.close()
            rec = False
        if w.time - demo.t_window >= a.window - 1e-6:
            window_end(a, w, scene, ctrl, libs, life, log, demo, backend, out, time.perf_counter() - t_win_wall)
            t_win_wall = time.perf_counter()
            if a.checkpoint_every and time.perf_counter() - t_ckpt >= a.checkpoint_every and not rec:
                w.save(str(ckpt) + ".tmp", extra=extra)
                os.replace(str(ckpt) + ".tmp", ckpt)
                t_ckpt = time.perf_counter()
            if a.wall_limit and time.perf_counter() - t_wall0 > a.wall_limit:
                break
            ci = demo.trade[-1].get("call_interval_s") if demo.trade else None
            if a.target_call_interval is not None and ci is not None and ci >= a.target_call_interval:
                demo.gate_window = demo.window - 1
                break
    if rec:
        rec.close()
    life.close()
    libs.close()
    summary = {"windows": demo.window, "sim_s": w.time, "wall_s": round(time.perf_counter() - t_wall0, 1),
               "births": demo.births, "deaths": demo.deaths, "pool": len(libs.pool),
               "final_library": dict(libs.frequencies(w.alive.numpy().astype(bool)).most_common()),
               "gateway": backend.stats.summary(), "timing": backend.timing,
               "http_error_reasons": dict(getattr(backend, "reasons", {})),
               "tradeoff": _tradeoff(demo.trade), "skill_time": skill_time(demo),
               "loops": {"call_share": round(demo.loop_calls / demo.call_rows, 4) if demo.call_rows else 0.0,
                         **loop_cycles(ctrl.cog, None)}}
    if a.target_call_interval is not None:
        g = getattr(demo, "gate_window", None)
        summary["gate"] = {"target_call_interval_s": a.target_call_interval, "reached": g is not None, "window": g,
                           "status": "gate_reached" if g is not None else "gate_not_reached"}
    ran = w.time - t_sim0
    summary["speed"] = demo.meter.total(ran, demo.robot_s / ran if ran > 0 else 0.0, summary["wall_s"])
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    if stage is not None:
        write_members(out, w, scene, libs, values="values" in stage)
    backend.close()


# ---- one round of a stage of murmind stages (--stage) ------------------------------------------------------------
def load_stage(a, libs) -> dict:
    """--stage: register the carried skills (pool records, dependencies first), give the robots there at the start
    their libraries and alleles, set the phase. Returns {present, joins, skills}."""
    from murmind import skillkit
    from murmind.skilllearn.phases import PhaseRules, start_phase

    st = json.loads(Path(a.stage).read_text())
    recs = list(st.get("skills") or [])
    for r in recs:
        if r["name"] not in skillkit.REGISTRY:
            skillkit.from_dict({"kind": r["kind"], "name": r["name"], "description": r.get("description", ""),
                                **r["definition"]})
        libs._enter(r["name"], r["kind"], "carried", -1, r["definition"], r.get("description", ""), True)
    slots, joins = list(st.get("slots") or []), sorted(st.get("joins") or [], key=lambda j: float(j["t"]))
    if len(slots) + len(joins) != a.n:
        raise SystemExit(f"--stage: {len(slots)} slots and {len(joins)} joins, but --n {a.n}")
    for k, m in enumerate(slots):
        set_library(libs, k, m)
    rules = st.get("rules")
    if rules is not None:
        start_phase(libs, PhaseRules(allowed=rules.get("allowed"), forbidden=set(rules.get("forbidden") or []),
                                     keep=rules.get("keep", True), max_loop_time=rules.get("max_loop_time")))
    if st.get("loop_time_cap") is not None:  # a stage's loop_time_schedule: how long loops run in this round
        skillkit.set_limits(loop_time_cap=float(st["loop_time_cap"]))
    return {"present": len(slots), "joins": joins, "skills": recs, "label": st.get("label") or {},
            **({"values": st["values"]} if "values" in st else {})}


def set_library(libs, k: int, m: dict) -> None:
    from murmind import skillkit

    lib = [s for s in m.get("library") or [] if s in skillkit.REGISTRY]
    libs.libs[k] = lib
    libs.idle[k] = dict.fromkeys(lib, 0)
    libs.lineage[k] = []
    libs.alleles[k] = {g: dict(v) for g, v in (m.get("alleles") or {}).items() if g in lib}


def join(m: dict, w, scene, libs, life, demo, a) -> None:
    """A newcomer of --stage takes a free slot near the nest with its own library (no parent: generation 0)."""
    free = np.flatnonzero(w.alive.numpy() == 0)
    if not len(free):
        return
    k = int(free[0])
    ang, r = demo.rng.uniform(0.0, 2 * np.pi), scene.nest_radius * np.sqrt(demo.rng.uniform())
    params = w.params.numpy().reshape(w.n, -1)[[k]]
    w.spawn([k], np.array([[r * np.cos(ang), r * np.sin(ang)]]), "stop", params, generation=np.zeros(1, np.int32))
    set_library(libs, k, m)
    v = libs.value
    if v is not None:  # a newcomer's copy counts toward the tally of the skill's other copies, if any
        v.origin[k] = {}
        for s in libs.libs[k]:
            o = next((org[s] for j, org in enumerate(v.origin) if j != k and s in org), None)
            if o is None:
                v.entered(k, s)
            else:
                v.origin[k][s] = o
        v.born[k] = w.time
        demo.new_births.append((k, float(w.time)))
    if life.population is not None:
        life.target += 1
    demo.val[k] = {}
    demo.dtimes.pop(k, None)
    demo.credit[k] = 0.0
    demo.last[k] = scene.regions.deliveries()[k]
    demo.born[k] = w.time
    demo.death[k] = w.time + a.lifespan
    demo.ctrl.memory["site"].pop(k, None)
    demo.joined = getattr(demo, "joined", 0) + 1
    demo.joins_window = getattr(demo, "joins_window", []) + [{"t": round(float(w.time), 3), "robot": k,
                                                               "wall": round(time.time(), 3)}]
    if life._log:
        life._log.write(json.dumps({"t": round(w.time, 2), "child": k, "parent": -1, "gen": 0, "join": True}) + "\n")


def stage_measures(libs, alive) -> dict:
    """bad_share: living robots holding a skill the SkillValue judges worse than its reference (0 without one);
    kept_social: learned skills with social content held by the living robots."""
    from murmind.skilllearn.phases import skill_categories

    ids = np.flatnonzero(alive).tolist()
    v = libs.value
    bad = sum(1 for k in ids if v is not None and any(v.worse(k, s) for s in libs.libs[k]))
    held = {s for k in ids for s in libs.libs[k]}
    return {"bad_share": round(bad / len(ids), 4) if ids else 0.0,
            "kept_social": sum(1 for s in held if "social" in skill_categories(s))}


def write_members(out: Path, w, scene, libs, values: bool = False) -> None:
    """members.json: every slot's library, alleles and own deliveries in the run (slot k is member k of the stage),
    and the pool records of the skills they hold (dependencies first); values: also the skill values at the end
    (SkillValue.carried), for the next round of a stage with value_carry."""
    held = set()
    for lib in libs.libs:
        held |= set(lib)
    need, order = set(), []

    def visit(s):
        if s in need or s not in libs.pool:
            return
        need.add(s)
        for k in _from(libs.pool[s]):
            visit(k)
        order.append(s)

    for s in sorted(held):
        visit(s)
    d = scene.regions.deliveries()
    alive = w.alive.numpy() > 0
    members = [{"library": list(libs.libs[k]), "alleles": libs.alleles[k], "alive": bool(alive[k]),
                "delivered": int(d[k])} for k in range(w.n)]
    skills = [{k: libs.pool[s][k] for k in ("name", "kind", "description", "definition")} for s in order]
    got = {"members": members, "skills": skills}
    if values:
        got["values"] = libs.value.carried() if libs.value is not None else {}
    (out / "members.json").write_text(json.dumps(got, default=float))


def stage_round(stage: dict, round: int, members: list, present: int, joins: list, rules, seed: int, out, device: str,
                pool: dict, args: list | None = None, urls: list | None = None, python: str | None = None, worlds: int = 1,
                parallel: int | None = None, loop_time_cap: float | None = None, values: dict | None = None,
                **_) -> dict:
    """A round of a murmind stages stage run by this script (runner: {call: "continuous.py:stage_round", args: [...]}):
    members[:present] are there from the start, members[present:] join at the times `joins`; `args` are the flags of
    the run (world, model, operators), followed by --urls (`urls`, none: the mock model), --n, --seed, --hours (the
    stage's duration), --device, --out, --stage.

    worlds > 1 (the stage's `worlds`): the members are split into that many worlds, each a run of this script with its
    own clock (out/w<k>, seed seed * 1000 + k), `parallel` of them at once (default all). A world steps at full speed
    until a robot waits for an answer; the worlds share the model servers, so their requests are batched together.
    Every world runs the stage's duration in its own simulated time.

    values (a stage's value_carry): the skill values the runs start from; the result then has the values at the end
    (summed over the worlds).

    Returns the round's row (means over its windows, the last window's libraries and diversity; with worlds, the
    robots' means over the worlds and one entry per world in "worlds"), the members' libraries at the end and the
    skills they hold."""
    import subprocess

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    worlds = max(1, int(worlds))
    if worlds > 1 and joins:
        raise ValueError("worlds > 1: members run in worlds of their own, without joins")
    parts = [members] if worlds == 1 else [list(x) for x in np.array_split(np.array(members, dtype=object), worlds)
                                         if len(x)]
    runs = []
    for k, part in enumerate(parts):
        o = out if worlds == 1 else out / f"w{k:02d}"
        o.mkdir(parents=True, exist_ok=True)
        here = present if worlds == 1 else len(part)
        label = {"stage": stage.get("name"), "stage_index": stage.get("index"), "round": round,
                 **({"world": k} if worlds > 1 else {})}
        _stage_file(o, part, here, joins if worlds == 1 else [], rules, pool, loop_time_cap, label, values)
        s = seed if worlds == 1 else seed * 1000 + k
        cmd = [python or sys.executable, str(Path(__file__).resolve()), *[str(x) for x in (args or [])],
               *(["--urls", *[str(u) for u in urls]] if urls else []), "--n", str(len(part)), "--seed", str(s),
               "--hours", repr(float(stage["duration"]) / 3600.0), "--device", device, "--out", str(o),
               "--stage", str(o / "stage.json"), "--checkpoint-every", "0"]
        runs.append((o, cmd, len(part), s))
    t0 = time.perf_counter()
    width = len(runs) if parallel is None else max(1, int(parallel))
    procs: list = []
    for o, cmd, _, _ in runs:
        while len([p for p in procs if p.poll() is None]) >= width:
            time.sleep(0.05)
        procs.append(subprocess.Popen(cmd, stdout=open(o / "run.out", "w"), stderr=subprocess.STDOUT))
    for p, (o, cmd, _, _) in zip(procs, runs):
        if p.wait() != 0:
            raise subprocess.CalledProcessError(p.returncode, cmd)
    wall = time.perf_counter() - t0
    rows, new = [], []
    carried = {} if values is not None else None  # the skill values at the end, summed over the worlds
    for k, (o, _, n, s) in enumerate(runs):
        row, got = _collect(o, pool, tag=f"r{round}w{k}", values=carried)
        rows.append((row, n, s))
        new += got
    more = {"values": carried} if values is not None else {}
    if worlds == 1:
        return {"row": rows[0][0], "members": new, **more}
    return {"row": _merge_rows(rows, float(stage["duration"]), wall, new), "members": new, **more}


def _stage_file(o: Path, members: list, present: int, joins: list, rules, pool: dict,
                loop_time_cap: float | None = None, label: dict | None = None, values: dict | None = None) -> None:
    """stage.json of one run: the pool records its members hold (dependencies first), its slots and joins, the rules
    and the run-time cap of loops (a stage's loop_time_schedule)."""
    held = {s for m in members for s in m.get("library") or []}
    need, order = set(), []

    def visit(s):
        if s in need or s not in pool:
            return
        need.add(s)
        for k in _from(pool[s]):
            visit(k)
        order.append(s)

    for s in sorted(held):
        visit(s)
    spec = {"skills": [{k: pool[s][k] for k in ("name", "kind", "description", "definition")} for s in order],
            "slots": [{"library": m.get("library") or [], "alleles": m.get("alleles") or {}} for m in members[:present]],
            "joins": [{"t": float(t), "library": m.get("library") or [], "alleles": m.get("alleles") or {}}
                      for t, m in zip(joins, members[present:])],
            "rules": None if rules is None else {"allowed": None if rules.allowed is None else sorted(rules.allowed),
                                                 "forbidden": sorted(rules.forbidden), "keep": rules.keep,
                                                 **({"max_loop_time": rules.max_loop_time}
                                                    if getattr(rules, "max_loop_time", None) is not None else {})}}
    if loop_time_cap is not None:
        spec["loop_time_cap"] = float(loop_time_cap)
    if values is not None:  # a stage's value_carry: the skill values this run starts from
        spec["values"] = values
    if label:  # stage, stage_index, round (and world): copied into every window record, for timelines
        spec["label"] = {k: v for k, v in label.items() if v is not None}
    (o / "stage.json").write_text(json.dumps(spec, default=float))


def _collect(o: Path, pool: dict, tag: str = "w", values: dict | None = None) -> tuple[dict, list]:
    """The row of one run (means over its windows) and its members; the skills it made join the pool (a definition
    new to the pool under a name the pool holds is renamed, murmind.stages.merge_records)."""
    from murmind.stages import merge_records

    got = json.loads((o / "members.json").read_text())
    names = merge_records(pool, got["skills"], tag=tag)
    if values is not None:  # the run's skill values at the end (value_carry), under the pool's names, summed
        for sk, t in (got.get("values") or {}).items():
            d = values.setdefault(names.get(sk, sk), {})
            for kk, v in t.items():
                d[kk] = d.get(kk, 0.0) + float(v)
    rows = [json.loads(x) for x in open(o / "generations.jsonl") if x.strip()]
    summ = json.loads((o / "summary.json").read_text())

    def mean(k, rs=rows):
        v = [r[k] for r in rs if r.get(k) is not None]
        return float(np.round(np.mean(v), 4)) if v else None

    half = rows[len(rows) // 2:]
    last = rows[-1] if rows else {}
    row = {"windows": len(rows), "delivered": int(sum(r.get("delivered", 0) for r in rows)),
           "per_robot_per_min": mean("per_robot_per_min"), "second_half": mean("per_robot_per_min", half),
           "calls_per_min": mean("calls_per_min"), "call_interval_s": mean("call_interval_s"),
           "realtime_factor": mean("realtime_factor"), "bad_share": mean("bad_share", half),
           "loop_call_share": mean("loop_call_share", half), "loop_cycles": mean("loop_cycles", half),
           "kept_social": last.get("kept_social"), "learned_call_share": mean("learned_call_share", half),
           "library": last.get("library"), "diversity": last.get("diversity"),
           "score": {"mean": mean("per_robot_per_min", half)}, "wall_s": summ.get("wall_s"),
           **({"speed": summ["speed"]} if "speed" in summ else {}),
           **({"loop_ends": sum_ends([r["loop_ends"] for r in rows if r.get("loop_ends")])}
              if any(r.get("loop_ends") for r in rows) else {})}
    new = [{"library": [names.get(s, s) for s in m["library"]],
            "alleles": {names.get(g, g): v for g, v in (m.get("alleles") or {}).items()}, "score": float(m["delivered"])}
           for m in got["members"]]
    return row, new


def _merge_rows(rows: list, duration: float, wall: float, members: list) -> dict:
    """The row of a round run in worlds of their own: robot-weighted means of the worlds' numbers, deliveries summed,
    diversity over all members, the worlds' simulated seconds per wall second summed (world_speed, robot_speed), and
    one entry per world."""
    from murmind.skilllearn.diversity import diversity

    n = sum(k for _, k, _ in rows)

    def wmean(key, sub=None):
        v = [((r.get(key) or {}).get(sub) if sub else r.get(key), k) for r, k, _ in rows]
        v = [(x, k) for x, k in v if x is not None]
        return round(float(sum(x * k for x, k in v) / sum(k for _, k in v)), 4) if v else None

    out = {"clock": "per_world", "windows": sum(r["windows"] for r, _, _ in rows),
           "delivered": sum(r["delivered"] for r, _, _ in rows)}
    for key in ("per_robot_per_min", "second_half", "calls_per_min", "call_interval_s", "realtime_factor", "bad_share",
                "loop_call_share", "loop_cycles", "learned_call_share"):
        out[key] = wmean(key)
    out["kept_social"] = max((r.get("kept_social") or 0 for r, _, _ in rows), default=0)
    out["diversity"] = diversity([m["library"] for m in members])
    out["library"] = {"mean_size": round(float(np.mean([len(m["library"]) for m in members])), 3) if members else 0.0}
    out["score"] = {"mean": wmean("score", "mean")}
    out["wall_s"] = round(wall, 2)
    out["world_speed"] = round(len(rows) * duration / wall, 3) if wall > 0 else None  # world-seconds per wall second
    out["robot_speed"] = round(n * duration / wall, 3) if wall > 0 else None  # robot-seconds per wall second
    sp = [r.get("speed") or {} for r, _, _ in rows]
    req = [x.get("requests") for x in sp if x.get("requests") is not None]
    if req:
        from murmind.speed import speed_numbers

        out["speed"] = speed_numbers(sim_s=duration, wall_s=wall, decisions=sum(req), robots=n,
                                     servers=max((x.get("servers") or 1) for x in sp),
                                     server_rps=next((x.get("server_rps_given") for x in sp
                                                      if x.get("server_rps_given") is not None), None),
                                     prompt_tokens=sum(x.get("prompt_tokens") or 0 for x in sp),
                                     cached_tokens=sum(x.get("cached_tokens") or 0 for x in sp)
                                     if any(x.get("cached_tokens") is not None for x in sp) else None)
    if any(r.get("loop_ends") for r, _, _ in rows):
        out["loop_ends"] = sum_ends([r["loop_ends"] for r, _, _ in rows if r.get("loop_ends")], windows=False)
    out["worlds"] = [{"world": k, "robots": m, "seed": s, "sim_s": duration, "wall_s": r.get("wall_s"),
                      "delivered": r["delivered"], "per_robot_per_min": r["per_robot_per_min"],
                      "call_interval_s": r["call_interval_s"], "realtime_factor": r["realtime_factor"]}
                     for k, (r, m, s) in enumerate(rows)]
    return out


def sum_ends(recs: list, windows: bool = True) -> dict:
    """Loop ends of several windows (or of several worlds' rounds, windows=False) together: counts and causes summed,
    handlers added summed, handlers kept those of the last window (summed over worlds)."""
    out = {k: sum(r.get(k, 0) for r in recs) for k in ("abort", "time_cap", "handled", "done", "cut")}
    causes: Counter = Counter()
    for r in recs:
        causes.update(r.get("causes") or {})
    out["causes"] = dict(sorted(causes.items(), key=lambda x: (-x[1], x[0]))[:8])
    v = [r["abort_per_robot_min"] for r in recs if r.get("abort_per_robot_min") is not None]
    out["abort_per_robot_min"] = round(float(np.mean(v)), 4) if v else None
    hs = [r.get("handlers") or {} for r in recs]
    last = hs[-1:] if windows else hs
    out["handlers"] = {"added": sum(h.get("added", 0) for h in hs), "skills": sum(h.get("skills", 0) for h in last),
                       "kept": sum(h.get("kept", 0) for h in last)}
    return out


def _from(r: dict) -> list:
    """The skills a pool record's definition runs (blocks and their alternatives, loop handlers; a preset's base; a
    playbook's uses)."""
    d = r["definition"]
    if r["kind"] == "composite":
        return [o["skill"] for st in d.get("steps", []) for o in [st] + list(st.get("alts") or [])] + \
            [h["skill"] for h in (d.get("loop") or {}).get("handle") or []]
    return [d["base"]] if r["kind"] == "preset" else list(d.get("uses", []))


def _tradeoff(rows: list) -> dict:
    """Mean over the windows of the score-versus-calls numbers (task score: deliveries per robot per minute)."""
    out = {}
    for k in ("per_robot_per_min", "calls_per_min", "call_interval_s", "realtime_factor", "bad_share",
              "effective_genotypes", "loop_call_share", "loop_cycles"):
        v = [r[k] for r in rows if r.get(k) is not None]
        out[k] = round(float(np.mean(v)), 4) if v else None
    return out


def population(a, scene, demo) -> PopulationPolicy | None:
    """--population and --parent as a murmind.evolution.PopulationPolicy. --replace: population fixed, every
    refill's parent drawn by recent own deliveries (fitness scored by Demography.recent)."""
    if a.replace:
        return PopulationPolicy("fixed", parent={"type": "fitness", "score": demo.recent})
    if not a.population:
        return None
    mode, *v = a.population.split(":")
    name, *o = a.parent.split(":")
    score = lambda world: scene.regions.deliveries()  # noqa: E731  (each robot's own deliveries)
    cost = {}
    if a.call_cost or a.lexicographic is not None:  # deliberation cost: each robot's model calls since its birth
        cost = {"calls": lambda world: demo.ctrl.cog.calls, "call_cost": a.call_cost}
    lex = {"lexicographic": a.lexicographic} if a.lexicographic is not None else {}
    parent = {"uniform": lambda: {"type": "uniform"},
              "fitness": lambda: {"type": "fitness", "score": score, **cost},
              "tournament": lambda: {"type": "tournament", "score": score, "k": int(o[0]) if o else 3, **cost, **lex},
              "local": lambda: {"type": "local", "radius": float(o[0]) if o else 3.0}}[name]()
    return PopulationPolicy(mode, int(v[0]) if v else None, float(v[1]) if len(v) > 1 else 0.05, parent)


def call_spans(demo, rows) -> dict:
    """Simulated seconds from each decision that called a skill to the robot's next decision, per skill (its first
    call): this window's {skill: [calls, seconds]}, also added to demo.spans (all windows)."""
    out: dict = {}
    for r in sorted((r for r in rows if r.get("type") is None and r.get("agent") is not None and r.get("t") is not None),
                    key=lambda r: float(r["t"])):
        ag, t = int(r["agent"]), float(r["t"])
        prev = demo.prev_call.pop(ag, None)
        if prev is not None and prev[2] == r.get("born") and t >= prev[0]:
            for d in (out, demo.spans):
                e = d.setdefault(prev[1], [0, 0.0])
                e[0] += 1
                e[1] += t - prev[0]
        c = (r.get("decision") or {}).get("skill_calls")
        if c and r.get("error") is None:
            demo.prev_call[ag] = [t, c[0]["skill"], r.get("born")]
    return out


def skill_time(demo, spans=None) -> dict:
    """Mean simulated seconds per call of each skill (T_call): {skill: {"calls", "seconds_per_call"}}, most calls first."""
    sp = demo.spans if spans is None else spans
    return {k: {"calls": v[0], "seconds_per_call": round(v[1] / v[0], 3)}
            for k, v in sorted(sp.items(), key=lambda kv: (-kv[1][0], kv[0])) if v[0]}


def loop_cycles(cog, demo) -> dict:
    """Loops the robots started and the mean cycles per loop (all of the run, or since the last window with demo)."""
    st = cog.genes.stats if getattr(cog, "genes", None) is not None else {}
    now = {"loops": int(st.get("loops", 0)), "loop_cycles": int(st.get("loop_cycles", 0))}
    if demo is not None:
        d = {k: now[k] - demo.loops_before.get(k, 0) for k in now}
        demo.loops_before = now
        now = d
    return {"started": now["loops"], "cycles_per_loop": round(now["loop_cycles"] / now["loops"], 3) if now["loops"] else None}


def value_update(a, w, libs, demo, rows, alive) -> None:
    """Each robot's lineage value per skill: calls, and calls followed by the robot's own delivery within 60 s (decay
    a.value_decay per window). With --value-forget, a learned skill with at least a.value_min calls whose rate is below
    the rate of the primitive it starts with (the same lineage's) leaves the library."""
    for r in rows:
        c = (r.get("decision") or {}).get("skill_calls")
        if c and r.get("agent") is not None and r.get("error") is None:
            demo.pending.append((float(r["event"]["time"]), int(r["agent"]), c[0]["skill"]))
    ready = [x for x in demo.pending if x[0] <= w.time - 60.0]
    demo.pending = [x for x in demo.pending if x[0] > w.time - 60.0]
    for v in demo.val:
        for k in v:
            v[k][0] *= a.value_decay
            v[k][1] *= a.value_decay
    for t, ag, sk in ready:
        if not alive[ag] or demo.born[ag] > t:  # dead, or the slot holds a robot born after the call
            continue
        hit = any(t < x <= t + 60.0 for x in demo.dtimes.get(ag, ()))
        e = demo.val[ag].setdefault(sk, [0.0, 0.0])
        e[0] += 1.0
        e[1] += float(hit)
    if not a.value_forget:
        return
    for ag in np.flatnonzero(alive).tolist():
        v = demo.val[ag]
        for sk in list(libs.libs[ag]):
            e = v.get(sk)
            if e is None or e[0] < a.value_min:
                continue
            try:
                p = primitives.first_primitive(sk)
            except Exception:
                continue
            ep = v.get(p)
            if ep is None or ep[0] < a.value_min:
                continue
            if e[1] / e[0] < ep[1] / ep[0]:
                libs.remove(ag, sk)
                libs.events.append({"op": "value_forget", "agent": ag, "removed": sk})
                demo.value_forgotten += 1


def window_end(a, w, scene, ctrl, libs, life, log, demo, backend, out, wall) -> None:
    """Evidence, the record line, the decision log of this window."""
    alive = w.alive.numpy().astype(bool)
    rows = list(log.rows)
    del log.rows[:]
    if a.keep_logs and demo.window % a.keep_logs == 0:
        with gzip.open(out / f"decisions_w{demo.window:05d}.jsonl.gz", "wt") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    born = demo.born
    keep = []
    for r in rows:
        ag = r.get("agent")
        t = r.get("t0", r.get("t"))
        if ag is None or t is None or t >= born[int(ag)] - 1e-6:
            keep.append(r)
    libs.generation = demo.window
    libs.observe(keep, alive=alive)
    if libs.value is not None and not a.frozen:  # --value shared
        v = libs.value
        v.later.add([{"agent": int(k), "t": float(t)} for k, t in demo.new_deliveries], horizon=w.time, births=demo.new_births)
        demo.new_births, demo.new_deliveries = [], []
        v.update(keep, v.later)
        if a.value_forget:
            for e in v.forget(alive=alive):
                demo.value_forgotten += 1
    else:
        value_update(a, w, libs, demo, keep, alive)
    st = ctrl.cog.stats
    gs = backend.stats
    now = {"decisions": st["decisions"], "invalid": st["invalid"], "wakes": st["wakes"], "births": demo.births,
           "deaths": demo.deaths, "http": gs.http_errors}
    dlt = {k: now[k] - demo.stats_before.get(k, 0) for k in now}
    demo.stats_before = now
    dec_rows = [r for r in rows if r.get("type") is None and (r.get("decision") or {}).get("skill_calls")]
    learned_calls = sum(1 for r in dec_rows if r["decision"]["skill_calls"][0]["skill"] not in libs.base)
    from murmind.genes import looped

    loop_calls = sum(1 for r in dec_rows if looped(r["decision"]["skill_calls"][0]["skill"]))
    demo.loop_calls += loop_calls
    demo.call_rows += len(dec_rows)
    spans = call_spans(demo, rows)
    lc = loop_cycles(ctrl.cog, demo)
    held = [s for k, lib in enumerate(libs.libs) if alive[k] for s in lib]
    depths = []
    for s in held:
        try:
            depths.append(_depth([s]) - (2 if a.controller == "primitive" else 1))  # levels above the base skills
        except Exception:
            pass
    idle = demo.idle_sum / demo.alive_sum if demo.alive_sum else None
    demo.idle_sum = demo.alive_sum = 0.0
    gen = life.generation[alive] if alive.any() else np.zeros(1)
    n_alive = int(alive.sum())
    span = w.time - demo.t_window
    ends = {}
    if libs.loop_ends is not None:  # loop ends by cause and handler runs of the window, handlers added and kept
        libs.loop_ends.observe(take_ends(ctrl.cog), rows, alive)
        ends = libs.loop_ends.record(alive)
        ends["abort_per_robot_min"] = round(60.0 * ends["abort"] / max(n_alive, 1) / span, 4) if span > 0 else None
        ends = {"loop_ends": ends}
    lat = sorted(gs.latencies[-max(dlt["decisions"], 1):])
    row = libs.record(alive=alive, window=demo.window, t=round(w.time, 2), population=n_alive,
                      delivered=demo.delivered_window, per_robot_per_min=round(60.0 * demo.delivered_window / span / max(n_alive, 1), 5),
                      births=dlt["births"], deaths=dlt["deaths"],
                      lineage={"mean": round(float(gen.mean()), 3), "max": int(gen.max()), "min": int(gen.min())},
                      decisions=dlt["decisions"], invalid=dlt["invalid"], wakes=dlt["wakes"], http_errors=dlt["http"],
                      refill_rounds=demo.refills, **({"refills": life.refills} if a.population else {}),
                      credit_mean=round(float(demo.credit[alive].mean()), 3) if n_alive else 0.0,
                      decisions_per_delivery=round(dlt["decisions"] / demo.delivered_window, 3) if demo.delivered_window else None,
                      calls=len(dec_rows), learned_call_share=round(learned_calls / len(dec_rows), 4) if dec_rows else 0.0,
                      loop_call_share=round(loop_calls / len(dec_rows), 4) if dec_rows else 0.0,
                      loop_cycles=lc["cycles_per_loop"], loops_started=lc["started"],
                      seconds_per_call=skill_time(demo, spans),
                      idle_share=round(idle, 4) if idle is not None else None,
                      depth={"mean": round(float(np.mean(depths)), 3) if depths else 0.0, "max": int(max(depths, default=0))},
                      regrown=demo.regrown, seeds_left=len(demo.pile), replaced=demo.replaced + (life.refills if a.replace else 0), value_forgotten=demo.value_forgotten,
                      message_wakes_held=int(st.get("message_wakes_held", 0)),
                      latency_p50=round(lat[len(lat) // 2], 3) if lat else None,
                      latency_p95=round(lat[int(0.95 * (len(lat) - 1))], 3) if lat else None,
                      wall_s=round(wall, 2),
                      calls_per_min=round(60.0 * dlt["decisions"] / max(n_alive, 1) / span, 4) if span > 0 else None,
                      call_interval_s=round(span * n_alive / dlt["decisions"], 3) if dlt["decisions"] else None,
                      realtime_factor=round(span / wall, 3) if wall > 0 else None,
                      speed=demo.meter.window(span, n_alive, wall),
                      t0=round(demo.t_window, 3), wall_t0=round(time.time() - wall, 3), wall_t1=round(time.time(), 3),
                      joins=getattr(demo, "joins_window", []), **getattr(demo, "label", {}), **ends,
                      **(stage_measures(libs, alive) if a.stage else {}))
    demo.robot_s += n_alive * span
    demo.joins_window = []
    demo.trade.append({k: row[k] for k in ("per_robot_per_min", "calls_per_min", "call_interval_s", "realtime_factor",
                                           "loop_call_share", "loop_cycles")}
                      | {"bad_share": row.get("bad_share"),
                         "effective_genotypes": (row.get("diversity") or {}).get("effective_genotypes")})
    print(json.dumps({"window": demo.window, "t": round(w.time), "alive": n_alive, "delivered": demo.delivered_window,
                      "gen": row["lineage"]["mean"], "decisions": dlt["decisions"], "idle": row["idle_share"],
                      "learned": row["learned_call_share"], "seeds_left": len(demo.pile), "invalid": dlt["invalid"],
                      "http": dlt["http"], "lib": row["library"]["mean_size"], "distinct": row["library"]["distinct"],
                      "top": list(row["library"]["frequency"].items())[:3], "wall_s": round(wall, 1),
                      "rps": row["speed"]["requests_per_s"],
                      **({"ends": {k: ends["loop_ends"][k] for k in ("abort", "time_cap", "handled")}} if ends else {})}),
          flush=True)
    demo.window += 1
    demo.t_window = w.time
    demo.delivered_window = 0


if __name__ == "__main__":
    main()
