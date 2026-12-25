"""Cognitive layer: wakes agents on events, asks their controllers, and hands skills to the GPU.

One decision cycle (task.md 3.2):
    1. physics steps on; sensing updates the neighbor lists
    2. the event detector finds agents that should wake (skill done or failed, timeout,
       message, surroundings changed, heartbeat)
    3. a local observation is built for each of them
    4. controllers answer; model controllers go through the inference gateway, batched
    5. the answer is parsed and validated (format, then local visibility, then safety)
    6. the skill layer executes the skill on the GPU for many physics steps
    7. a skill that ends, fails or times out raises a new event

Asynchronous mode: physics never waits; a decision lands when the gateway answers, mapped to
simulated time. Synchronous mode: the world pauses at each check until every answer is in.

Locality: observations hold only the agent's own state, its current neighbors (by local handle,
never by global id), its inbox and its memory.

Sensor readings enter observations through `sensors` (name -> fn(agent) -> list of dicts, e.g. a
sensor's `describe`). Before the woken agents' observations are built, every mounted sensor with
`prepare(ids)` gets them, so an on-demand sensor (murmind.sensors.ImageCamera) renders their
images in one batch.

Controllers are assigned per agent and can be switched while the world runs (`assign`); agents
with different controllers and backends (rules, a mock model, remote models) run side by side.
Decisions and their outcomes are recorded by a DecisionLog (murmind.records).

Births and deaths: a dead agent (World.alive == 0) is not woken and sends nothing; an answer still in
flight for it is dropped (stats["dead_dropped"]) and its running decision's outcome is closed as "died".
A slot brought to life by World.spawn starts with a fresh mind: memory, plans, inbox, pending answer,
playbook reads, errors and heartbeat are cleared, and it is woken with START (info {"reason": "born"}).
What the newborn inherits (e.g. a skill library, murmind.skilllearn.SkillLibraries.attach) is set by
whoever spawned it.

Playbooks (murmind.skillkit.Playbook) reach model controllers through the observation, not as
tools: the names that `offer` returns which are registered playbooks (without `offer`: every
registered playbook) go into `obs.playbooks`, ordered by name. In "full" mode they carry their
instructions; in "progressive" mode only name and description, and an agent that asks to read
one (Decision.read, the read_skill tool) is woken again (READ) with its text in
`obs.playbook_text`, kept for `playbook_keep` seconds. The mode is `CognitionConfig.playbooks`,
or a controller's `playbook_mode` attribute.

Skill transfer (`transfer`, murmind.skilllearn.SkillTransfer): skills pass between neighbors over
the channel. At every check the skills that arrived are put to the receivers' acceptance rule and
the rule triggers send; with model shares, a woken agent's observation lists its own learned
skills (`obs.shareable`) and the parsers offer `share_skill`, addressed like a message. Skills
received since an agent's latest wake come in `obs.skills_received`. Without `transfer` none of
this runs.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from murmind import genes, skillkit
from murmind.agents import Decision, Event, EventKind, Message, Neighbor, Observation, SkillCall, priorities
from murmind.comm import LocalChannel
from murmind.inference import Gateway, PendingDecision
from murmind.records import DecisionLog, describe
from murmind.skillkit import SkillError, Status
from murmind.devio import fetch

# Accepted model calls in this process, by the name the model used (a composite counts once, not its steps) and
# playbooks read on request as "read:<name>". Diagnostics only (not simulation state, not checkpointed); the A/B
# tests of murmind.skilllearn.evaluation read the difference before and after an episode.
CALLS: Counter = Counter()

NO_EVENT = 99


@dataclass
class CognitionConfig:
    mode: str = "async"  # "async": physics never waits; "sync": wait for every answer
    check_hz: float = 10.0  # how often events are detected
    heartbeat: float = 10.0  # longest gap between decisions [s]
    # Adaptive heartbeat: when a heartbeat wake ends with "carry on" (same skill, same
    # parameters), the agent's gap grows by heartbeat_growth, up to heartbeat_max. Any other
    # event, or a changed decision, resets it to `heartbeat`. heartbeat_max=None keeps it fixed.
    heartbeat_max: float | None = None
    heartbeat_growth: float = 2.0
    cooldown: float = 1.0  # no new wake within this time after the last one [s]
    neighbor_change: int = 3  # wake when the neighbor count changed this much since the last wake
    max_retries: int = 2  # invalid answers sent back to the model before giving up
    max_neighbors_in_obs: int = 8
    log_path: str | None = None  # JSON lines: decisions and their outcomes (murmind.records; replay and fine-tuning data)
    playbooks: str = "full"  # offered playbooks: "full" (their text in the input) or "progressive" (read_skill on request)
    playbook_keep: float = 0.0  # progressive: seconds a playbook's text stays in observations after a read (0: the next one)


ID_KEYS = ("id", "sender", "agent", "target")
OBJECT_KEYS = ("object",)  # object indices in readings (murmind.objects), shown as "object:k"
GLOBAL_KEYS = ("pos", "position", "xy")


def localize(readings: list[dict], refs: dict) -> list[dict]:
    """Sensor readings as the agent may see them: agent ids become local handles, global positions are dropped.

    An agent the agent already knows as a neighbor keeps its handle ("neighbor:k"); any other gets
    a new handle "seen:k", added to `refs` for this decision. Skills that need a neighbor still
    check it against the current neighbor list. Objects become handles "object:k".
    """
    seen = {v: k for k, v in refs.items() if not k.startswith("object:")}
    objs = {v: k for k, v in refs.items() if k.startswith("object:")}
    out = []
    for r in readings:
        r = {k: v for k, v in r.items() if k not in GLOBAL_KEYS}
        for k in OBJECT_KEYS:
            if k in r and isinstance(r[k], (int, np.integer)) and r[k] >= 0:
                o = int(r[k])
                if o not in objs:
                    objs[o] = f"object:{len(objs)}"
                    refs[objs[o]] = o
                r[k] = objs[o]
        for k in ID_KEYS:
            if k in r and isinstance(r[k], (int, np.integer)) and r[k] >= 0:
                j = int(r[k])
                if j not in seen:
                    seen[j] = f"seen:{sum(1 for h in refs if h.startswith('seen:'))}"
                    refs[seen[j]] = j
                r[k] = seen[j]
        out.append(r)
    return out


class _Ctx:
    """An agent's view for validating a call: refs (local handle -> agent id, as the agent saw it when it decided),
    visible (agent ids it sees now; a set, or a function that gives it, called on first use), max_speed, half_size,
    defaults."""

    __slots__ = ("agent", "refs", "_visible", "max_speed", "half_size", "defaults")

    def __init__(self, agent: int, refs: dict, visible, max_speed: float, half_size: float, defaults: dict):
        self.agent, self.refs, self._visible = agent, refs, visible
        self.max_speed, self.half_size, self.defaults = max_speed, half_size, defaults

    @property
    def visible(self) -> set:
        if callable(self._visible):
            self._visible = self._visible()
        return self._visible


class _State(dict):
    """The world as of a check, fetched from the device one array at a time, on first use (see Cognition._full_state)."""

    def __init__(self, world):
        super().__init__()
        self.world = world

    def __missing__(self, key):
        w = self.world
        if key == "pos":
            v = fetch(w.pos)[0][:, :2]
        elif key == "vel":
            v = fetch(w.vel)[0][:, :2]
        elif key == "head":
            v = fetch(w.heading)[0][:, :2]
        elif key == "nbr":
            v = fetch(w.nbr)[0].reshape(-1, w.cfg.neighbor_capacity)
        elif key == "skill":
            v = fetch(w.skill)[0]
        elif key == "type":
            v = np.asarray(w.type_id)
        else:
            raise KeyError(key)
        self[key] = v
        return v

    def full(self) -> dict:
        for k in ("pos", "vel", "head", "nbr", "skill", "type"):
            self[k]
        return self


@dataclass
class _Step(SkillCall):
    on_timeout: str = "wake"  # a step of a composite skill may move on when its time is up


class Cognition:
    """Attach to a World; drives the controlled agents. Others keep running their skills."""

    def __init__(self, world, controllers: list[tuple[np.ndarray, object]], cfg: CognitionConfig | None = None,
                 gateway: Gateway | None = None, channel: LocalChannel | None = None,
                 max_speed: np.ndarray | float = 1.0, skill_defaults: dict | None = None, log: DecisionLog | None = None,
                 sensors: dict[str, Callable[[int], list]] | None = None, offer: Callable | None = None,
                 transfer=None, alleles: Callable | None = None):
        self.world = world
        self.cfg = cfg = cfg or CognitionConfig()
        self.gateway = gateway
        self.channel = channel
        n = world.n
        self.controllers = [c for _, c in controllers]
        self.ctrl = np.full(n, -1, int)
        for k, (ids, _) in enumerate(controllers):
            self.ctrl[np.asarray(ids)] = k
        self.ids = np.nonzero(self.ctrl >= 0)[0]
        self.max_speed = np.full(n, max_speed, float) if np.isscalar(max_speed) else np.asarray(max_speed, float)
        self.defaults = skill_defaults or {}
        # sensor readings for observations: name -> fn(agent) -> list of dicts, e.g. {"camera": cam.describe}
        self.sensors = sensors or {}
        # skills offered per decision: offer(agent, obs, event) -> tool names (e.g. murmind.skilllearn.SceneRetriever);
        # None offers every registered tool
        self.offer = offer
        self.offered: dict[int, tuple] = {}  # agent -> (tool names offered, the skills their plans may run)
        self.offered_playbooks: dict[int, list] = {}  # agent -> playbook names offered at its latest wake
        self.read: dict[int, dict] = {}  # agent -> {playbook: time until which its text is shown}
        if cfg.playbooks not in ("full", "progressive"):
            raise ValueError("CognitionConfig.playbooks must be 'full' or 'progressive'")

        self.ev_kind = np.full(n, NO_EVENT, int)
        self.ev_info: dict[int, dict] = {}
        self.ev_kind[self.ids] = EventKind.START
        self.last_wake = np.full(n, -np.inf)
        self.assign_tick = np.full(n, -1, int)
        self.reported = np.ones(n, bool)  # status of the current skill already turned into an event
        self.deadline = np.full(n, np.inf)
        self.next_on_timeout = np.zeros(n, bool)
        self.count_at_wake = np.zeros(n, int)
        self.retries = np.zeros(n, int)
        self.hb = np.full(n, cfg.heartbeat)  # current heartbeat gap per agent
        self.current: dict[int, tuple[int, list]] = {}  # skill and parameters last assigned
        self.pending: dict[int, tuple[PendingDecision, Event, dict, str | None]] = {}
        self.plans: dict[int, list] = {}  # remaining skill calls after the current one
        # nested composite steps of the running plan (skillkit.expand_calls, call.units): agent -> {unit: [deadline,
        # on_timeout]}; the unit whose deadline is the current one; plan calls skipped when a unit's time was up
        self.units: dict[int, dict] = {}
        self.cut: dict[int, int] = {}
        self.skipped: dict[int, int] = {}
        self.memory: list[dict] = [{} for _ in range(n)]
        self.errors: dict[int, str] = {}
        self.refs: dict[int, dict] = {}
        self.every = max(1, int(round(world.cfg.physics_hz / cfg.check_hz)))
        self.stats = {"wakes": 0, "decisions": 0, "invalid": 0, "gave_up": 0, "by_event": {}}
        self._updates: dict[int, tuple[int, list]] = {}
        self._sources: list = []  # (fn(now) -> [(agents, info)], kind), see add_event_source
        self.log = log or (DecisionLog(cfg.log_path) if cfg.log_path else None)
        if self.log is not None:
            self.log.bind(self)
        self._backends = self._find_backends()
        # skills sent between neighbors over the channel (murmind.skilllearn.SkillTransfer); None: no transfer
        self.transfer = transfer
        if transfer is not None:
            transfer.bind(self)
        # genes with regulated blocks (murmind.genes): their interpreter, made on first use; per-agent parameter values
        # of genes, alleles(agent, gene) -> dict or None (e.g. SkillLibraries.allele)
        self.genes = None
        self.calls = np.zeros(world.n, np.int64)  # model decisions of each slot's current occupant
        self.alleles = alleles
        world.attach(self)

    # ---- observer hook --------------------------------------------------------------------
    def on_tick(self, world) -> None:
        if world.last_sense_tick >= 0 and world.tick % self.every == 0:  # neighbors must be known
            self.check()

    def check(self) -> None:
        w = self.world
        now = w.time
        if self.cfg.mode == "async":
            for g in self._backends:
                g.poll(now)
        before = getattr(self, "s_alive", None)
        self._snapshot()
        self._bury(before)
        self._collect_answers()
        if self.channel is not None:
            got = self.channel.deliver(now)
            got = got[self.ctrl[got] >= 0] if len(got) else got
            self._raise(got, EventKind.MESSAGE)
        if self.transfer is not None:
            self.transfer.step(now, self.s_alive)
        for fn, kind in self._sources:
            for agents, info in fn(now):
                agents = np.asarray(agents, int)
                self._raise(agents[self.ctrl[agents] >= 0] if len(agents) else agents, kind, info)
        self._detect()
        self._wake(now)
        if self.cfg.mode == "sync" and self._backends and self.pending:
            for g in self._backends:
                g.drain(now)
            self._collect_answers()
        self._flush()
        if self.log is not None:
            self.log.on_check()

    def add_event_source(self, fn, kind: EventKind = EventKind.SENSED) -> None:
        """Wake agents on events found elsewhere: at every check, `fn(now)` returns [(agents, info), ...]
        (e.g. murmind.regions.Regions.event_source: an object delivered, a region entered)."""
        self._sources.append((fn, EventKind(kind)))

    def raise_event(self, agents, kind: EventKind, info: dict | None = None) -> None:
        """Wake these agents at the next check with an event of `kind` (a built-in kind or one defined with
        murmind.agents.event_kind) and `info`. Agents without a controller, dead agents and agents already waiting
        for an event of higher priority are left as they are."""
        agents = np.atleast_1d(np.asarray(agents, int))
        self._raise(agents[self.ctrl[agents] >= 0] if len(agents) else agents, EventKind(kind), info)

    # ---- controllers ---------------------------------------------------------------------
    def _find_backends(self) -> list:
        """Every backend any controller has used (kept after a switch, so that answers still land)."""
        out = [self.gateway] if self.gateway is not None else []
        out += [g for g in getattr(self, "_backends", []) if all(g is not x for x in out)]
        for c in self.controllers:
            g = getattr(c, "gateway", None)
            if g is not None and all(g is not x for x in out):
                out.append(g)
        return out

    def assign(self, ids, controller=None, model: str | None = None, pending: str = "drop", wake: bool = False,
               version: str | None = None) -> dict:
        """Give agents another controller, also while the world runs; returns the switch event.

        controller: the new controller, or None with `model` to keep each agent's controller and
        ask another model of its backend (ModelController.with_model, labelled `version` in the records,
        e.g. a LoRA adapter served by the same servers); None without `model`
        releases the agents (they keep running their current skill). pending: "drop" forgets
        answers still in flight for switched agents (they are woken again), "land" lets them
        arrive and apply. wake: wake every switched agent at once. The switch is written to the
        decision log and to world.events (so a Recorder keeps it).
        """
        if pending not in ("drop", "land"):
            raise ValueError("pending must be 'drop' or 'land'")
        ids = np.atleast_1d(np.asarray(ids, int))
        if controller is None and model is not None:
            groups: dict[int, list] = {}
            for a in ids:
                if self.ctrl[a] < 0:
                    raise ValueError(f"agent {a} has no controller to switch the model of")
                groups.setdefault(int(self.ctrl[a]), []).append(int(a))
            evs = [self.assign(g, self.controllers[k].with_model(model, version), pending=pending, wake=wake)
                   for k, g in groups.items()]
            return evs[0] if len(evs) == 1 else {"type": "controller", "switches": evs}
        if controller is None:
            k = -1
        else:
            k = next((i for i, c in enumerate(self.controllers) if c is controller), -1)
            if k < 0:
                self.controllers.append(controller)
                k = len(self.controllers) - 1
        old = self.ctrl[ids].copy()
        ids = ids[old != k]
        old = old[old != k]
        dropped = []
        for a, o in zip(ids.tolist(), old.tolist()):
            if a in self.pending and (pending == "drop" or k < 0):
                p = self.pending.pop(a)[0]
                g = getattr(self.controllers[o], "gateway", None) if o >= 0 else None
                if hasattr(g, "cancel") and hasattr(p, "ticket"):
                    g.cancel(p.ticket)
                dropped.append(a)
        self.ctrl[ids] = k
        self.ids = np.nonzero(self.ctrl >= 0)[0]
        self._backends = self._find_backends()
        if k < 0:
            self.ev_kind[ids] = NO_EVENT
            for a in ids.tolist():
                self.plans.pop(a, None)
                self.ev_info.pop(a, None)
            if self.genes is not None:
                self.genes.forget(ids)
        else:
            self._raise(ids[old < 0], EventKind.START)
            self._raise(ids if wake else np.array(dropped, int), EventKind.START, {"reason": "switch"})
        ev = {"time": self.world.time, "type": "controller", "agents": ids.tolist(), **describe(controller),
              "pending": pending, "dropped": dropped}
        self.world.events.append(ev)
        if self.log is not None:
            self.log.switched({"t": round(self.world.time, 3), **{k_: v for k_, v in ev.items() if k_ not in ("time", "type")}})
        return ev

    # ---- births and deaths ---------------------------------------------------------------
    def on_spawn(self, world, ids) -> None:
        """World.spawn brought these slots to life: each controlled one starts with a fresh mind and wakes (START)."""
        ids = np.asarray(ids, int)
        if hasattr(self, "s_alive"):
            self.s_alive[ids] = 1
        ids = ids[self.ctrl[ids] >= 0]
        if not len(ids):
            return
        self._forget(ids)
        if self.log is not None and hasattr(self.log, "spawned"):
            self.log.spawned(ids, world.time)
        for a in ids.tolist():
            self.memory[a] = {}
            for d in (self.errors, self.refs, self.offered, self.offered_playbooks, self.read, self.current, self._updates):
                d.pop(a, None)
            self.ev_info[a] = {"reason": "born"}
        self.ev_kind[ids] = EventKind.START
        self.last_wake[ids] = -np.inf
        self.count_at_wake[ids] = 0
        self.retries[ids] = 0
        self.hb[ids] = self.cfg.heartbeat
        self.deadline[ids] = np.inf
        self.next_on_timeout[ids] = False
        self.reported[ids] = True

    def _bury(self, before: np.ndarray | None) -> None:
        """Controlled agents that died since the last check (all dead ones at the first): no events, plans or answers."""
        ids = self.ids
        dead = ids[(self.s_alive[ids] == 0) & (True if before is None else before[ids] != 0)]
        if len(dead):
            self.ev_kind[dead] = NO_EVENT
            self._forget(dead)

    def _forget(self, ids: np.ndarray) -> None:
        """Drop what a slot's previous (or dead) occupant left: its answer in flight, plan, event, inbox, open outcome."""
        s = set(ids.tolist())
        for a in s.intersection(self.pending):
            p = self.pending.pop(a)[0]
            g = getattr(self.controllers[self.ctrl[a]], "gateway", None)
            if hasattr(g, "cancel") and hasattr(p, "ticket"):
                g.cancel(p.ticket)
            self.stats["dead_dropped"] = self.stats.get("dead_dropped", 0) + 1
        for d in (self.plans, self.units, self.cut, self.skipped, self.ev_info):
            for a in s.intersection(d):
                del d[a]
        if self.genes is not None:
            self.genes.forget(ids)
        self.calls[np.asarray(ids, int)] = 0
        if self.channel is not None:
            for a in s:
                if self.channel.inbox[a]:
                    self.channel.inbox[a] = []
                if getattr(self.channel, "skill_inbox", None) and a in self.channel.skill_inbox:
                    del self.channel.skill_inbox[a]
        if self.transfer is not None:
            self.transfer.forget(ids, self.world.time)
        if self.log is not None and hasattr(self.log, "died"):
            self.log.died(ids)

    # ---- state ---------------------------------------------------------------------------
    def _snapshot(self) -> None:
        w = self.world
        self.s_status, self.s_count, alive = fetch(w.status, w.nbr_count, w.alive)
        self.s_alive = alive.copy() if w.alive.device.is_cpu else alive  # on CPU numpy() is a view of the world's array
        self._full = None  # positions and neighbor lists, fetched only if someone wakes

    def world_state(self) -> dict:
        """The world as of the current check, observer side: arrays over all agent slots "pos", "vel", "head" (xy),
        "nbr" (neighbor ids, N x capacity), "skill" and "type". Fetched from the device once per check, on first use.
        For decision-log metrics and analysis; controllers get only their local observation."""
        return self._full_state().full()

    def _full_state(self) -> _State:
        """The world as of the current check; each array is fetched once, when first read."""
        if self._full is None:
            self._full = _State(self.world)
        return self._full

    def _raise(self, agents: np.ndarray, kind: EventKind, info: dict | None = None) -> None:
        if len(agents) == 0:
            return
        agents = np.asarray(agents, int)
        alive = getattr(self, "s_alive", None)
        if alive is not None:
            agents = agents[alive[agents] != 0]
        kind = EventKind(kind)
        better = agents[kind.priority < priorities()[self.ev_kind[agents]]]
        held = better[self.ev_kind[better] == EventKind.START]
        if len(held):  # a newborn's first wake stays START (reason born)
            born = [a for a in held.tolist() if self.ev_info.get(a, {}).get("reason") == "born"]
            if born:
                better = better[~np.isin(better, born)]
        self.ev_kind[better] = kind
        for a in better:
            if info:
                self.ev_info[int(a)] = info
            else:
                self.ev_info.pop(int(a), None)

    def _detect(self) -> None:
        w, now = self.world, self.world.time
        ids = self.ids[self.s_alive[self.ids] != 0]
        fresh = (w.last_sense_tick >= self.assign_tick[ids]) & ~self.reported[ids]
        st = self.s_status[ids]
        done = ids[fresh & (st == Status.DONE)]
        failed = ids[fresh & (st == Status.FAILED)]
        self.reported[done] = True
        self.reported[failed] = True
        if self.genes is not None:  # agents running genes advance in the interpreter
            done, failed = self.genes.on_check(done, failed, now)
        # a finished skill with more planned calls continues without asking the controller
        follow_on = np.array([a for a in done if self.plans.get(int(a))], int)
        for a in follow_on:
            call, ref_snapshot = self.plans[int(a)].pop(0)
            self._apply_call(int(a), call, ref_snapshot)
        done = np.setdiff1d(done, follow_on)
        self._raise(failed, EventKind.SKILL_FAILED)
        self._raise(done, EventKind.SKILL_DONE)
        timed = ids[now >= self.deadline[ids]]
        if self.genes is not None and self.genes.stack:  # the interpreter keeps the time of genes' blocks
            timed = timed[~np.isin(timed, list(self.genes.stack))]
        step_on = timed[self.next_on_timeout[timed]]  # composite steps that move on when their time is up
        for a in step_on:
            self.deadline[a] = np.inf
            u = self.cut.pop(int(a), None)
            if u is not None and self.plans.get(int(a)):  # a nested composite's time is up: skip the rest of it
                plan, k = self.plans[int(a)], 0
                while k < len(plan) and any(x[0] == u for x in getattr(plan[k][0], "units", ())):
                    k += 1
                del plan[:k]
                if k and self.log is not None:
                    self.skipped[int(a)] = self.skipped.get(int(a), 0) + k
            if self.plans.get(int(a)):
                call, ref_snapshot = self.plans[int(a)].pop(0)
                self._apply_call(int(a), call, ref_snapshot)
            else:
                self._raise(np.array([a]), EventKind.SKILL_DONE)
        wake_on = np.setdiff1d(timed, step_on)
        for a in wake_on:
            u = self.cut.pop(int(a), None)
            if u is not None:  # a nested composite's time is up: it no longer bounds the steps after the wake
                self.units[int(a)][u][0] = np.inf
        self._raise(wake_on, EventKind.TIMEOUT)
        self._raise(ids[np.abs(self.s_count[ids] - self.count_at_wake[ids]) >= self.cfg.neighbor_change], EventKind.NEIGHBORS)
        self._raise(ids[np.isfinite(self.last_wake[ids]) & (now - self.last_wake[ids] >= self.hb[ids])], EventKind.HEARTBEAT)

    # ---- waking --------------------------------------------------------------------------
    def _wake(self, now: float) -> None:
        ids = self.ids[self.s_alive[self.ids] != 0]
        busy = np.zeros(self.world.n, bool)
        if self.pending:
            busy[list(self.pending)] = True
        cand = ids[(self.ev_kind[ids] < NO_EVENT) & ~busy[ids]]
        cool = (now - self.last_wake[cand] >= self.cfg.cooldown) | (self.ev_kind[cand] == EventKind.INVALID) \
            | (self.ev_kind[cand] == EventKind.READ)
        cand = cand[cool]
        if not len(cand):
            return
        s = self._full_state()
        for sensor in self.world.sensors.values():  # on-demand sensors (e.g. the image camera) render the woken in one batch
            if hasattr(sensor, "prepare"):
                sensor.prepare(cand)
        for a in cand:
            a = int(a)
            kind = EventKind(self.ev_kind[a])
            ev = Event(kind, now, self.ev_info.pop(a, {}))
            self.ev_kind[a] = NO_EVENT
            obs, refs = self._observe(a, s, now)
            self.refs[a] = refs
            if self.transfer is not None:
                obs.skills_received = self.transfer.take_received(a, refs)
                if self.transfer.model:
                    obs.shareable = self.transfer.shareable(a, now) or None
            pbs = list(skillkit.PLAYBOOKS)
            if self.offer is not None:
                names = list(self.offer(a, obs, ev))
                pbs = [n for n in names if n in skillkit.PLAYBOOKS]
                obs.skills = [n for n in names if n not in skillkit.PLAYBOOKS] if pbs else names
                self.offered[a] = (obs.skills, skillkit.with_steps(obs.skills))
            if pbs or a in self.offered_playbooks:
                self._offer_playbooks(a, obs, pbs, now)
            self.last_wake[a] = now
            self.count_at_wake[a] = self.s_count[a]
            if kind == EventKind.TIMEOUT:
                self.deadline[a] = np.inf
            self.stats["wakes"] += 1
            self.stats["by_event"][kind.name] = self.stats["by_event"].get(kind.name, 0) + 1
            out = self.controllers[self.ctrl[a]].on_event(a, ev, obs)
            if self.log is not None:
                self.log.woken(a, obs, out)
            if isinstance(out, Decision):
                self._resolve(a, out, ev, refs, None, None)
            else:
                prompt = out.ticket.request.prompt if hasattr(out, "ticket") else None
                self.pending[a] = (out, ev, refs, prompt)

    def _offer_playbooks(self, a: int, obs: Observation, names: list, now: float) -> None:
        if not names:
            self.offered_playbooks.pop(a, None)
            return
        mode = getattr(self.controllers[self.ctrl[a]], "playbook_mode", None) or self.cfg.playbooks
        pbs = sorted((skillkit.PLAYBOOKS[n] for n in dict.fromkeys(names)), key=lambda p: p.name)  # stable: prefix caching
        full = mode == "full"
        obs.playbooks = [{"name": p.name, "description": p.description, **({"instructions": p.instructions} if full else {})}
                         for p in pbs]
        self.offered_playbooks[a] = [p.name for p in pbs]
        held = self.read.get(a)
        if held and not full:
            text = {n: skillkit.PLAYBOOKS[n].instructions for n in sorted(held) if n in skillkit.PLAYBOOKS and n in names}
            obs.playbook_text = text or None
        if held:
            self.read[a] = {n: t for n, t in held.items() if t > now}
            if not self.read[a]:
                del self.read[a]

    def _observe(self, a: int, s: dict, now: float) -> tuple[Observation, dict]:
        cap_n = self.cfg.max_neighbors_in_obs
        p, h = s["pos"][a], s["head"][a]
        nb = s["nbr"][a, : min(self.s_count[a], cap_n)]
        neigh, refs = [], {}
        for k, j in enumerate(nb):
            ref = f"neighbor:{k}"
            refs[ref] = int(j)
            rel = s["pos"][j] - p
            neigh.append(Neighbor(ref, int(s["type"][j]), (rel[0], rel[1]), float(np.hypot(*rel)), (s["head"][j][0], s["head"][j][1])))
        inbox = []
        if self.channel is not None:
            seen = {v: k for k, v in refs.items()}
            for m in self.channel.take(a):
                inbox.append(Message(seen.get(m.sender, "unknown"), m.text, m.sent))
        st = self.s_status[a]
        obs = Observation(time=now, type=int(s["type"][a]), position=(p[0], p[1]), heading=(h[0], h[1]),
                          speed=float(np.hypot(*s["vel"][a])), skill=skillkit.name_of(s["skill"][a]),
                          skill_status=Status(int(st)).name.lower(), neighbors=neigh, inbox=inbox,
                          memory=dict(self.memory[a]), last_error=self.errors.pop(a, None))
        if self.sensors:
            obs.sensors = {name: localize(fn(a), refs) for name, fn in self.sensors.items()}
        return obs, refs

    # ---- answers -------------------------------------------------------------------------
    def _collect_answers(self) -> None:
        for a in [a for a, (p, *_rest) in self.pending.items() if p.done]:
            p, ev, refs, prompt = self.pending.pop(a)
            try:
                dec = p.result()
            except ValueError as e:
                self._invalid(a, str(e), ev, prompt, p.ticket.text)
                continue
            self._resolve(a, dec, ev, refs, prompt, p.ticket)

    def _invalid(self, a: int, err: str, ev: Event, prompt, answer) -> None:
        self.stats["invalid"] += 1
        self._write_log(a, ev, prompt, answer, None, err)
        if self.retries[a] < self.cfg.max_retries:
            self.retries[a] += 1
            self.errors[a] = err
            self._raise(np.array([a]), EventKind.INVALID)
        else:  # give up: keep running the current skill until the next event
            self.retries[a] = 0
            self.stats["gave_up"] += 1

    def _resolve(self, a: int, dec: Decision, ev: Event, refs: dict, prompt, ticket) -> None:
        answer = ticket.text if ticket is not None else None
        w = self.world
        unchanged = True
        read = getattr(dec, "read", None)
        if read:
            off = self.offered_playbooks.get(a, [])
            bad = [n for n in read if n not in off]
            if bad:
                self._invalid(a, f"playbook '{bad[0]}' is not offered now; available: {', '.join(off) or 'none'}",
                              ev, prompt, answer)
                return
        share = getattr(dec, "share", None)
        if share:
            tr = self.transfer
            ok = tr.shareable(a, w.time) if tr is not None and tr.model else []
            bad = [x.skill for x in share if x.skill not in ok]
            if bad:
                self._invalid(a, f"skill '{bad[0]}' cannot be shared now; shareable: {', '.join(ok) or 'none'}",
                              ev, prompt, answer)
                return
        if dec.skill_calls:
            try:  # validate the whole plan against what the agent sees now
                if a in self.offered:
                    off = [c.skill for c in dec.skill_calls if c.skill not in self.offered[a][0]]
                    if off:
                        raise SkillError(f"'{off[0]}' is not offered now; available: {', '.join(self.offered[a][0])}")
                gene = self._genes_in(dec.skill_calls)
                if gene:
                    for c in dec.skill_calls:  # a gene call's arguments are checked against its parameters
                        g = genes.composite_of(c.skill)
                        if g is not None:
                            skillkit._composite_values(g, c.args)
                    calls = None
                else:
                    calls = skillkit.expand_calls(dec.skill_calls, _Step)  # composite skills become their steps
                    skill, params = self._validate(a, calls[0], refs)
            except SkillError as e:
                self._invalid(a, str(e), ev, prompt, answer)
                return
        if dec.skill_calls and calls is None:  # regulated genes run in the interpreter
            self.units.pop(a, None)
            self.cut.pop(a, None)
            self.plans.pop(a, None)
            CALLS.update(c.skill for c in dec.skill_calls)
            if self.transfer is not None:
                self.transfer.used(a, [c.skill for c in dec.skill_calls], w.time)
            self.deadline[a] = np.inf
            self.next_on_timeout[a] = False
            if self.genes is None:
                self.genes = genes.Runner(self)
            self.genes.start(a, dec.skill_calls, refs)
            unchanged = False
        elif dec.skill_calls:
            if self.genes is not None:
                self.genes.forget([a])
            cur = self.current.get(a)
            unchanged = cur is not None and cur[0] == int(skill) and np.allclose(cur[1], params, atol=1e-3) \
                and len(calls) == 1
            self.units.pop(a, None)
            CALLS.update(c.skill for c in dec.skill_calls)
            if self.transfer is not None:
                self.transfer.used(a, [c.skill for c in dec.skill_calls], w.time)
            self.cut.pop(a, None)  # the old plan's nested composite no longer bounds anything
            self._apply_call(a, calls[0], refs, (skill, params))
            self.plans[a] = [(c, refs) for c in calls[1:]]
        self.retries[a] = 0
        if read:  # woken again with the text in the observation
            CALLS.update(f"read:{n}" for n in dict.fromkeys(read))
            held = self.read.setdefault(a, {})
            for n in read:
                held[n] = w.time + self.cfg.playbook_keep
            self._raise(np.array([a]), EventKind.READ, {"read": list(dict.fromkeys(read))})
        self._adapt_heartbeat(a, ev, unchanged)
        if dec.memory_update:
            self.memory[a].update(dec.memory_update)
        if self.channel is not None:
            self._full_state()
            for m in dec.messages:
                rcpt = self._recipients(a, m.to, refs)
                if rcpt is not None:
                    self.channel.send(w.time, a, m.text, rcpt)
            for x in (share or [])[: self.transfer.per_decision if share else 0]:
                rcpt = self._recipients(a, x.to, refs)
                if rcpt is not None:
                    self.transfer.send(w.time, a, x.skill, rcpt, "model")
        self.stats["decisions"] += 1
        self.calls[a] += 1
        self._write_log(a, ev, prompt, answer, dec, None)

    def _recipients(self, a: int, to: str | None, refs: dict) -> np.ndarray | None:
        """Who a message of agent `a` reaches: its neighbors within the channel range (to None), or the one neighbor
        `to` names if it is still a neighbor (else None)."""
        s = self._full_state()
        if to is None:
            nb = s["nbr"][a, : self.s_count[a]]
            d = np.hypot(*(s["pos"][nb] - s["pos"][a]).T) if len(nb) else np.zeros(0)
            return nb[d <= self.channel.cfg.range]
        if to in refs and refs[to] in set(s["nbr"][a, : self.s_count[a]].tolist()):
            return np.array([refs[to]])
        return None

    def _adapt_heartbeat(self, a: int, ev: Event, unchanged: bool) -> None:
        c = self.cfg
        if c.heartbeat_max is None:
            return
        if ev.kind == EventKind.HEARTBEAT and unchanged:
            self.hb[a] = min(self.hb[a] * c.heartbeat_growth, c.heartbeat_max)
        else:
            self.hb[a] = c.heartbeat

    @staticmethod
    def _genes_in(calls) -> bool:
        """Whether a plan calls a gene with regulated blocks (murmind.genes), which runs in the interpreter."""
        return genes.FORCE or any(genes.structured(c.skill) for c in calls)

    def _ctx(self, a: int, refs: dict) -> _Ctx:
        s = self._full_state()
        return _Ctx(a, refs, lambda: set(s["nbr"][a, : self.s_count[a]].tolist()), float(self.max_speed[a]),
                    self.world.cfg.half_size, self.defaults)

    def _validate(self, a: int, call, refs: dict):
        """Checked against the registered skills (skillkit): names, types, ranges, speed, visible neighbors."""
        if call.timeout is not None and not (isinstance(call.timeout, (int, float)) and call.timeout > 0) \
                and any(s.tool == call.skill for s in skillkit.tools()):
            raise SkillError("timeout must be a positive number of seconds")
        return skillkit.validate_call(call.skill, call.args, self._ctx(a, refs),
                                      self.offered[a][1] if a in self.offered else None)

    def _apply_call(self, a: int, call, refs: dict, checked: tuple | None = None) -> None:
        """Start `call` on agent a. checked: its (skill, params) from _validate(a, call, refs) at this check, if the
        caller has them (validation depends only on the call and what the agent sees now)."""
        if checked is not None:
            skill, params = checked
        else:
            try:
                skill, params = self._validate(a, call, refs)
            except SkillError as e:  # a later step of a plan no longer fits: ask again
                self.errors[a] = str(e)
                self.plans.pop(a, None)
                self._raise(np.array([a]), EventKind.INVALID)
                return
        self._updates[a] = (int(skill), params)
        self.current[a] = (int(skill), [float(x) for x in params])
        self.assign_tick[a] = self.world.tick
        self.reported[a] = False
        self.deadline[a] = self.world.time + call.timeout if call.timeout else np.inf
        self.next_on_timeout[a] = getattr(call, "on_timeout", "wake") == "next"
        units = getattr(call, "units", None)
        if units:  # a step of composites nested in the plan's composite: their timeouts bound it too
            self.cut.pop(a, None)
            held = self.units.setdefault(a, {})
            ids = [u for u, _, _ in units]
            for k in [k for k in held if k not in ids]:
                del held[k]
            for u, t, on in units:
                if u not in held:
                    held[u] = [self.world.time + t if t else np.inf, on]
            for u in ids:
                if held[u][0] < self.deadline[a]:
                    self.deadline[a], self.next_on_timeout[a], self.cut[a] = held[u][0], held[u][1] == "next", u
        elif a in self.units:
            del self.units[a]
            self.cut.pop(a, None)

    def _flush(self) -> None:
        if not self._updates:
            return
        if self._full is not None:  # the state of this check holds the skills as they were before these updates
            self._full["skill"]
        ids = np.array(list(self._updates), int)
        sk = np.array([self._updates[a][0] for a in ids], np.int32)
        pr = np.zeros((len(ids), max(len(v) for _, v in self._updates.values())), np.float32)
        for k, a in enumerate(ids):
            v = self._updates[a][1]
            pr[k, : len(v)] = v
        self.world.set_skills(ids, sk, pr)
        self._updates = {}

    # ---- checkpoints (murmind.checkpoint) --------------------------------------------------
    def state_dict(self, in_flight: str = "error") -> dict:
        from murmind.checkpoint import cognition_state

        return cognition_state(self, in_flight)

    def load_state_dict(self, d: dict) -> None:
        from murmind.checkpoint import load_cognition_state

        load_cognition_state(self, d)

    def reseed(self, seed: int) -> None:
        if self.channel is not None:
            self.channel.rng = np.random.default_rng(seed)
        if self.transfer is not None:
            self.transfer.rng = np.random.default_rng([seed, 1])

    # ---- recording ------------------------------------------------------------------------
    def _write_log(self, a, ev, prompt, answer, dec, err) -> None:
        if self.log is not None:
            self.log.decision(a, ev, prompt, answer, dec, err)

    def close(self) -> None:
        if self.log is not None:
            self.log.close()
            self.log = None
        self.world.detach(self)
