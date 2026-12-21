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
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from murmind.agents import Decision, Event, EventKind, Message, Neighbor, Observation
from murmind.comm import LocalChannel
from murmind.inference import Gateway, PendingDecision
from murmind.skills import Skill, Status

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
    log_path: str | None = None  # JSON lines: event, prompt, answer, decision (replay and fine-tuning data)


class SkillError(ValueError):
    pass


@dataclass
class _Ctx:
    agent: int
    refs: dict  # local handle -> agent id, as the agent saw it when it decided
    visible: set  # agent ids it sees now
    max_speed: float
    half_size: float
    defaults: dict


def _num(args: dict, key: str, default=None, lo=-np.inf, hi=np.inf) -> float:
    v = args.get(key, default)
    if v is None:
        raise SkillError(f"missing argument '{key}'")
    try:
        v = float(v)
    except (TypeError, ValueError):
        raise SkillError(f"argument '{key}' must be a number") from None
    if not np.isfinite(v) or v < lo or v > hi:
        raise SkillError(f"argument '{key}'={v:g} is out of range [{lo:g}, {hi:g}]")
    return v


def _speed(args: dict, ctx: _Ctx) -> float:
    v = _num(args, "speed", 0.8 * ctx.max_speed, 0.0)
    return min(v, ctx.max_speed)  # safety: never faster than the body allows


def _target(args: dict, ctx: _Ctx, key: str = "target") -> int:
    ref = args.get(key)
    if not isinstance(ref, str) or ref not in ctx.refs:
        raise SkillError(f"'{key}' must be one of your neighbor handles, e.g. 'neighbor:0'")
    j = ctx.refs[ref]
    if j not in ctx.visible:
        raise SkillError(f"{ref} is no longer visible")
    return j


def _stop(args, ctx):
    return Skill.STOP, []


def _navigate(args, ctx):
    h = ctx.half_size
    return Skill.NAVIGATE, [_num(args, "x", lo=-h, hi=h), _num(args, "y", lo=-h, hi=h), _speed(args, ctx),
                            _num(args, "tolerance", 0.5, 0.05)]


def _follow(args, ctx):
    return Skill.FOLLOW, [_target(args, ctx), _num(args, "distance", 1.0, 0.0, 10.0), _speed(args, ctx)]


def _flock(args, ctx):
    d = ctx.defaults.get("flock", [1.0, 0.05, 0.05, 0.4, 0.5, 0.05, 2.0])
    return Skill.FLOCK, [_num(args, "align", d[0], 0, 5), _num(args, "cohere", d[1], 0, 5), _num(args, "separate", d[2], 0, 5),
                         d[3], min(_num(args, "speed", d[4], 0), ctx.max_speed), d[5], d[6]]


SKILLS: dict[str, Callable] = {"stop": _stop, "navigate_to": _navigate, "follow": _follow, "flock": _flock}


class Cognition:
    """Attach to a World; drives the controlled agents. Others keep running their skills."""

    def __init__(self, world, controllers: list[tuple[np.ndarray, object]], cfg: CognitionConfig | None = None,
                 gateway: Gateway | None = None, channel: LocalChannel | None = None,
                 max_speed: np.ndarray | float = 1.0, skill_defaults: dict | None = None):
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

        self.ev_kind = np.full(n, NO_EVENT, int)
        self.ev_info: dict[int, dict] = {}
        self.ev_kind[self.ids] = EventKind.START
        self.last_wake = np.full(n, -np.inf)
        self.assign_tick = np.full(n, -1, int)
        self.reported = np.ones(n, bool)  # status of the current skill already turned into an event
        self.deadline = np.full(n, np.inf)
        self.count_at_wake = np.zeros(n, int)
        self.retries = np.zeros(n, int)
        self.hb = np.full(n, cfg.heartbeat)  # current heartbeat gap per agent
        self.current: dict[int, tuple[int, list]] = {}  # skill and parameters last assigned
        self.pending: dict[int, tuple[PendingDecision, Event, dict, str | None]] = {}
        self.plans: dict[int, list] = {}  # remaining skill calls after the current one
        self.memory: list[dict] = [{} for _ in range(n)]
        self.errors: dict[int, str] = {}
        self.refs: dict[int, dict] = {}
        self.every = max(1, int(round(world.cfg.physics_hz / cfg.check_hz)))
        self.stats = {"wakes": 0, "decisions": 0, "invalid": 0, "gave_up": 0, "by_event": {}}
        self._log = open(cfg.log_path, "a") if cfg.log_path else None
        self._updates: dict[int, tuple[int, list]] = {}
        world.attach(self)

    # ---- observer hook --------------------------------------------------------------------
    def on_tick(self, world) -> None:
        if world.last_sense_tick >= 0 and world.tick % self.every == 0:  # neighbors must be known
            self.check()

    def check(self) -> None:
        w = self.world
        now = w.time
        if self.gateway is not None and self.cfg.mode == "async":
            self.gateway.poll(now)
        self._snapshot()
        self._collect_answers()
        if self.channel is not None:
            got = self.channel.deliver(now)
            got = got[self.ctrl[got] >= 0] if len(got) else got
            self._raise(got, EventKind.MESSAGE)
        self._detect()
        self._wake(now)
        if self.cfg.mode == "sync" and self.gateway is not None and self.pending:
            self.gateway.drain(now)
            self._collect_answers()
        self._flush()

    # ---- state ---------------------------------------------------------------------------
    def _snapshot(self) -> None:
        w = self.world
        self.s_status = w.status.numpy()
        self.s_count = w.nbr_count.numpy()
        self._full = None  # positions and neighbor lists, fetched only if someone wakes

    def _full_state(self):
        if self._full is None:
            w = self.world
            cap = w.cfg.neighbor_capacity
            self._full = dict(pos=w.pos.numpy()[:, :2], vel=w.vel.numpy()[:, :2], head=w.heading.numpy()[:, :2],
                              nbr=w.nbr.numpy().reshape(-1, cap), skill=w.skill.numpy(), type=np.asarray(w.type_id))
        return self._full

    def _raise(self, agents: np.ndarray, kind: EventKind, info: dict | None = None) -> None:
        if len(agents) == 0:
            return
        agents = np.asarray(agents, int)
        better = agents[kind < self.ev_kind[agents]]
        self.ev_kind[better] = kind
        for a in better:
            if info:
                self.ev_info[int(a)] = info
            else:
                self.ev_info.pop(int(a), None)

    def _detect(self) -> None:
        w, ids, now = self.world, self.ids, self.world.time
        fresh = (w.last_sense_tick >= self.assign_tick[ids]) & ~self.reported[ids]
        st = self.s_status[ids]
        done = ids[fresh & (st == Status.DONE)]
        failed = ids[fresh & (st == Status.FAILED)]
        self.reported[done] = True
        self.reported[failed] = True
        # a finished skill with more planned calls continues without asking the controller
        follow_on = np.array([a for a in done if self.plans.get(int(a))], int)
        for a in follow_on:
            call, ref_snapshot = self.plans[int(a)].pop(0)
            self._apply_call(int(a), call, ref_snapshot)
        done = np.setdiff1d(done, follow_on)
        self._raise(failed, EventKind.SKILL_FAILED)
        self._raise(done, EventKind.SKILL_DONE)
        self._raise(ids[now >= self.deadline[ids]], EventKind.TIMEOUT)
        self._raise(ids[np.abs(self.s_count[ids] - self.count_at_wake[ids]) >= self.cfg.neighbor_change], EventKind.NEIGHBORS)
        self._raise(ids[np.isfinite(self.last_wake[ids]) & (now - self.last_wake[ids] >= self.hb[ids])], EventKind.HEARTBEAT)

    # ---- waking --------------------------------------------------------------------------
    def _wake(self, now: float) -> None:
        ids = self.ids
        busy = np.zeros(self.world.n, bool)
        if self.pending:
            busy[list(self.pending)] = True
        cand = ids[(self.ev_kind[ids] < NO_EVENT) & ~busy[ids]]
        cool = (now - self.last_wake[cand] >= self.cfg.cooldown) | (self.ev_kind[cand] == EventKind.INVALID)
        cand = cand[cool]
        if not len(cand):
            return
        s = self._full_state()
        for a in cand:
            a = int(a)
            kind = EventKind(self.ev_kind[a])
            ev = Event(kind, now, self.ev_info.pop(a, {}))
            self.ev_kind[a] = NO_EVENT
            obs, refs = self._observe(a, s, now)
            self.refs[a] = refs
            self.last_wake[a] = now
            self.count_at_wake[a] = self.s_count[a]
            if kind == EventKind.TIMEOUT:
                self.deadline[a] = np.inf
            self.stats["wakes"] += 1
            self.stats["by_event"][kind.name] = self.stats["by_event"].get(kind.name, 0) + 1
            out = self.controllers[self.ctrl[a]].on_event(a, ev, obs)
            if isinstance(out, Decision):
                self._resolve(a, out, ev, refs, None, None)
            else:
                prompt = out.ticket.request.prompt if hasattr(out, "ticket") else None
                self.pending[a] = (out, ev, refs, prompt)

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
                          speed=float(np.hypot(*s["vel"][a])), skill=Skill(int(s["skill"][a])).name.lower(),
                          skill_status=Status(int(st)).name.lower(), neighbors=neigh, inbox=inbox,
                          memory=dict(self.memory[a]), last_error=self.errors.pop(a, None))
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
        if dec.skill_calls:
            try:  # validate the whole plan against what the agent sees now
                skill, params = self._validate(a, dec.skill_calls[0], refs)
            except SkillError as e:
                self._invalid(a, str(e), ev, prompt, answer)
                return
            cur = self.current.get(a)
            unchanged = cur is not None and cur[0] == int(skill) and np.allclose(cur[1], params, atol=1e-3) \
                and len(dec.skill_calls) == 1
            self._apply_call(a, dec.skill_calls[0], refs)
            self.plans[a] = [(c, refs) for c in dec.skill_calls[1:]]
        self.retries[a] = 0
        self._adapt_heartbeat(a, ev, unchanged)
        if dec.memory_update:
            self.memory[a].update(dec.memory_update)
        if self.channel is not None:
            s = self._full_state()
            for m in dec.messages:
                if m.to is None:
                    nb = s["nbr"][a, : self.s_count[a]]
                    d = np.hypot(*(s["pos"][nb] - s["pos"][a]).T) if len(nb) else np.zeros(0)
                    rcpt = nb[d <= self.channel.cfg.range]
                elif m.to in refs and refs[m.to] in set(s["nbr"][a, : self.s_count[a]].tolist()):
                    rcpt = np.array([refs[m.to]])
                else:
                    continue
                self.channel.send(w.time, a, m.text, rcpt)
        self.stats["decisions"] += 1
        self._write_log(a, ev, prompt, answer, dec, None)

    def _adapt_heartbeat(self, a: int, ev: Event, unchanged: bool) -> None:
        c = self.cfg
        if c.heartbeat_max is None:
            return
        if ev.kind == EventKind.HEARTBEAT and unchanged:
            self.hb[a] = min(self.hb[a] * c.heartbeat_growth, c.heartbeat_max)
        else:
            self.hb[a] = c.heartbeat

    def _ctx(self, a: int, refs: dict) -> _Ctx:
        s = self._full_state()
        return _Ctx(a, refs, set(s["nbr"][a, : self.s_count[a]].tolist()), float(self.max_speed[a]),
                    self.world.cfg.half_size, self.defaults)

    def _validate(self, a: int, call, refs: dict):
        fn = SKILLS.get(call.skill)
        if fn is None:
            raise SkillError(f"unknown skill '{call.skill}'; available: {', '.join(SKILLS)}")
        if call.timeout is not None and not (isinstance(call.timeout, (int, float)) and call.timeout > 0):
            raise SkillError("timeout must be a positive number of seconds")
        return fn(call.args, self._ctx(a, refs))

    def _apply_call(self, a: int, call, refs: dict) -> None:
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

    def _flush(self) -> None:
        if not self._updates:
            return
        ids = np.array(list(self._updates), int)
        sk = np.array([self._updates[a][0] for a in ids], np.int32)
        pr = np.zeros((len(ids), 8), np.float32)
        for k, a in enumerate(ids):
            v = self._updates[a][1]
            pr[k, : len(v)] = v
        self.world.set_skills(ids, sk, pr)
        self._updates = {}

    # ---- recording ------------------------------------------------------------------------
    def _write_log(self, a, ev, prompt, answer, dec, err) -> None:
        if self._log is None:
            return
        row = {"t": round(self.world.time, 3), "agent": a, "event": ev.to_dict(), "prompt": prompt, "answer": answer, "error": err}
        if dec is not None:
            row["decision"] = {"skill_calls": [c.__dict__ for c in dec.skill_calls], "messages": [m.__dict__ for m in dec.messages],
                               "memory": dec.memory_update}
        self._log.write(json.dumps(row, default=float) + "\n")

    def close(self) -> None:
        if self._log:
            self._log.close()
            self._log = None
        self.world.detach(self)
