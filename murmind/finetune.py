"""Hooks for external fine-tuning frameworks: episode rollouts, captured situations and a simulated reward.

Murmind has no training loop. Trainers (TRL, verl, OpenRLHF, your own) own the algorithm and its
settings; the simulator provides data and rewards, and serves the trained model back to the robots
(murmind.serve with LoRA adapters, `cognition.assign(ids, model=...)`).

`build(seed)` makes one simulation: a murmind.scenario Run (`scenario.load(...).build(write=False)`
with the seed set), or any object with `.world` and `.cognition`, or a (world, cognition) pair. The
model agents get their controller from it; `model=` / `controller=` replace it for chosen agents.

Rollouts: whole episodes with a served model, one sample per model decision.

    ro = Rollouts(build, seeds=[0, 1], agents="models", model="forager-lora-v1", seconds=120,
                  reward=lambda rec, ep: dataset.default_score(rec) + ep["metrics"]["at_goal"])
    samples = ro.run()   # [{"prompt": messages, "completion", "logprobs", "reward", "seed", "agent", "t", ...}]

Situations and Scorer: GRPO-style training generates several completions for one model input and
needs a reward for each. A situation is a decision point captured from a run: the model input an
agent got and a checkpoint to replay it from. The scorer replays the situation, lets the agent act on
a completion in place of the model's answer, runs the world on for `horizon` seconds and calls
`reward(result)`.

    sit = Situations.collect(build, seeds=[0, 1], times=[30, 60, 90], agents=8)  # 8 model agents per time
    sit.save("situations/")
    scorer = Scorer(build, sit, horizon=10.0, reward=my_reward)
    scorer.score([situation_id, ...], [completion_text, ...])        # -> rewards
    trl.GRPOTrainer(model, reward_funcs=[scorer.reward_func()], train_dataset=Dataset.from_list(sit.dataset()))

The reward function is a plain callable, so it also fits verl (`compute_score(data_source, solution_str,
ground_truth, extra_info)`, with the situation id as ground truth, see `to_verl`) and OpenRLHF
(`reward_func(queries, prompts, labels)`).

Locality: model inputs are exactly what the agent was given at that moment (its local observation,
formatted by its controller). Rewards may use anything, including global state (`result.run`), since
they never enter a model input.

Replays are exact: the checkpoint restores the world bitwise, and the other agents are held to
deterministic behavior during a replay. The agents captured at the same moment wait for an answer
that never comes (they keep running their current skill), other model agents are released (or use
`others`, a rule controller), and agents run by rules go on as before. `result.matched` tells whether
the replayed model input (messages, tools and images) equals the captured one.

Fast mode (a backend with a latency model, murmind.inference): a run depends only on its seed and the
answers, so Rollouts need no pacing, and with `others="keep"` the other agents keep asking their own
model during a replay. The scored answer then lands after the latency the agent's backend declares (its
latency model is asked, as in the live run), so replaying a situation with the answer the model gave
reproduces the live run exactly.

What a sample holds is what the model got: the chat messages, the tool definitions offered to that agent
at that decision (`tools`, e.g. its own skill library and read_skill for progressive playbooks), and its
images (`images`, data URLs, with one {"type": "image"} part per image in the last user message, the
multimodal format of TRL), see murmind.dataset.
"""

from __future__ import annotations

import copy
import json
import os
import time as _time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from murmind import dataset
from murmind.agents import Decision
from murmind.inference import Ticket, count_tokens
from murmind.records import DecisionLog

__all__ = ["Rollouts", "Situation", "Situations", "Scorer", "Result", "advance", "to_verl"]


# ---- building and running ----------------------------------------------------------------------
class _Sim:
    def __init__(self, obj):
        if isinstance(obj, tuple):
            self.world, self.cognition = obj
        else:
            self.world, self.cognition = obj.world, obj.cognition
        self.obj = obj
        if self.cognition is None:
            raise ValueError("build() made a simulation without a cognition layer (no model agents)")
        self.n_controllers = len(self.cognition.controllers)
        self.groups = getattr(obj, "groups", {})

    def agents(self, agents, rng=None) -> np.ndarray:
        """Agent ids from ids, a group name, a count (random controlled agents) or callable(sim_obj) -> ids."""
        cog = self.cognition
        if agents is None:
            return cog.ids.copy()
        if isinstance(agents, str):
            return np.asarray(self.groups[agents], int)
        if isinstance(agents, (int, np.integer)):
            rng = rng or np.random.default_rng(0)
            return np.sort(rng.choice(cog.ids, min(int(agents), len(cog.ids)), replace=False))
        if callable(agents):
            return np.asarray(agents(self.obj), int)
        return np.asarray(agents, int)

    def use(self, ids, model=None, controller=None, version=None) -> None:
        if controller is not None:
            self.cognition.assign(ids, controller)
        elif model is not None:
            self.cognition.assign(ids, model=model, version=version)

    def fresh_log(self, images: str | None = None, image_dir: str | None = None) -> DecisionLog:
        """A new in-memory decision log; images and image_dir default to the build's log settings."""
        old = self.cognition.log
        images = images or getattr(old, "images", "count")
        if images == "files" and image_dir is None:
            image_dir = getattr(old, "image_dir", None)
        log = DecisionLog(None, images=images, image_dir=image_dir)
        log.bind(self.cognition)
        self.cognition.log = log
        return log

    @property
    def paced(self) -> bool:
        """Some backend maps server wall time to simulated time (it needs a run paced to wall time)."""
        return any(getattr(g, "timing", {}).get("mode") == "paced" for g in self.cognition._backends)

    def restore(self, snapshot: bytes) -> None:
        """Restore a snapshot of a run whose controllers may differ from this one's (e.g. a driver assigned
        while it ran): stand-ins fill their slots; every controlled agent is reassigned afterwards."""
        from murmind import checkpoint
        from murmind.inference import parse_json_decision

        cog = self.cognition
        meta, arrays = checkpoint.read(snapshot)
        st = next(v for v in meta["host"]["observers"].values() if isinstance(v, dict) and "n_controllers" in v)
        del cog.controllers[self.n_controllers:]  # controllers added by the last replay
        cog.controllers += [_StandIn(parse_json_decision) for _ in range(st["n_controllers"] - len(cog.controllers))]
        cog._backends = []  # forget the backends of the last replay
        cog._backends = cog._find_backends()
        idx = [g["index"] for g in st["gateways"] + st.get("fast", [])]
        cog._backends += [_StandIn(None) for _ in range(1 + max(idx, default=-1) - len(cog._backends))]
        self.world.restore((meta, arrays))
        cog._backends = []
        cog._backends = cog._find_backends()


class _StandIn:
    """Takes the place of a controller or backend of the recorded run while a snapshot is restored."""

    kind = "llm"
    gateway = None

    def __init__(self, parse):
        self.parse = parse


def _build(build, seed: int) -> _Sim:
    if not callable(build):  # a murmind.scenario.Scenario
        return _Sim(build.with_overrides({"seed": seed}).build(write=False))
    return _Sim(build(seed))


def advance(world, seconds: float, pace: bool = False, time_scale: float = 1.0, chunk: float = 0.05,
            until: Callable[[], bool] | None = None) -> None:
    """Step the world `seconds` of simulated time. pace: follow wall time (simulated seconds per wall
    second = time_scale), needed when model answers come from real servers. until: stop early when true."""
    hz = world.cfg.physics_hz
    k = max(1, int(round(chunk * hz)))
    end = world.tick + int(round(seconds * hz))
    t0, s0 = _time.perf_counter(), world.time
    while world.tick < end:
        world.step(min(k, end - world.tick))
        if pace or until is not None:
            world.sync()
        if pace:
            ahead = (world.time - s0) / time_scale - (_time.perf_counter() - t0)
            if ahead > 0:
                _time.sleep(ahead)
        if until is not None and until():
            break
    world.sync()


# ---- episode rollouts --------------------------------------------------------------------------
class Rollouts:
    """Whole episodes with a served model; returns one sample per model decision.

    agents: which agents the model drives (ids, a group name, a count or callable(run) -> ids; None
    keeps the build's assignment). model / version: a model name of the build's backend (e.g. a
    LoRA adapter, murmind.serve) for these agents; controller: a controller instead. reward(record,
    episode) -> float scores each decision record (murmind.dataset format: input, answer, error,
    outcomes of its skill calls); `episode` holds "seed", "metrics" (metrics(run) at the end, or the
    scenario's own) and "records". pace follows wall time, as real servers need; None paces only when
    a backend maps wall time to simulated time (not in fast mode, nor with the mock gateway). log_dir:
    also write each episode's decision log there (decisions_seed<k>.jsonl, the murmind.records format).
    images: what the records keep of request images ("count", "inline", "files"; default the build's
    log setting); with "files" and a log_dir the PNGs go to <log_dir>/images.

    A model switch declared in a scenario (`models`) applies to the agents not given here; `model` /
    `controller` hold for the agents given.
    """

    def __init__(self, build, seeds, agents=None, model: str | None = None, controller=None, version: str | None = None,
                 seconds: float = 60.0, reward: Callable[[dict, dict], float] | None = None,
                 metrics: Callable | None = None, pace: bool | None = None, time_scale: float = 1.0,
                 log_dir: str | None = None, images: str | None = None):
        self.build, self.seeds, self.agents = build, list(seeds), agents
        self.model, self.controller, self.version = model, controller, version
        self.seconds, self.pace, self.time_scale = seconds, pace, time_scale
        self.images = images
        self.reward = reward or (lambda rec, ep: dataset.default_score(rec))
        self.metrics = metrics
        self.log_dir = log_dir
        self.episodes: list[dict] = []

    def episode(self, seed: int) -> dict:
        sim = _build(self.build, seed)
        ids = sim.agents(self.agents)
        image_dir = os.path.join(self.log_dir, "images") if self.log_dir is not None else None
        log = sim.fresh_log(self.images, image_dir if (self.images or getattr(sim.cognition.log, "images", None)) == "files" else None)
        sim.use(ids, self.model, self.controller, self.version)  # the switch goes into the log
        pace = sim.paced if self.pace is None else self.pace
        t0 = _time.perf_counter()
        advance(sim.world, self.seconds, pace, self.time_scale)
        wall = _time.perf_counter() - t0
        cog = sim.cognition
        log.close()
        if self.metrics is not None:
            m = self.metrics(sim.obj)
        else:
            m = sim.obj.sample() if hasattr(sim.obj, "sample") else {}
        if self.log_dir is not None:
            os.makedirs(self.log_dir, exist_ok=True)
            dataset.write_jsonl(log.rows, os.path.join(self.log_dir, f"decisions_seed{seed}.jsonl"))
        keep = set(ids.tolist())
        recs = [r for r in dataset.join(log.rows) if int(r["agent"]) in keep]
        if log.images == "files":
            dataset.resolve_images(recs, os.path.dirname(os.path.abspath(log.image_dir)))
        ep = {"seed": seed, "metrics": m, "records": recs, "wall_s": round(wall, 2), "cognition": dict(cog.stats)}
        for g in cog._backends:
            if hasattr(g, "stats"):
                ep.setdefault("gateway", g.stats.summary())
        if hasattr(sim.obj, "close"):
            sim.obj.close()
        else:
            cog.close()
        return ep

    def run(self) -> list[dict]:
        out = []
        for s in self.seeds:
            ep = self.episode(s)
            self.episodes.append(ep)
            for r in ep["records"]:
                if not dataset.is_model(r):
                    continue
                out.append({"prompt": dataset.model_input(r), "completion": r["answer"], **dataset._inputs(r),
                            "logprobs": r.get("logprobs"), "reward": float(self.reward(r, ep)), "error": r.get("error"),
                            "seed": s, **{k: r.get(k) for k in ("agent", "t", "id", "model", "version", "adapter", "timing")}})
        return out


# ---- situations --------------------------------------------------------------------------------
@dataclass
class Situation:
    """A captured decision point: what `agent` was given at `time` (seed, snapshot), and its waking event."""

    id: int
    seed: int
    snapshot: int  # index into Situations.snapshots
    agent: int
    time: float
    prompt: list[dict]  # chat messages, exactly as sent to the model (one {"type": "image"} part per image)
    event: dict = field(default_factory=dict)
    group: list[int] = field(default_factory=list)  # agents captured from the same snapshot (held during replays)
    tools: list[dict] | None = None  # tool definitions the request carried (the tools offered to this agent then)
    schema: dict | None = None  # JSON schema for constrained decoding the request carried
    images: list[str] | None = None  # the request's images as data URLs, in order


class _Script:
    """A backend for replays: the first request of an agent listed in `answers` gets that answer
    after `delay` simulated seconds (None: the latency `timers[agent]`, a latency model, declares, else 0);
    every other request is kept and never answered."""

    name = "script"

    def __init__(self, answers: dict[int, str] | None = None, delay: float | None = 0.0, model: str | None = None,
                 timers: dict | None = None):
        self.answers = answers or {}
        self.delay = delay
        self.model = model
        self.timers = timers or {}
        self.requests: dict[int, object] = {}
        self.delays: dict[int, float] = {}
        self.out: list[Ticket] = []

    def submit(self, request) -> Ticket:
        t = Ticket(request)
        a = request.agent_id
        if a not in self.requests:
            self.requests[a] = request
            if a in self.answers:
                t.text = self.answers[a]
                t.output_tokens = count_tokens(t.text)
                lat = self.timers.get(a)
                if self.delay is not None or lat is None:
                    delay = self.delay or 0.0
                else:  # as the agent's backend in fast mode would declare it
                    delay = float(lat(request, t.output_tokens, lat.bound(request)))
                t.finish_time = request.submit_time + delay
                t.latency = delay
                self.delays[a] = delay
                self.out.append(t)
        return t

    def poll(self, now: float) -> list[Ticket]:
        ready = [t for t in self.out if t.finish_time <= now]
        self.out = [t for t in self.out if t.finish_time > now]
        for t in ready:
            t.done = True
        return ready

    def drain(self, now: float) -> list[Ticket]:
        ready, self.out = self.out, []
        for t in ready:
            t.done, t.finish_time = True, now
        return ready

    @property
    def busy(self) -> int:
        return len(self.out)

    def cancel(self, ticket) -> None:
        self.out = [t for t in self.out if t is not ticket]

    def close(self) -> None:
        pass


class _Replay:
    """The controller of the captured agents during a replay: their own controller, asking the script
    backend; later wakes go to `then` (a controller that answers at once, or the agent's own with
    others="keep") or keep the current skill."""

    kind = "llm"

    def __init__(self, base, script: _Script, then=None):
        self.base = copy.copy(base)
        self.base.gateway, self.base._variants = script, {}
        self.gateway = script
        self.parse = getattr(base, "parse", None)
        self.then = then
        self.asked: set = set()

    @property
    def info(self) -> dict:
        return self.base.info

    def on_event(self, a, ev, obs):
        if a in self.asked:
            return self.then.on_event(a, ev, obs) if self.then is not None else Decision([])
        self.asked.add(a)
        return self.base.on_event(a, ev, obs)


def _messages(ctrl, request) -> list[dict]:
    """The chat messages a request becomes at its backend (a system text the backend adds included), with one
    {"type": "image"} part per image after the text of the last user message."""
    gw = getattr(ctrl, "gateway", None)
    if hasattr(gw, "messages"):
        msgs = gw.messages(_without_images(request) if request.images else request)
    else:
        msgs = list(request.messages) if request.messages is not None else [{"role": "user", "content": request.prompt}]
        system = getattr(gw, "system", None)
        if system and not any(m.get("role") == "system" for m in msgs):
            msgs.insert(0, {"role": "system", "content": system})
    if request.images:
        k = max(i for i, m in enumerate(msgs) if m.get("role") == "user")
        text = msgs[k]["content"]
        parts = [{"type": "text", "text": text}] if isinstance(text, str) else list(text)
        msgs[k] = {**msgs[k], "content": parts + [{"type": "image"} for _ in request.images]}
    return msgs


def _without_images(request):
    r = copy.copy(request)
    r.images = None
    return r


def _inputs(ctrl, request) -> dict:
    """What a request held besides its messages: tools, schema and images (as data URLs)."""
    from murmind.inference import image_url

    return {"tools": request.tools or None, "schema": request.schema,
            "images": [image_url(im) for im in request.images] if request.images else None}


def _plain(x):
    return json.loads(json.dumps(x, default=float))


def _timer(ctrl):
    """The latency model of a controller's backend in fast mode, or None."""
    return getattr(getattr(ctrl, "gateway", None), "latency", None)


class _Replayer:
    """One replay world per seed; restores a snapshot and sets up the captured agents. others="keep": the
    other agents keep their controllers, and the captured agents' later wakes go to their own."""

    def __init__(self, build, others=None, delay: float | None = 0.0, drive: dict | None = None):
        self.build, self.others, self.delay = build, others, delay
        self.drive = drive  # {"agents", "model", "version"}: the model the captured run drove its agents with
        self.sims: dict[int, _Sim] = {}
        self.base: dict[int, dict[int, object]] = {}  # seed -> agent -> its controller as built

    def sim(self, seed: int) -> _Sim:
        if seed not in self.sims:
            s = _build(self.build, seed)
            self.sims[seed] = s
            cog = s.cognition
            self.base[seed] = {int(a): cog.controllers[cog.ctrl[a]] for a in cog.ids}
            if self.drive is not None:  # the same model variants as the captured run, at the same controller slots
                s.use(s.agents(self.drive["agents"]), self.drive["model"], None, self.drive.get("version"))
                s.n_controllers = len(cog.controllers)
        return self.sims[seed]

    def start(self, seed: int, snapshot: bytes, group: list[int], answers: dict[int, str]) -> tuple[_Sim, _Script]:
        sim = self.sim(seed)
        sim.restore(snapshot)
        cog = sim.cognition
        group = [a for a in group if cog.ctrl[a] >= 0]
        keep = isinstance(self.others, str) and self.others == "keep"
        own = {a: cog.controllers[cog.ctrl[a]] for a in group}  # as restored (e.g. switched to an adapter) ...
        own = {a: c if not isinstance(c, _StandIn) else self.base[seed][a] for a, c in own.items()}  # ... or as built
        script = _Script(answers, self.delay, timers={a: _timer(own[a]) for a in answers if a in own})
        rest = np.setdiff1d(cog.ids, group)
        if len(rest) and not keep:
            cog.assign(rest, self.others)
        by_ctrl: dict[int, list] = {}
        for a in group:
            by_ctrl.setdefault(id(own[a]), []).append(a)
        for ids in by_ctrl.values():
            c = own[ids[0]]  # keep: an answer in flight lands as in the live run, the next wake is the situation
            cog.assign(ids, _Replay(c, script, c if keep else self.others), pending="land" if keep else "drop")
        sim.fresh_log()
        return sim, script


class Situations:
    """Decision points captured from runs, with the checkpoints to replay them (see the module doc)."""

    def __init__(self, situations: list[Situation] | None = None, snapshots: list[bytes] | None = None,
                 drive: dict | None = None):
        self.items = situations or []
        self.snapshots = snapshots or []
        self.by_id = {s.id: s for s in self.items}
        self.drive = drive  # the model collect drove its agents with (replays set up the same)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> Situation:
        return self.by_id[i]

    @classmethod
    def collect(cls, build, seeds, times, agents=8, model: str | None = None, controller=None, version: str | None = None,
                drive=None, others=None, wait: float = 30.0, pace: bool = False, time_scale: float = 1.0,
                rng_seed: int = 0) -> Situations:
        """Run each seed and capture situations at the given simulated times.

        The run is driven by the build's controllers (or `model` / `controller` for the agents in
        `drive`, ids, a group name or callable). At each time, a snapshot is taken (answers still in
        flight at real servers are dropped in it) and `agents` agents (ids, group name, count of
        random controlled agents, or callable(run) -> ids) are captured: the snapshot is replayed
        until each of them wakes (at most `wait` seconds), and the model input it gets is kept.
        """
        rng = np.random.default_rng(rng_seed)
        sit = cls()
        if model is not None and controller is None:
            sit.drive = {"agents": drive, "model": model, "version": version}
        rep = _Replayer(build, others, drive=sit.drive)
        for seed in seeds:
            live = _build(build, seed)
            live.use(live.agents(drive), model, controller, version)
            for t in sorted(times):
                advance(live.world, max(0.0, t - live.world.time), pace, time_scale)
                snap = live.world.snapshot(in_flight="drop")
                group = [int(a) for a in live.agents(agents, rng)]
                sit.snapshots.append(snap)
                sim, script = rep.start(seed, snap, group, {})
                advance(sim.world, wait, until=lambda: all(a in script.requests for a in group))
                for a in group:
                    r = script.requests.get(a)
                    if r is None:
                        continue
                    ev = sim.cognition.pending[a][1].to_dict() if a in sim.cognition.pending else {}
                    s = Situation(len(sit.items), int(seed), len(sit.snapshots) - 1, a, float(r.submit_time),
                                  _messages(rep.base[seed][a], r), ev, group, **_inputs(rep.base[seed][a], r))
                    sit.items.append(s)
                    sit.by_id[s.id] = s
            if hasattr(live.obj, "close"):
                live.obj.close()
            else:
                live.cognition.close()
        return sit

    def dataset(self, extra: Callable[[Situation], dict] | None = None) -> list[dict]:
        """Prompt rows for RL trainers: {"prompt": messages, "situation": id} (TRL GRPOTrainer format), with
        "tools" and "images" when the situation has them."""
        return [{"prompt": s.prompt, "situation": s.id, **({"tools": s.tools} if s.tools else {}),
                 **({"images": s.images} if s.images else {}), **(extra(s) if extra else {})} for s in self.items]

    def save(self, path: str) -> None:
        os.makedirs(os.path.join(path, "snapshots"), exist_ok=True)
        with open(os.path.join(path, "situations.jsonl"), "w") as f:
            for s in self.items:
                f.write(json.dumps(s.__dict__) + "\n")
        for k, b in enumerate(self.snapshots):
            with open(os.path.join(path, "snapshots", f"{k}.mckpt"), "wb") as f:
                f.write(b)
        if self.drive is not None:
            d = dict(self.drive)
            if isinstance(d["agents"], np.ndarray):
                d["agents"] = d["agents"].tolist()
            with open(os.path.join(path, "drive.json"), "w") as f:
                json.dump(d, f)  # agents given as a callable cannot be saved

    @classmethod
    def load(cls, path: str) -> Situations:
        with open(os.path.join(path, "situations.jsonl")) as f:
            items = [Situation(**json.loads(line)) for line in f]
        snaps, k = [], 0
        while os.path.exists(p := os.path.join(path, "snapshots", f"{k}.mckpt")):
            with open(p, "rb") as f:
                snaps.append(f.read())
            k += 1
        drive = None
        if os.path.exists(p := os.path.join(path, "drive.json")):
            with open(p) as f:
                drive = json.load(f)
        return cls(items, snaps, drive)


def to_verl(rows: list[dict], data_source: str = "murmind") -> list[dict]:
    """Situations.dataset() rows in verl's RL data format (the situation id is the ground truth)."""
    return [{"data_source": data_source, "prompt": r["prompt"], "ability": "swarm",
             "reward_model": {"style": "rule", "ground_truth": str(r["situation"])},
             "extra_info": {k: v for k, v in r.items() if k != "prompt"}} for r in rows]


# ---- scoring -----------------------------------------------------------------------------------
@dataclass
class Result:
    """What a reward function gets for one completion.

    record: the agent's decision on the completion (murmind.dataset format: answer, error, decision,
    outcomes of its skill calls); None if the agent did not wake. records: all its decision records
    in the horizon. run: the simulation at the end of the horizon (world, cognition; anything may be
    used for the reward). start: the agents' positions when the agent woke. matched: the replayed
    model input equals the captured one.
    """

    situation: Situation
    completion: str
    record: dict | None
    records: list[dict]
    run: object
    start: np.ndarray | None
    matched: bool


class Scorer:
    """Rewards for completions in captured situations, by simulating them (see the module doc).

    reward(result) -> float (default: murmind.dataset.default_score of the decision, -1 if the agent
    never woke). horizon: simulated seconds after the answer lands. delay: simulated seconds from the
    wake to the answer (the model's latency); None: what the agent's backend declares in fast mode
    (its latency model), else 0. others: a controller that answers at once (e.g. rules) for the other
    model agents and for later wakes of the scored agent; None keeps their skills; "keep" leaves every
    other agent on its own controller and sends the scored agent's later wakes to its own controller
    (exact replays with backends in fast mode or the mock gateway).
    """

    def __init__(self, build, situations: Situations, reward: Callable[[Result], float] | None = None,
                 horizon: float = 10.0, delay: float | None = None, others=None, wait: float = 30.0):
        self.situations = situations
        self.reward = reward or (lambda r: dataset.default_score(r.record) if r.record is not None else -1.0)
        self.horizon, self.wait = horizon, wait
        self.replayer = _Replayer(build, others, delay, situations.drive)
        self.stats = {"scored": 0, "mismatched": 0, "sim_s": 0.0}

    def simulate(self, situation: int | Situation, completion: str) -> Result:
        s = situation if isinstance(situation, Situation) else self.situations[int(situation)]
        t0 = _time.perf_counter()
        keep = isinstance(self.replayer.others, str) and self.replayer.others == "keep"
        group = [s.agent] if keep else s.group
        sim, script = self.replayer.start(s.seed, self.situations.snapshots[s.snapshot], group, {s.agent: completion})
        w = sim.world
        advance(w, self.wait, until=lambda: s.agent in script.requests)
        r = script.requests.get(s.agent)
        start = w.pos.numpy()[:, :2].copy() if r is not None else None
        ctrl = self.replayer.base[s.seed][s.agent]
        matched = r is not None and _messages(ctrl, r) == s.prompt and \
            _plain(_inputs(ctrl, r)) == _plain({"tools": s.tools, "schema": s.schema, "images": s.images})
        if r is not None:
            advance(w, self.horizon + script.delays.get(s.agent, 0.0))
        sim.cognition.log.close()
        recs = [x for x in dataset.join(sim.cognition.log.rows) if x["agent"] == s.agent]
        self.stats["scored"] += 1
        self.stats["mismatched"] += int(not matched)
        self.stats["sim_s"] += _time.perf_counter() - t0
        rec = None
        if r is not None:  # the decision on the completion (an earlier answer in flight may land first with "keep")
            rec = next((x for x in recs if x["t"] >= round(r.submit_time, 3) and x.get("answer") == completion), None)
        return Result(s, completion, rec, recs, sim.obj, start, matched)

    def score(self, situations, completions) -> list[float]:
        return [float(self.reward(self.simulate(s, c))) for s, c in zip(situations, completions)]

    def reward_func(self, name: str = "murmind") -> Callable:
        """A reward function for TRL (GRPOTrainer reward_funcs): needs the dataset column "situation"."""

        def fn(prompts=None, completions=None, situation=None, **kwargs) -> list[float]:
            texts = [c[-1]["content"] if isinstance(c, list) else c for c in completions]
            return self.score(situation, texts)

        fn.__name__ = name
        return fn
