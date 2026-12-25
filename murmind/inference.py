"""Inference gateway: batches model requests from many agents and returns their answers later.

The gateway sits between the cognitive layer and a model server. Requests from agents that wake
up around the same time are merged into batches; each answer arrives after a latency that
depends on the batch, the prompt length and the answer length. Physics never waits for it in
asynchronous mode: the latency is mapped to simulated time and the decision lands late, as it
would on a real robot.

MockBackend stands in for a model server (for example vLLM serving an 8B model). It does not
run a model: a Python function writes the answer, and a cost model of a GPU server decides how
long the answer takes. This is enough to test scheduling, batching and back-pressure at scale
before any GPU is spent on inference.

Every backend has the same interface (see murmind.models.ModelBackend): `submit(request) -> Ticket`,
`poll(now) -> answered tickets`, `drain(now)`, `busy` and `close()`. Built in: Gateway (the mock
server above), RemoteGateway (OpenAI-compatible HTTP servers) and FunctionBackend (any blocking
Python call, e.g. a local Transformers model or another vendor's SDK).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from murmind import registry
from murmind.agents import Decision, Event, Observation


def count_tokens(text: str) -> int:
    """Rough token count (about 4 characters per token for English and JSON)."""
    return max(1, len(text) // 4)


@dataclass
class Request:
    agent_id: int
    prompt: str
    max_tokens: int
    submit_time: float  # simulated seconds
    prompt_tokens: int = 0
    model: str | None = None  # which model answers; None means the gateway's default
    messages: list[dict] | None = None  # chat input; when given, `prompt` is only used to count tokens
    images: list | None = None  # for VLM / VLA requests: URLs, data URLs or encoded image bytes
    schema: dict | None = None  # JSON schema for constrained decoding of this request
    tools: list[dict] | None = None  # tool definitions (OpenAI format) for tool-call answers

    def __post_init__(self):
        self.prompt_tokens = self.prompt_tokens or count_tokens(self.prompt)


class Ticket:
    """One request in flight. `done` turns true once the answer has arrived."""

    def __init__(self, request: Request):
        self.request = request
        self.done = False
        self.text: str | None = None
        self.output_tokens = 0
        self.latency = 0.0  # server-side seconds from submission to answer
        self.finish_time = np.inf  # simulated time at which the answer is available
        self.source: dict | None = None  # which controller, model and backend asked (for decision records)
        self.logprobs: list | None = None  # per output token, if the backend returned them
        self.cached_tokens: int | None = None  # prompt tokens the server found in its prefix cache, if it says


@dataclass
class ServerModel:
    """Cost model of one model replica with continuous batching.

    Defaults are rough figures for an 8B model in bf16 on one H100 (to be replaced by measurements):
    prefill about 20k tokens/s, one decode step about 12 ms plus 0.15 ms per sequence in the batch.
    """

    replicas: int = 1
    max_batch: int = 128
    prefill_tokens_per_s: float = 20_000.0
    decode_step_s: float = 0.012
    decode_step_per_seq_s: float = 0.00015

    def batch_times(self, prompt_tokens: np.ndarray, output_tokens: np.ndarray) -> np.ndarray:
        """Seconds until each sequence of one batch is finished (prefill first, then decode)."""
        b = len(prompt_tokens)
        prefill = prompt_tokens.sum() / self.prefill_tokens_per_s
        step = self.decode_step_s + self.decode_step_per_seq_s * b
        return prefill + output_tokens * step


class MockBackend:
    """A model server that is not a model: `respond(prompt) -> text`, timed by a ServerModel."""

    def __init__(self, respond: Callable[[str], str], server: ServerModel | None = None):
        self.respond = respond
        self.server = server or ServerModel()

    def run_batch(self, requests: list[Request]) -> tuple[list[str], np.ndarray, np.ndarray]:
        texts = [self.respond(r.prompt) for r in requests]
        out_tok = np.array([min(count_tokens(t), r.max_tokens) for t, r in zip(texts, requests)], float)
        dur = self.server.batch_times(np.array([r.prompt_tokens for r in requests], float), out_tok)
        return texts, out_tok, dur


@dataclass
class GatewayStats:
    requests: int = 0
    answered: int = 0
    batches: int = 0
    prompt_tokens: int = 0
    output_tokens: int = 0
    batch_sizes: list = field(default_factory=list)
    latencies: list = field(default_factory=list)
    max_queue: int = 0
    stall: float = 0.0  # synchronous mode: server seconds the simulation waited
    late: int = 0  # remote server: answers that arrived after the simulation had passed their landing time
    http_errors: int = 0
    cached_tokens: int | None = None  # prompt tokens served from the prefix cache (servers that report them)

    def summary(self) -> dict:
        lat = np.array(self.latencies) if self.latencies else np.zeros(1)
        bs = np.array(self.batch_sizes) if self.batch_sizes else np.zeros(1)
        return {"requests": self.requests, "answered": self.answered, "batches": self.batches,
                "mean_batch": round(float(bs.mean()), 1), "max_batch": int(bs.max()),
                "latency_p50": round(float(np.percentile(lat, 50)), 3), "latency_p95": round(float(np.percentile(lat, 95)), 3),
                "latency_max": round(float(lat.max()), 3), "max_queue": self.max_queue,
                "prompt_tokens": self.prompt_tokens, "output_tokens": self.output_tokens, "stall_s": round(self.stall, 2),
                "late": self.late, "http_errors": self.http_errors,
                **({"cached_tokens": self.cached_tokens} if self.cached_tokens is not None else {})}


class Gateway:
    """Queues requests, forms batches when a replica is free, and releases answers on time.

    Server time and simulated time are linked by `time_scale` (simulated seconds per server
    second): 1.0 means the simulation runs at real-time speed relative to the model server.
    """

    name = "mock"

    def __init__(self, backend: MockBackend, time_scale: float = 1.0, model: str = "mock"):
        self.backend = backend
        self.model = model  # label in decision records
        self.time_scale = time_scale
        self.queue: list[Ticket] = []
        self.in_flight: list[Ticket] = []
        self.free_at = np.zeros(backend.server.replicas)  # simulated time each replica becomes free
        self.stats = GatewayStats()

    def submit(self, request: Request) -> Ticket:
        t = Ticket(request)
        self.queue.append(t)
        self.stats.requests += 1
        self.stats.prompt_tokens += request.prompt_tokens
        self.stats.max_queue = max(self.stats.max_queue, len(self.queue))
        return t

    def _dispatch(self, now: float) -> None:
        """Start batches on every replica that is free by `now`."""
        mb = self.backend.server.max_batch
        while self.queue:
            r = int(np.argmin(self.free_at))
            start = max(self.free_at[r], min(t.request.submit_time for t in self.queue[:mb]))
            if start > now:
                break
            batch = [t for t in self.queue if t.request.submit_time <= start][:mb]
            ids = {id(t) for t in batch}
            self.queue = [t for t in self.queue if id(t) not in ids]
            texts, out_tok, dur = self.backend.run_batch([t.request for t in batch])
            for t, text, o, d in zip(batch, texts, out_tok, dur):
                t.text, t.output_tokens = text, int(o)
                t.finish_time = start + d * self.time_scale
                t.latency = (t.finish_time - t.request.submit_time) / self.time_scale
                self.in_flight.append(t)
            self.free_at[r] = start + dur.max() * self.time_scale
            self.stats.batches += 1
            self.stats.batch_sizes.append(len(batch))

    def poll(self, now: float) -> list[Ticket]:
        """Advance the server to simulated time `now`; return the answers that arrived."""
        self._dispatch(now)
        ready = [t for t in self.in_flight if t.finish_time <= now]
        if ready:
            self.in_flight = [t for t in self.in_flight if t.finish_time > now]
            for t in ready:
                t.done = True
                self.stats.answered += 1
                self.stats.output_tokens += t.output_tokens
                self.stats.latencies.append(t.latency)
        return ready

    def drain(self, now: float) -> list[Ticket]:
        """Synchronous mode: the simulation pauses until every queued request is answered.

        Server time spent waiting is added to `stats.stall` and does not advance simulated time.
        """
        self._dispatch(np.inf)
        ready, self.in_flight = self.in_flight, []
        if ready:
            self.stats.stall += max(0.0, max(t.finish_time for t in ready) - now) / self.time_scale
        for t in ready:
            t.done = True
            t.finish_time = now
            self.stats.answered += 1
            self.stats.output_tokens += t.output_tokens
            self.stats.latencies.append(t.latency)
        self.free_at[:] = now
        return ready

    @property
    def busy(self) -> int:
        return len(self.queue) + len(self.in_flight)

    def cancel(self, ticket: Ticket) -> None:
        """Forget a request that no batch has picked up yet (answers already in flight still arrive)."""
        self.queue = [t for t in self.queue if t is not ticket]

    def close(self) -> None:
        pass


class PendingDecision:
    """What a model controller hands back: the decision once the gateway has the answer."""

    def __init__(self, ticket: Ticket, parse: Callable[[str], Decision]):
        self.ticket = ticket
        self.parse = parse

    @property
    def done(self) -> bool:
        return self.ticket.done

    def result(self) -> Decision:
        return self.parse(self.ticket.text or "")


def parse_json_decision(text: str) -> Decision:
    """Parse a model answer: a JSON object with skill_calls / messages / memory (or one call)."""
    s = text.strip()
    if s.startswith("```"):
        s = s.strip("`")
        s = s[s.find("{"):]
    i, j = s.find("{"), s.rfind("}")
    if i < 0 or j < i:
        raise ValueError("answer is not a JSON object")
    try:
        d = json.loads(s[i: j + 1])
    except json.JSONDecodeError as e:
        raise ValueError(f"answer is not valid JSON: {e.msg}") from None
    if not isinstance(d, dict):
        raise ValueError("answer is not a JSON object")
    return Decision.from_dict(d)


class ModelController:
    """A controller backed by a model behind a backend (see murmind.models for the three parts).

    `render(agent_id, event, obs)` is the observation formatter: it returns the prompt text, a list
    of chat messages, or an object with `text` / `messages` / `images` (murmind.models.ModelInput).
    `parse(text) -> Decision` is the decision parser; if it has a `schema` or `tools` attribute,
    requests carry it for constrained decoding or tool calls. The same controller works with every
    backend. `model` picks one of the models a backend serves; `version` and `name` only label the
    decision records. `route(agent_id) -> model name or None` picks the model per request, e.g. the
    adapter bound to the agent's own skill library (murmind.skilllearn.adapters.LibraryAdapters); None,
    or a model the backend does not serve, falls back to `model`.
    """

    kind = "llm"

    def __init__(self, gateway, render: Callable[[int, Event, Observation], object], max_tokens: int = 128,
                 parse: Callable[[str], Decision] = parse_json_decision, model: str | None = None,
                 version: str | None = None, name: str | None = None, kind: str | None = None,
                 route: Callable[[int], str | None] | None = None):
        self.gateway = gateway
        self.route = route
        self.render = render
        self.max_tokens = max_tokens
        self.parse = parse
        self.model = model  # with a RemoteGateway that serves several models, the one this controller uses
        self.version = version
        self.name = name
        if kind is not None:
            self.kind = kind
        self._variants: dict = {}

    @property
    def info(self) -> dict:
        """Labels for decision records: controller, kind, model, version, backend (and adapter, base for a LoRA adapter)."""
        model = self.model or getattr(self.gateway, "model", None)
        info = {"controller": self.name or self.kind, "kind": self.kind, "model": model, "version": self.version,
                "backend": getattr(self.gateway, "name", type(self.gateway).__name__)}
        if getattr(self.gateway, "latency", None) is not None:  # fast mode: answers land after a declared latency
            info["timing"] = self.gateway.timing
        describe = getattr(self.gateway, "describe_model", None)
        return {**info, **describe(model)} if describe is not None else info

    def with_model(self, model: str, version: str | None = None) -> "ModelController":
        """The same controller asking another model (one copy per model, reused)."""
        import copy

        key = (model, version)
        if key not in self._variants:
            c = copy.copy(self)
            c.model, c.version, c._variants = model, version, {}
            self._variants[key] = c
        return self._variants[key]

    def _routed(self, agent_id: int) -> str | None:
        """The model of this agent's request: the route's choice if the backend serves it, else `model`."""
        m = self.route(agent_id)
        if m is None or m == self.model:
            return self.model
        servers = getattr(self.gateway, "servers", None)
        return m if not isinstance(servers, dict) or m in servers else self.model

    def on_event(self, agent_id: int, event: Event, obs: Observation) -> PendingDecision:
        if self.route is None:
            return self._ask(agent_id, event, obs)
        model = self._routed(agent_id)
        c = self
        if model != self.model:
            key = ("route", model, self.version)
            if key not in self._variants:  # the same controller asking the routed model
                import copy

                c = copy.copy(self)
                c.model, c._variants, c.route = model, {}, None
                self._variants[key] = c
            c = self._variants[key]
        pd = c._ask(agent_id, event, obs)
        version = getattr(self.route, "version", None)
        if callable(version):  # the agent's library version, for the decision records
            pd.ticket.source = {**pd.ticket.source, "library": version(agent_id)}
        return pd

    def _ask(self, agent_id: int, event: Event, obs: Observation) -> PendingDecision:
        inp = self.render(agent_id, event, obs)
        if isinstance(inp, str):
            request = Request(agent_id, inp, self.max_tokens, submit_time=event.time, model=self.model)
        else:
            messages = inp if isinstance(inp, list) else getattr(inp, "messages", None)
            text = getattr(inp, "text", None)
            if text is None:
                text = "\n".join(str(m.get("content", "")) for m in messages or [])
            request = Request(agent_id, text, self.max_tokens, submit_time=event.time, model=self.model,
                              messages=messages, images=getattr(inp, "images", None))
        parse = self.parse
        readable = [p["name"] for p in getattr(obs, "playbooks", None) or [] if "instructions" not in p]
        shareable = getattr(obs, "shareable", None)
        if shareable and hasattr(parse, "restrict"):  # skill transfer: share_skill over the agent's own skills
            parse = parse.restrict(getattr(obs, "skills", None), readable=readable or None, shareable=shareable)
        elif readable and hasattr(parse, "restrict"):  # progressive playbooks: read_skill over those not shown in full
            parse = parse.restrict(getattr(obs, "skills", None), readable=readable)
        elif getattr(obs, "skills", None) is not None and hasattr(parse, "restrict"):
            parse = parse.restrict(obs.skills)  # only the skills offered for this decision
        request.schema = getattr(parse, "schema", None)
        request.tools = getattr(parse, "tools", None)
        ticket = self.gateway.submit(request)
        ticket.source = self.info
        return PendingDecision(ticket, self.parse)


def default_prompt(agent_id: int, event: Event, obs: Observation, system: str = "", stable_first: bool = True) -> str:
    """A compact JSON prompt, the parts that change least first so that a server's prefix cache reuses them: system
    text, the offered playbooks, the offered skills (the agent's library), then the waking event, the local
    observation and the text of playbooks the agent asked to read. stable_first=False keeps the offered skills inside
    the observation."""
    d = {"system": system}
    if getattr(obs, "playbooks", None):
        d["playbooks"] = obs.playbooks
    o = obs.to_dict()
    if stable_first and "skills" in o:
        d["skills"] = o.pop("skills")
    d.update(event=event.to_dict(), observation=o)
    if getattr(obs, "playbook_text", None):
        d["playbook_text"] = obs.playbook_text
    return json.dumps(d, separators=(",", ":"))


@dataclass
class ServerStats:
    url: str
    model: str
    inflight: int = 0
    requests: int = 0
    errors: int = 0
    down_until: float = 0.0  # after an error the server gets no new requests for a few seconds
    latencies: list = field(default_factory=list)

    def summary(self) -> dict:
        lat = np.array(self.latencies) if self.latencies else np.zeros(1)
        return {"url": self.url, "model": self.model, "requests": self.requests, "errors": self.errors,
                "latency_p50": round(float(np.percentile(lat, 50)), 3), "latency_p95": round(float(np.percentile(lat, 95)), 3)}


@dataclass
class Completion:
    """One answer from a blocking backend call. Token counts are estimated when not given."""

    text: str
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    logprobs: list | None = None  # log probability of each output token
    cached_tokens: int | None = None  # prompt tokens found in the server's prefix cache


class FixedLatency:
    """Every answer takes `seconds` of simulated time."""

    def __init__(self, seconds: float = 1.0):
        if seconds <= 0:
            raise ValueError("a latency must be positive")
        self.seconds = float(seconds)

    def bound(self, request: Request) -> float:
        """Least simulated latency of this request, known at submission (called once per request, in order)."""
        return self.seconds

    def __call__(self, request: Request, output_tokens: int, bound: float) -> float:
        """Simulated latency of the answer, once it is known (at least `bound`)."""
        return self.seconds

    def describe(self) -> dict:
        return {"kind": "fixed", "seconds": self.seconds}


class RecordedLatency:
    """Latencies drawn from recorded ones (e.g. the "latency" of an earlier decision log), one per request in
    submission order, from a generator seeded with `seed`; `scale` multiplies them."""

    def __init__(self, samples, seed: int = 0, scale: float = 1.0, source: str | None = None):
        self.samples = np.asarray([float(x) for x in samples if float(x) > 0], float)
        if not len(self.samples):
            raise ValueError("no positive latencies to draw from")
        self.seed, self.scale, self.source = seed, float(scale), source
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def from_log(path: str, seed: int = 0, scale: float = 1.0) -> "RecordedLatency":
        """The latencies of the decisions in a DecisionLog file."""
        lat = []
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                if r.get("type") is None and r.get("latency"):
                    lat.append(r["latency"])
        return RecordedLatency(lat, seed, scale, source=str(path))

    def bound(self, request: Request) -> float:
        return float(self.samples[self.rng.integers(len(self.samples))]) * self.scale

    def __call__(self, request: Request, output_tokens: int, bound: float) -> float:
        return bound

    def state_dict(self) -> dict:  # for checkpoints (murmind.checkpoint)
        return {"rng": self.rng.bit_generator.state}

    def load_state_dict(self, d: dict) -> None:
        self.rng.bit_generator.state = d["rng"]

    def describe(self) -> dict:
        return {"kind": "recorded", "samples": len(self.samples), "median": round(float(np.median(self.samples)), 4),
                "scale": self.scale, "seed": self.seed, "source": self.source}


class TokenLatency:
    """`base` + `per_token` x output tokens of simulated time (the answer's length decides; known on arrival)."""

    def __init__(self, base: float = 0.3, per_token: float = 0.02):
        if base <= 0:
            raise ValueError("base must be positive")
        self.base, self.per_token = float(base), float(per_token)

    def bound(self, request: Request) -> float:
        return self.base

    def __call__(self, request: Request, output_tokens: int, bound: float) -> float:
        return self.base + self.per_token * max(int(output_tokens), 0)

    def describe(self) -> dict:
        return {"kind": "tokens", "base": self.base, "per_token": self.per_token}


LATENCY_MODELS = {"fixed": FixedLatency, "recorded": RecordedLatency, "tokens": TokenLatency}


def latency_model(spec: str | None, seed: int = 0):
    """A latency model from a short text: "fixed:2", "tokens:0.3,0.02", "recorded:<decision log>[,scale]";
    None or "paced" gives None (answers take the time they take, the simulation runs paced)."""
    if spec in (None, "", "paced"):
        return None
    kind, _, arg = spec.partition(":")
    if kind == "fixed":
        return FixedLatency(float(arg or 1.0))
    if kind == "tokens":
        a = [float(x) for x in arg.split(",") if x] or [0.3, 0.02]
        return TokenLatency(*a)
    if kind == "recorded":
        path, _, scale = arg.partition(",")
        return RecordedLatency.from_log(path, seed, float(scale or 1.0))
    raise ValueError(f"unknown latency model {spec!r}; use fixed:<s>, tokens:<base>,<per token> or recorded:<log>")


class ThreadedBackend:
    """Base for backends that answer one request per blocking call: HTTP APIs, SDKs, local models.

    Subclasses implement `complete(request) -> Completion | str`. Calls run in a thread pool; an
    answer that took L seconds of wall time lands at submit_time + L * time_scale in simulated
    time. Run the simulation paced to wall time so that this mapping holds; if the simulation
    runs ahead, answers land late and `stats.late` counts it. A call that raises counts as an
    error and its answer is empty (the agent gets an invalid decision and is asked again).

    Fast mode (`latency`, a latency model such as FixedLatency, RecordedLatency or TokenLatency):
    the simulation is not paced to wall time. An answer lands at submit_time + the latency the
    model declares (in simulated seconds), and `poll(now)` waits for every answer that may be due
    by `now` before it returns, so the simulation never runs ahead of an outstanding answer. A
    run then depends only on its seed and the answers (temperature 0), not on the server's speed.
    `ticket.latency` is the declared latency in simulated seconds; `stats.stall` is the wall time
    spent waiting.
    """

    name = "threaded"

    def __init__(self, max_concurrency: int = 8, time_scale: float = 1.0, model: str | None = None, latency=None):
        import threading
        from concurrent.futures import ThreadPoolExecutor

        self.model = model
        self.time_scale = time_scale
        self.latency = latency
        self.pool = ThreadPoolExecutor(max_workers=max_concurrency)
        self.lock = threading.Lock()
        self.arrived: list[Ticket] = []  # answered, not yet landed in the simulation
        self.waiting: list[Ticket] = []
        self.futures = []
        self.stats = GatewayStats()

    @property
    def timing(self) -> dict:
        """How answers map to simulated time, for records: paced to wall time, or fast with a latency model."""
        if self.latency is None:
            return {"mode": "paced", "time_scale": self.time_scale}
        return {"mode": "fast", "latency": self.latency.describe()}

    def complete(self, request: Request) -> Completion | str:
        raise NotImplementedError

    def _call(self, t: Ticket) -> None:
        import time

        t.text = ""
        try:
            c = self.complete(t.request)
            c = Completion(c) if isinstance(c, str) else c
            t.text = c.text or ""
            t.output_tokens = int(c.output_tokens if c.output_tokens is not None else count_tokens(t.text))
            if c.prompt_tokens is not None:
                t.request.prompt_tokens = int(c.prompt_tokens)
            t.logprobs = c.logprobs
            t.cached_tokens = c.cached_tokens
        except Exception:
            with self.lock:
                self.stats.http_errors += 1
        t.latency = time.perf_counter() - t.wall_submit  # includes waiting for a free worker
        if self.latency is not None:  # fast mode: the declared latency replaces it when the answer lands
            t.wall_latency = t.latency
        with self.lock:
            self.arrived.append(t)

    def check(self, request: Request) -> None:
        """Reject a request before it is queued (e.g. a model this backend does not serve)."""

    def submit(self, request: Request) -> Ticket:
        import time

        self.check(request)
        t = Ticket(request)
        t.wall_submit = time.perf_counter()
        self.waiting.append(t)
        self.stats.requests += 1
        self.stats.max_queue = max(self.stats.max_queue, len(self.waiting))
        if self.latency is not None:
            t.bound = self.latency.bound(request)
        f = self.pool.submit(self._call, t)
        if self.latency is not None:
            t.future = f
        self.futures.append(f)
        return t

    def _land(self, t: Ticket, now: float) -> None:
        t.done = True
        self.waiting.remove(t)
        self.stats.answered += 1
        self.stats.prompt_tokens += t.request.prompt_tokens
        self.stats.output_tokens += t.output_tokens
        if t.cached_tokens is not None:
            self.stats.cached_tokens = (self.stats.cached_tokens or 0) + int(t.cached_tokens)
        self.stats.latencies.append(getattr(t, "wall_latency", t.latency))  # fast mode: the server's wall latency

    def poll(self, now: float) -> list[Ticket]:
        if self.latency is not None:
            return self._poll_fast(now)
        with self.lock:
            new, self.arrived = self.arrived, []
        for t in new:
            t.finish_time = t.request.submit_time + t.latency * self.time_scale
            if t.finish_time < now - 0.2:  # the simulation ran ahead of the server
                self.stats.late += 1
        ready = []
        for t in list(self.waiting):
            if np.isfinite(t.finish_time) and t.finish_time <= now:
                self._land(t, now)
                ready.append(t)
        self.futures = [f for f in self.futures if not f.done()]
        return ready

    def _poll_fast(self, now: float) -> list[Ticket]:
        """Fast mode: wait for the answers that may be due by `now`, then land those that are, in submission order."""
        import time

        due = [t for t in self.waiting if t.request.submit_time + t.bound <= now and not t.future.done()]
        if due:
            t0 = time.perf_counter()
            for t in due:
                t.future.result()
            self.stats.stall += time.perf_counter() - t0
        with self.lock:
            new, self.arrived = self.arrived, []
        for t in new:
            t.latency = float(self.latency(t.request, t.output_tokens, t.bound))
            t.finish_time = t.request.submit_time + t.latency
        ready = []
        for t in list(self.waiting):
            if t.finish_time <= now:
                self._land(t, now)
                ready.append(t)
        self.futures = [f for f in self.futures if not f.done()]
        return ready

    def drain(self, now: float) -> list[Ticket]:
        import time
        from concurrent.futures import wait

        t0 = time.perf_counter()
        wait(self.futures)
        self.futures = []
        self.stats.stall += time.perf_counter() - t0
        with self.lock:
            self.arrived = []
        ready = list(self.waiting)
        for t in ready:
            t.finish_time = now
            self._land(t, now)
        return ready

    @property
    def busy(self) -> int:
        return len(self.waiting)

    def cancel(self, ticket: Ticket) -> None:
        """Forget a request: its answer is discarded when it arrives."""
        if ticket in self.waiting:
            self.waiting.remove(ticket)

    def close(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)


class FunctionBackend(ThreadedBackend):
    """Any blocking Python call as a backend: `fn(request) -> str | Completion`.

        backend = FunctionBackend(lambda r: my_model.generate(r.prompt), max_concurrency=4, model="my-model")
    """

    name = "function"

    def __init__(self, fn: Callable[[Request], "Completion | str"], max_concurrency: int = 8, time_scale: float = 1.0,
                 model: str | None = None, latency=None):
        super().__init__(max_concurrency, time_scale, model, latency)
        self.fn = fn

    def complete(self, request: Request) -> Completion | str:
        return self.fn(request)


def image_url(img) -> str:
    """An image for a chat request: a URL or data URL as is, encoded bytes or an array as a base64 data URL."""
    import base64

    if isinstance(img, str):
        return img
    if not isinstance(img, (bytes, bytearray)):  # an (H, W[, C]) uint8 array
        import io

        from murmind._optional import need

        Image = need("PIL.Image", "viz", "encoding camera images")

        buf = io.BytesIO()
        Image.fromarray(np.asarray(img)).save(buf, format="PNG")
        img = buf.getvalue()
    mime = "image/jpeg" if bytes(img[:3]) == b"\xff\xd8\xff" else "image/png"
    return f"data:{mime};base64," + base64.b64encode(bytes(img)).decode()


class RemoteGateway(ThreadedBackend):
    """Gateway to real model servers with an OpenAI-compatible chat API (for example vLLM).

    `servers` is one base URL, a list of URLs serving the same model (replicas), or a dict from
    model name to its URLs, so that different agents can run different models. Each request goes
    to the replica of its model with the fewest requests in flight; if that server fails, the
    request is tried on the other replicas, and the failed server gets no new requests for
    `cooldown` seconds. Requests are sent concurrently and the servers do the
    batching (vLLM batches continuously). With `routing="sticky"` each agent's requests go to the
    same replica (agent id modulo the replicas), so that the server's prefix cache keeps that agent's
    prompt prefix; while that replica is down or failed for the request, the least busy other one answers.

    An answer that took L seconds of wall time lands at submit_time + L * time_scale in
    simulated time. Run the simulation paced to wall time (see `pace`) so that this mapping
    holds; if the simulation runs ahead, answers land late and `stats.late` counts it. With a
    latency model (`latency`, see ThreadedBackend) the run is not paced: answers land after the
    declared latency and the simulation waits for them.

    Requests may carry chat messages, images (sent as image_url parts of the last user message),
    a JSON schema (response_format) and tools. A tool-call answer is returned as the JSON text
    {"content": ..., "tool_calls": [{"name": ..., "arguments": ...}]}.

    Fine-tuned models: `adapters` names LoRA adapters served next to the default model on the same
    servers (vLLM with --enable-lora, see murmind.serve), as a list or a dict name -> path or label;
    each becomes a model name of this gateway, so `cognition.assign(ids, model="forager-lora-v1")`
    switches agents to it, and decision records label it with "adapter" and "base". `load_adapter`
    adds one to running servers (vLLM with VLLM_ALLOW_RUNTIME_LORA_UPDATING=True). With `logprobs`,
    the servers return the log probability of every output token, kept in the decision records
    (for RL trainers that need the sampling policy's probabilities).
    """

    name = "openai"

    def __init__(self, servers: str | list[str] | dict[str, list[str]], model: str | None = None, system: str = "",
                 max_concurrency: int = 256, time_scale: float = 1.0, temperature: float = 0.0,
                 json_schema: dict | None = None, extra_body: dict | None = None, request_timeout: float = 120.0,
                 cooldown: float = 5.0, adapters: list[str] | dict[str, str] | None = None, logprobs: bool = False,
                 latency=None, routing: str = "least_busy"):
        if routing not in ("least_busy", "sticky"):
            raise ValueError(f"routing is least_busy or sticky, not {routing!r}")
        if isinstance(servers, str):
            servers = [servers]
        if not isinstance(servers, dict):
            if model is None:
                raise ValueError("give the model name served at these URLs")
            servers = {model: list(servers)}
        n = sum(len(v) for v in servers.values())
        super().__init__(max_concurrency * n, time_scale, latency=latency)  # max_concurrency requests in flight per server
        self.model = model or next(iter(servers))  # default for requests that name no model
        self.servers = {m: [ServerStats(u.rstrip("/"), m) for u in urls] for m, urls in servers.items()}
        if self.model not in self.servers:
            raise ValueError(f"no server for the default model {self.model}")
        self.system = system
        self.temperature = temperature
        self.json_schema = json_schema
        self.extra_body = extra_body or {}
        self.request_timeout = request_timeout
        self.cooldown = cooldown
        self.logprobs = logprobs
        self.routing = routing
        self.adapters: dict[str, dict] = {}
        for name, label in (adapters.items() if isinstance(adapters, dict) else ((a, None) for a in adapters or [])):
            self._add_adapter(name, label, self.model)

    def _add_adapter(self, name: str, label: str | None, base: str) -> None:
        if name not in self.servers:
            self.servers[name] = [ServerStats(s.url, name) for s in self.servers[base]]
        self.adapters[name] = {"adapter": label or name, "base": base}

    def describe_model(self, model: str | None) -> dict:
        """Extra labels of a model for decision records: {"adapter", "base"} for a LoRA adapter, else nothing."""
        return dict(self.adapters[model]) if model in self.adapters else {}

    def load_adapter(self, name: str, path: str, base: str | None = None) -> None:
        """Load a LoRA adapter into the running servers of `base` (default model) and serve it as model `name`."""
        import urllib.request

        base = base or self.model
        for s in self.servers[base]:
            req = urllib.request.Request(s.url + "/load_lora_adapter", headers={"Content-Type": "application/json"},
                                         data=json.dumps({"lora_name": name, "lora_path": path}).encode())
            urllib.request.urlopen(req, timeout=self.request_timeout).close()
        self._add_adapter(name, path, base)

    def unload_adapter(self, name: str) -> None:
        import urllib.request

        for s in self.servers.pop(name, []):
            req = urllib.request.Request(s.url + "/unload_lora_adapter", headers={"Content-Type": "application/json"},
                                         data=json.dumps({"lora_name": name}).encode())
            urllib.request.urlopen(req, timeout=self.request_timeout).close()
        self.adapters.pop(name, None)

    def _pick(self, model: str, tried: set, agent_id: int | None = None) -> ServerStats | None:
        import time

        with self.lock:
            free = [s for s in self.servers[model] if s.url not in tried]
            if not free:
                return None
            now = time.monotonic()
            up = [s for s in free if s.down_until <= now]
            s = None
            if self.routing == "sticky" and agent_id is not None:  # the agent's own replica, while it is up
                home = self.servers[model][agent_id % len(self.servers[model])]
                s = next((x for x in up if x is home), None)
            s = s or min(up or free, key=lambda s: s.inflight)
            s.inflight += 1
            s.requests += 1
            return s

    def messages(self, r: Request) -> list[dict]:
        msgs = list(r.messages) if r.messages is not None else [{"role": "user", "content": r.prompt}]
        if self.system and not any(m.get("role") == "system" for m in msgs):
            msgs.insert(0, {"role": "system", "content": self.system})
        if r.images:
            k = max(i for i, m in enumerate(msgs) if m.get("role") == "user")
            text = msgs[k]["content"]
            parts = [{"type": "text", "text": text}] if isinstance(text, str) else list(text)
            msgs[k] = {**msgs[k], "content": parts + [{"type": "image_url", "image_url": {"url": image_url(im)}}
                                                      for im in r.images]}
        return msgs

    def _post(self, s: ServerStats, r: Request) -> dict:
        import urllib.request

        body = {"model": s.model, "max_tokens": r.max_tokens, "temperature": self.temperature,
                "messages": self.messages(r), **self.extra_body}
        schema = r.schema if r.schema is not None else self.json_schema
        if schema is not None:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "decision", "schema": schema}}
        if r.tools:
            body["tools"] = r.tools
        if self.logprobs:
            body["logprobs"] = True
        req = urllib.request.Request(s.url + "/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.request_timeout) as resp:
            return json.loads(resp.read())

    def complete(self, request: Request) -> Completion:
        import time

        model = request.model or self.model
        tried: set = set()
        while (s := self._pick(model, tried, request.agent_id)) is not None:
            tried.add(s.url)
            t0 = time.perf_counter()
            try:
                d = self._post(s, request)
            except Exception:  # try another replica; with none left the answer becomes an invalid decision
                with self.lock:
                    s.inflight -= 1
                    s.errors += 1
                    s.down_until = time.monotonic() + self.cooldown
                    self.stats.http_errors += 1
                continue
            with self.lock:
                s.inflight -= 1
                s.latencies.append(time.perf_counter() - t0)
            msg = d["choices"][0]["message"]
            text = msg.get("content") or ""
            if msg.get("tool_calls"):
                calls = [{"name": c["function"]["name"], "arguments": c["function"].get("arguments")}
                         for c in msg["tool_calls"]]
                text = json.dumps({"content": text, "tool_calls": calls})
            u = d.get("usage", {})
            lp = (d["choices"][0].get("logprobs") or {}).get("content") if self.logprobs else None
            cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
            return Completion(text, u.get("prompt_tokens"), u.get("completion_tokens"),
                              [round(float(x["logprob"]), 5) for x in lp] if lp else None,
                              int(cached) if cached is not None else None)
        return Completion("", None, 0)

    def check(self, request: Request) -> None:
        if request.model is not None and request.model not in self.servers:
            raise ValueError(f"no server for model {request.model}")

    def server_summary(self) -> list[dict]:
        return [s.summary() for v in self.servers.values() for s in v]

    def urls(self) -> list[str]:
        """The distinct server base URLs (adapters share their base model's servers)."""
        return list(dict.fromkeys(s.url for v in self.servers.values() for s in v))


def mock_backend(respond: Callable[[str], str], server: ServerModel | None = None, time_scale: float = 1.0,
                 model: str = "mock") -> Gateway:
    """The mock server as one backend: `respond(prompt) -> text`, timed by a ServerModel."""
    return Gateway(MockBackend(respond, server), time_scale=time_scale, model=model)


registry.register("backend", "mock", mock_backend, description="rule-written answers timed by a GPU server cost model")
registry.register("backend", "openai", RemoteGateway, description="OpenAI-compatible chat servers (vLLM, SGLang, ...)")
registry.register("backend", "function", FunctionBackend, description="any blocking Python call")
registry.register("latency", "fixed", FixedLatency, description="every answer takes `seconds`")
registry.register("latency", "tokens", TokenLatency, description="`base` + `per_token` x output tokens")
registry.register("latency", "recorded", RecordedLatency.from_log, description="drawn from the latencies of a decision log")


def decision_schema(names: list[str] | None = None, strict_args: bool = False, max_calls: int = 3, max_messages: int = 2,
                    max_text: int = 120, readable: list[str] | None = None, shareable: list[str] | None = None,
                    **bounds) -> dict:
    """JSON schema of a decision for constrained decoding, over the skills offered to models (murmind.skillkit).

    With strict_args, each skill call is checked against that skill's arguments (skillkit.call_schema;
    `bounds` are its half_size / max_speed); otherwise only the skill name is constrained (smaller
    grammar, compiles faster). Newly registered skills, presets and composites appear automatically.
    `readable`: playbooks the model may ask to read (read_skill); `shareable`: the agent's own skills it may send to
    neighbors (share_skill, murmind.skilllearn.SkillTransfer).
    """
    from murmind import skillkit

    if strict_args:
        call = skillkit.call_schema(names, **bounds)
    else:
        call = {"type": "object", "properties": {"skill": {"type": "string", "enum": [s.tool for s in skillkit.tools(names)]},
                                                 "args": {"type": "object"}, "timeout": {"type": "number"}},
                "required": ["skill"]}
    d = {
        "type": "object",
        "properties": {
            "skill_calls": {"type": "array", "maxItems": max_calls, "items": call},
            "messages": {"type": "array", "maxItems": max_messages, "items": {
                "type": "object", "properties": {"text": {"type": "string", "maxLength": max_text}, "to": {"type": "string"}},
                "required": ["text"]}},
            "memory": {"type": "object"},
        },
        "required": ["skill_calls"],
    }
    if readable:  # progressive playbooks: names whose text the model may ask for
        d["properties"]["read_skill"] = {"type": "array", "maxItems": len(readable), "items": {"type": "string", "enum": list(readable)}}
    if shareable:  # skill transfer: own skills the model may send to neighbors
        d["properties"]["share_skill"] = {"type": "array", "maxItems": len(shareable), "items": {
            "type": "object", "properties": {"skill": {"type": "string", "enum": list(shareable)}, "to": {"type": "string"}},
            "required": ["skill"]}}
    return d


def __getattr__(name):
    if name == "DECISION_SCHEMA":  # built on access, so that it lists the skills registered by then
        return decision_schema()
    raise AttributeError(f"module 'murmind.inference' has no attribute {name!r}")
