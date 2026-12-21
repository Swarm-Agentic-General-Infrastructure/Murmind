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
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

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

    def summary(self) -> dict:
        lat = np.array(self.latencies) if self.latencies else np.zeros(1)
        bs = np.array(self.batch_sizes) if self.batch_sizes else np.zeros(1)
        return {"requests": self.requests, "answered": self.answered, "batches": self.batches,
                "mean_batch": round(float(bs.mean()), 1), "max_batch": int(bs.max()),
                "latency_p50": round(float(np.percentile(lat, 50)), 3), "latency_p95": round(float(np.percentile(lat, 95)), 3),
                "latency_max": round(float(lat.max()), 3), "max_queue": self.max_queue,
                "prompt_tokens": self.prompt_tokens, "output_tokens": self.output_tokens, "stall_s": round(self.stall, 2),
                "late": self.late, "http_errors": self.http_errors}


class Gateway:
    """Queues requests, forms batches when a replica is free, and releases answers on time.

    Server time and simulated time are linked by `time_scale` (simulated seconds per server
    second): 1.0 means the simulation runs at real-time speed relative to the model server.
    """

    def __init__(self, backend: MockBackend, time_scale: float = 1.0):
        self.backend = backend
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
    """A controller backed by a model behind the gateway.

    `render(agent_id, event, obs) -> prompt` turns the local observation into the prompt; the
    answer is parsed as JSON. The same controller works with the mock backend and a real server.
    """

    kind = "llm"

    def __init__(self, gateway: Gateway, render: Callable[[int, Event, Observation], str], max_tokens: int = 128,
                 parse: Callable[[str], Decision] = parse_json_decision, model: str | None = None):
        self.gateway = gateway
        self.render = render
        self.max_tokens = max_tokens
        self.parse = parse
        self.model = model  # with a RemoteGateway that serves several models, the one this controller uses

    def on_event(self, agent_id: int, event: Event, obs: Observation) -> PendingDecision:
        prompt = self.render(agent_id, event, obs)
        ticket = self.gateway.submit(Request(agent_id, prompt, self.max_tokens, submit_time=event.time, model=self.model))
        return PendingDecision(ticket, self.parse)


def default_prompt(agent_id: int, event: Event, obs: Observation, system: str = "") -> str:
    """A compact JSON prompt: system text, the waking event and the local observation."""
    return json.dumps({"system": system, "event": event.to_dict(), "observation": obs.to_dict()}, separators=(",", ":"))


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


class RemoteGateway:
    """Gateway to real model servers with an OpenAI-compatible chat API (for example vLLM).

    `servers` is one base URL, a list of URLs serving the same model (replicas), or a dict from
    model name to its URLs, so that different agents can run different models. Each request goes
    to the replica of its model with the fewest requests in flight; if that server fails, the
    request is tried on the other replicas, and the failed server gets no new requests for
    `cooldown` seconds. Requests are sent concurrently and the servers do the
    batching (vLLM batches continuously).

    An answer that took L seconds of wall time lands at submit_time + L * time_scale in
    simulated time. Run the simulation paced to wall time (see `pace`) so that this mapping
    holds; if the simulation runs ahead, answers land late and `stats.late` counts it.
    """

    def __init__(self, servers: str | list[str] | dict[str, list[str]], model: str | None = None, system: str = "",
                 max_concurrency: int = 256, time_scale: float = 1.0, temperature: float = 0.0,
                 json_schema: dict | None = None, extra_body: dict | None = None, request_timeout: float = 120.0,
                 cooldown: float = 5.0):
        import threading
        from concurrent.futures import ThreadPoolExecutor

        if isinstance(servers, str):
            servers = [servers]
        if not isinstance(servers, dict):
            if model is None:
                raise ValueError("give the model name served at these URLs")
            servers = {model: list(servers)}
        self.model = model or next(iter(servers))  # default for requests that name no model
        self.servers = {m: [ServerStats(u.rstrip("/"), m) for u in urls] for m, urls in servers.items()}
        if self.model not in self.servers:
            raise ValueError(f"no server for the default model {self.model}")
        self.system = system
        self.time_scale = time_scale
        self.temperature = temperature
        self.json_schema = json_schema
        self.extra_body = extra_body or {}
        self.request_timeout = request_timeout
        self.cooldown = cooldown
        n = sum(len(v) for v in self.servers.values())
        self.pool = ThreadPoolExecutor(max_workers=max_concurrency * n)  # max_concurrency requests in flight per server
        self.lock = threading.Lock()
        self.arrived: list[Ticket] = []  # answered by a server, not yet landed in the simulation
        self.waiting: list[Ticket] = []
        self.futures = []
        self.stats = GatewayStats()

    def _pick(self, model: str, tried: set) -> ServerStats | None:
        import time

        with self.lock:
            free = [s for s in self.servers[model] if s.url not in tried]
            if not free:
                return None
            now = time.monotonic()
            up = [s for s in free if s.down_until <= now]
            s = min(up or free, key=lambda s: s.inflight)
            s.inflight += 1
            s.requests += 1
            return s

    def _post(self, s: ServerStats, t: Ticket) -> dict:
        import urllib.request

        body = {"model": s.model, "max_tokens": t.request.max_tokens, "temperature": self.temperature,
                "messages": ([{"role": "system", "content": self.system}] if self.system else [])
                + [{"role": "user", "content": t.request.prompt}], **self.extra_body}
        if self.json_schema is not None:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "decision", "schema": self.json_schema}}
        req = urllib.request.Request(s.url + "/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.request_timeout) as r:
            return json.loads(r.read())

    def _call(self, t: Ticket) -> None:
        import time

        model = t.request.model or self.model
        tried: set = set()
        t.text = ""
        while (s := self._pick(model, tried)) is not None:
            tried.add(s.url)
            t0 = time.perf_counter()
            try:
                d = self._post(s, t)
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
            t.text = d["choices"][0]["message"]["content"] or ""
            u = d.get("usage", {})
            t.output_tokens = int(u.get("completion_tokens", count_tokens(t.text)))
            t.request.prompt_tokens = int(u.get("prompt_tokens", t.request.prompt_tokens))
            break
        t.latency = time.perf_counter() - t.wall_submit  # includes waiting for a free connection
        with self.lock:
            self.arrived.append(t)

    def submit(self, request: Request) -> Ticket:
        import time

        if request.model is not None and request.model not in self.servers:
            raise ValueError(f"no server for model {request.model}")
        t = Ticket(request)
        t.wall_submit = time.perf_counter()
        self.waiting.append(t)
        self.stats.requests += 1
        self.stats.max_queue = max(self.stats.max_queue, len(self.waiting))
        self.futures.append(self.pool.submit(self._call, t))
        return t

    def _land(self, t: Ticket, now: float) -> None:
        t.done = True
        self.waiting.remove(t)
        self.stats.answered += 1
        self.stats.prompt_tokens += t.request.prompt_tokens
        self.stats.output_tokens += t.output_tokens
        self.stats.latencies.append(t.latency)

    def poll(self, now: float) -> list[Ticket]:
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

    def server_summary(self) -> list[dict]:
        return [s.summary() for v in self.servers.values() for s in v]

    def close(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)


DECISION_SCHEMA = {
    "type": "object",
    "properties": {
        "skill_calls": {"type": "array", "maxItems": 3, "items": {
            "type": "object",
            "properties": {"skill": {"type": "string", "enum": ["stop", "navigate_to", "follow", "flock"]},
                           "args": {"type": "object"}, "timeout": {"type": "number"}},
            "required": ["skill"]}},
        "messages": {"type": "array", "maxItems": 2, "items": {
            "type": "object", "properties": {"text": {"type": "string", "maxLength": 120}, "to": {"type": "string"}},
            "required": ["text"]}},
        "memory": {"type": "object"},
    },
    "required": ["skill_calls"],
}
