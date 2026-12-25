"""Speed numbers of a run: how much simulated time one model call buys and how fast the model servers turn calls over.

A model-controlled swarm runs at the speed its model servers allow. With R robots, each calling the model once per
T_call simulated seconds (seconds_per_call), the swarm asks R / T_call requests per simulated second; a server that
answers S requests per wall second keeps S x T_call robots at real-time speed. Long skills raise T_call and with it
the robots one server carries.

    speed_numbers(sim_s, wall_s, decisions, robots, ...)   the numbers of one window or run
    SpeedMeter(backends, server_rps=None)                  takes them from backends between two calls of window()
    combine(numbers)                                       the numbers of several windows or rounds together

Numbers (keys of the returned dict):

    seconds_per_call            simulated seconds per model call of one robot (T_call): robots x sim_s / requests
    requests                    model requests answered
    requests_per_s              requests answered per wall second (all servers)
    realtime_factor             simulated seconds per wall second
    model_wait_share            share of the wall time the simulation stood still waiting for an answer that was due
                                (fast mode: the stall of murmind.inference.ThreadedBackend); the rest is stepping
    prompt_tokens_per_call      mean prompt tokens per request (when the backend counts them)
    prefix_cache_hit_rate       share of prompt tokens served from the servers' prefix cache: from the servers'
                                metrics (vLLM: vllm:prefix_cache_hits_total / vllm:prefix_cache_queries_total), else
                                from the cached tokens the answers report; absent when neither is known
    server_rps                  requests per wall second one server answers: `server_rps` when given (a measured
                                throughput, e.g. from murmind.loadtest), else the observed requests_per_s / servers
                                (a lower bound while the servers are not saturated); server_rps_source says which
    robots_per_server_realtime  server_rps x seconds_per_call: robots one server keeps at real-time speed
    latency_p50, latency_p90    wall seconds per request; prompt_tokens_per_call, output_tokens_per_call
    wait_s                      wall seconds the simulation stood still waiting for due answers

Three bounds of the wall-clock speed, each in simulated seconds per wall second:

    stepping_bound    realtime_factor / (1 - model_wait_share): the speed without any waiting
    latency_bound     declared_latency_s / latency_p50: with a shared clock an answer due d simulated seconds after
                      its request holds the clock until it is back, so a clock that always has an answer in flight
                      (many robots) runs at most d / L; a few robots calling now and then run faster
    throughput_bound  server_rps x servers x seconds_per_call / robots (with a given server_rps)

and `limit`, the one that held the window: stepping (the simulation waited less than half of the time), throughput
(the servers answered at least 80% of the given server_rps), else latency.
"""

from __future__ import annotations

import time
import urllib.request

__all__ = ["speed_numbers", "combine", "SpeedMeter", "prefix_cache_counters", "metrics_url"]


def speed_numbers(sim_s: float, wall_s: float, decisions: int, robots: float, servers: int = 1,
                  server_rps: float | None = None, prompt_tokens: int | None = None, cached_tokens: int | None = None,
                  cache_hit_rate: float | None = None, wait_s: float | None = None, output_tokens: int | None = None,
                  latencies=None, declared_s: float | None = None) -> dict:
    """The speed numbers of a window or run (see the module text). robots: the robots that call the model (mean over
    the window); decisions: requests answered in it; latencies: the wall seconds of those requests; declared_s: the
    simulated seconds an answer takes (the backend's latency model)."""
    d = int(decisions or 0)
    out = {"requests": d, "servers": int(servers), "wall_s": round(float(wall_s), 3),
           "seconds_per_call": round(robots * sim_s / d, 3) if d else None,
           "requests_per_s": round(d / wall_s, 3) if wall_s > 0 else None,
           "realtime_factor": round(sim_s / wall_s, 3) if wall_s > 0 else None}
    if wait_s is not None and wall_s > 0:
        out["wait_s"] = round(float(wait_s), 3)
        out["model_wait_share"] = round(min(wait_s / wall_s, 1.0), 4)
    if latencies is not None and len(latencies):
        lat = sorted(float(x) for x in latencies)
        out["latency_p50"] = round(lat[len(lat) // 2], 4)
        out["latency_p90"] = round(lat[min(len(lat) - 1, int(0.9 * len(lat)))], 4)
    if prompt_tokens:
        out["prompt_tokens"] = int(prompt_tokens)
        out["prompt_tokens_per_call"] = round(prompt_tokens / d, 1) if d else None
    if output_tokens:
        out["output_tokens"] = int(output_tokens)
        out["output_tokens_per_call"] = round(output_tokens / d, 1) if d else None
    if cached_tokens is not None:
        out["cached_tokens"] = int(cached_tokens)
    if cache_hit_rate is None and cached_tokens is not None and prompt_tokens:
        cache_hit_rate = cached_tokens / prompt_tokens
    if cache_hit_rate is not None:
        out["prefix_cache_hit_rate"] = round(float(cache_hit_rate), 4)
    if server_rps is not None:
        out["server_rps"], out["server_rps_source"], out["server_rps_given"] = float(server_rps), "given", float(server_rps)
    elif out["requests_per_s"] is not None and servers:
        out["server_rps"], out["server_rps_source"] = round(out["requests_per_s"] / servers, 3), "observed"
    if out.get("server_rps") is not None and out["seconds_per_call"] is not None:
        out["robots_per_server_realtime"] = round(out["server_rps"] * out["seconds_per_call"], 1)
    # the three bounds of the wall-clock speed (simulated seconds per wall second)
    rt, share = out["realtime_factor"], out.get("model_wait_share")
    if rt is not None and share is not None and wait_s < wall_s:
        out["stepping_bound"] = round(sim_s / (wall_s - wait_s), 3)  # no waiting at all
    if declared_s and out.get("latency_p50"):
        out["declared_latency_s"] = float(declared_s)
        out["latency_bound"] = round(declared_s / out["latency_p50"], 3)  # answers due d sim s later take L wall s
    if server_rps is not None and out["seconds_per_call"] and robots:
        out["throughput_bound"] = round(server_rps * servers * out["seconds_per_call"] / robots, 3)
    if share is not None and rt is not None:
        if share < 0.5:
            out["limit"] = "stepping"
        elif server_rps is not None and out["requests_per_s"] >= 0.8 * server_rps * servers:
            out["limit"] = "throughput"
        else:
            out["limit"] = "latency"
    return out


def combine(parts: list) -> dict:
    """The speed numbers of several windows or rounds run one after another (dicts from speed_numbers)."""
    parts = [p for p in parts if p and p.get("wall_s")]
    if not parts:
        return {}
    req = sum(p["requests"] for p in parts)
    wall = sum(p["wall_s"] for p in parts)
    sim = sum((p.get("realtime_factor") or 0.0) * p["wall_s"] for p in parts)
    robot_s = sum((p.get("seconds_per_call") or 0.0) * p["requests"] for p in parts)
    pt = sum(p.get("prompt_tokens") or 0 for p in parts)
    cached = [p["cached_tokens"] for p in parts if p.get("cached_tokens") is not None]
    rates = [(p["prefix_cache_hit_rate"], p.get("prompt_tokens") or p["requests"]) for p in parts
             if p.get("prefix_cache_hit_rate") is not None]
    rate = sum(r * k for r, k in rates) / sum(k for _, k in rates) if rates and sum(k for _, k in rates) else None
    given = next((p["server_rps_given"] for p in parts if p.get("server_rps_given") is not None), None)
    waits = [p["model_wait_share"] * p["wall_s"] for p in parts if p.get("model_wait_share") is not None]
    ot = sum(p.get("output_tokens") or 0 for p in parts)
    out = speed_numbers(sim, wall, req, robot_s / sim if sim > 0 else 0.0, max(p.get("servers", 1) for p in parts),
                        given, pt or None, sum(cached) if cached else None, rate, sum(waits) if waits else None, ot or None)
    for k in ("latency_p50", "latency_p90"):  # request-weighted means of the parts' percentiles
        v = [(p[k], p["requests"]) for p in parts if p.get(k) is not None and p["requests"]]
        if v:
            out[k] = round(sum(x * n for x, n in v) / sum(n for _, n in v), 4)
    dec = next((p["declared_latency_s"] for p in parts if p.get("declared_latency_s")), None)
    if dec and out.get("latency_p50"):
        out["declared_latency_s"], out["latency_bound"] = dec, round(dec / out["latency_p50"], 3)
    return out


def metrics_url(url: str) -> str:
    """The Prometheus endpoint of an OpenAI-compatible server: http://host:port/v1 -> http://host:port/metrics."""
    u = url.rstrip("/")
    if u.endswith("/v1"):
        u = u[:-3]
    return u + "/metrics"


def prefix_cache_counters(url: str, timeout: float = 2.0) -> tuple[float, float] | None:
    """(queried tokens, hit tokens) of a vLLM server's prefix cache, summed over its engines; None when the server
    does not say (no /metrics, or no prefix cache counters)."""
    try:
        with urllib.request.urlopen(metrics_url(url), timeout=timeout) as r:
            text = r.read().decode("utf-8", "replace")
    except Exception:  # noqa: BLE001  (no metrics endpoint: no numbers)
        return None
    q = h = 0.0
    seen = False
    for line in text.splitlines():
        if line.startswith("#") or " " not in line:
            continue
        name, _, value = line.rpartition(" ")
        name = name.split("{")[0]
        if name in ("vllm:prefix_cache_queries_total", "vllm:gpu_prefix_cache_queries_total"):
            q += float(value)
            seen = True
        elif name in ("vllm:prefix_cache_hits_total", "vllm:gpu_prefix_cache_hits_total"):
            h += float(value)
            seen = True
    return (q, h) if seen else None


def declared_latency(backend) -> float | None:
    """The simulated seconds an answer of a backend in fast mode takes (fixed; tokens: its base; recorded: the median
    times its scale); None for a paced backend."""
    lat = getattr(backend, "latency", None)
    if lat is None or not hasattr(lat, "describe"):
        return None
    d = lat.describe()
    return {"fixed": d.get("seconds"), "tokens": d.get("base")}.get(d.get("kind"),
                                                                   (d.get("median") or 0) * d.get("scale", 1.0) or None)


class SpeedMeter:
    """Speed numbers between two calls of window(): requests and tokens from the backends' stats, the prefix cache
    hit rate from the servers' metrics (backends with `urls()`, e.g. RemoteGateway) or from the cached tokens the
    answers report. server_rps: a measured throughput of one server (None: the observed one)."""

    def __init__(self, backends, server_rps: float | None = None, scrape: bool = True, zero: bool = False):
        self.backends = [b for b in (backends if isinstance(backends, (list, tuple)) else [backends]) if b is not None]
        self.server_rps = server_rps
        self.urls = [u for b in self.backends if hasattr(b, "urls") for u in b.urls()] if scrape else []
        self.servers = max(1, len(self.urls))
        self.declared = next((d for d in (declared_latency(b) for b in self.backends) if d), None)
        self.first = self.last = self._read()
        if zero:  # count from zero: backends made just before their first requests (the cache counters from now)
            self.first = self.last = {**self.first, "answered": 0, "prompt_tokens": 0, "output_tokens": 0, "cached": None,
                                      "stall": 0.0, "cache": None, "lat": [0] * len(self.first["lat"])}

    def _read(self) -> dict:
        st = [b.stats for b in self.backends if hasattr(b, "stats")]
        cached = [s.cached_tokens for s in st if getattr(s, "cached_tokens", None) is not None]
        c = [x for x in (prefix_cache_counters(u) for u in self.urls) if x is not None]
        return {"t": time.perf_counter(), "answered": sum(s.answered for s in st),
                "prompt_tokens": sum(s.prompt_tokens for s in st), "cached": sum(cached) if cached else None,
                "stall": sum(float(getattr(s, "stall", 0.0)) for s in st),
                "output_tokens": sum(s.output_tokens for s in st), "lat": [len(s.latencies) for s in st],
                "cache": (sum(x[0] for x in c), sum(x[1] for x in c)) if c else None}

    def _between(self, a: dict, b: dict, sim_s: float, robots: float, wall_s: float | None) -> dict:
        rate = None
        if a["cache"] is not None and b["cache"] is not None and b["cache"][0] > a["cache"][0]:
            rate = (b["cache"][1] - a["cache"][1]) / (b["cache"][0] - a["cache"][0])
        cached = b["cached"] - (a["cached"] or 0) if b["cached"] is not None else None
        st = [x.stats for x in self.backends if hasattr(x, "stats")]
        lat = [v for s, i, j in zip(st, a["lat"], b["lat"]) for v in s.latencies[i:j]]
        return speed_numbers(sim_s, b["t"] - a["t"] if wall_s is None else wall_s, b["answered"] - a["answered"], robots,
                             self.servers, self.server_rps, b["prompt_tokens"] - a["prompt_tokens"], cached, rate,
                             b["stall"] - a["stall"], b["output_tokens"] - a["output_tokens"], lat, self.declared)

    def window(self, sim_s: float, robots: float, wall_s: float | None = None) -> dict:
        """The numbers since the last window() (or since the meter was made)."""
        now = self._read()
        out = self._between(self.last, now, sim_s, robots, wall_s)
        self.last = now
        return out

    def total(self, sim_s: float, robots: float, wall_s: float | None = None) -> dict:
        """The numbers since the meter was made."""
        now = self._read()
        self.last = now
        return self._between(self.first, now, sim_s, robots, wall_s)
