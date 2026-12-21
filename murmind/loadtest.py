"""Measure how many model-controlled agents a set of model servers can carry.

Each simulated agent asks for a decision, waits for the answer, keeps acting for `--interval`
seconds and asks again, the way a model controller with a heartbeat behaves. Requests go
through the same RemoteGateway the simulation uses. Prompts share a fixed system prefix and end
with a part that differs per request, and answers have a fixed length, so the numbers depend
only on the servers and on the request shape you give:

    python -m murmind.loadtest --url http://127.0.0.1:8001/v1,http://127.0.0.1:8002/v1 \\
        --model Qwen/Qwen3-8B --agents 1000 --interval 5 --seconds 120

It prints one JSON line: decisions per second, latency, and the mean time between two
decisions of one agent (interval plus waiting), overall and per server.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from murmind.inference import RemoteGateway, Request


def make_prefix(tokens: int) -> str:
    words = ("rule", "agent", "neighbor", "skill", "message", "goal", "keep", "distance", "heading", "speed")
    out, k = [], 0
    while len(" ".join(out)) < tokens * 4:  # about 4 characters per token
        out.append(f"{words[k % len(words)]}{k}")
        k += 1
    return "You control one robot. " + " ".join(out)


def make_prompt(rng: np.random.Generator, tokens: int) -> str:
    vals = rng.uniform(-100, 100, max(1, tokens // 3))
    return "observation: " + " ".join(f"{v:.1f}" for v in vals)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m murmind.loadtest", description=__doc__.split("\n\n")[0])
    ap.add_argument("--url", required=True, help="server URLs, separated by commas")
    ap.add_argument("--model", required=True)
    ap.add_argument("--agents", type=int, default=1000)
    ap.add_argument("--interval", type=float, default=5.0, help="seconds an agent acts between two requests")
    ap.add_argument("--seconds", type=float, default=120.0)
    ap.add_argument("--warmup", type=float, default=20.0, help="seconds left out of the numbers")
    ap.add_argument("--shared-tokens", type=int, default=600, help="system prefix, the same in every request")
    ap.add_argument("--prompt-tokens", type=int, default=400, help="part of the prompt that differs per request")
    ap.add_argument("--output-tokens", type=int, default=60)
    ap.add_argument("--max-concurrency", type=int, default=1024, help="requests in flight per server")
    ap.add_argument("--extra-body", default='{"chat_template_kwargs": {"enable_thinking": false}}')
    ap.add_argument("--free-output", action="store_true",
                    help="let the model stop on its own (default: exactly --output-tokens, vLLM only)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    extra = json.loads(a.extra_body)
    if not a.free_output:
        extra.update({"min_tokens": a.output_tokens, "ignore_eos": True})
    urls = [u for u in a.url.split(",") if u]
    gw = RemoteGateway(urls, a.model, system=make_prefix(a.shared_tokens), max_concurrency=a.max_concurrency,
                       extra_body=extra, request_timeout=600.0)
    rng = np.random.default_rng(a.seed)
    next_t = rng.uniform(0, a.interval, a.agents)  # stagger the first requests
    waiting = np.zeros(a.agents, bool)
    done = []  # (finish time, latency, prompt tokens, output tokens)
    t0 = time.perf_counter()
    while (now := time.perf_counter() - t0) < a.seconds:
        for t in gw.poll(now):
            i = t.request.agent_id
            waiting[i] = False
            next_t[i] = now + a.interval
            done.append((now, t.latency, t.request.prompt_tokens, t.output_tokens))
        for i in np.nonzero(~waiting & (next_t <= now))[0]:
            gw.submit(Request(int(i), make_prompt(rng, a.prompt_tokens), a.output_tokens, submit_time=now))
            waiting[i] = True
        time.sleep(0.01)
    gw.close()

    d = np.array([x for x in done if x[0] >= a.warmup]) if done else np.zeros((0, 4))
    span = a.seconds - a.warmup
    rate = len(d) / span if span > 0 else 0.0
    lat = d[:, 1] if len(d) else np.zeros(1)
    print(json.dumps({
        "agents": a.agents, "interval_s": a.interval, "servers": len(urls), "model": a.model,
        "decisions_per_s": round(rate, 2),
        "decision_gap_s": round(a.agents / rate, 2) if rate else None,  # mean time between two decisions of one agent
        "latency_p50": round(float(np.percentile(lat, 50)), 2), "latency_p95": round(float(np.percentile(lat, 95)), 2),
        "prompt_tokens": round(float(d[:, 2].mean()), 0) if len(d) else 0,
        "output_tokens": round(float(d[:, 3].mean()), 0) if len(d) else 0,
        "errors": gw.stats.http_errors, "per_server": gw.server_summary()}), flush=True)


if __name__ == "__main__":
    main()
