"""Start model servers on chosen GPUs, one replica per GPU group, and print their URLs.

Keep the simulation on its own GPU and the model servers on the others:

    python -m murmind.serve --model Qwen/Qwen3-8B --gpus 1,2,3 --port 8001 -- --max-model-len 4096

prints the URLs as one comma-separated line, ready for `RemoteGateway` (or `--url` in the
examples), and keeps the servers running until it is stopped. Arguments after `--` go to every
server. The servers are vLLM; any OpenAI-compatible server works with the gateway, started by hand.

Fine-tuned LoRA adapters are served next to the base model, each under its own model name:

    python -m murmind.serve --model Qwen/Qwen3-8B --gpus 3 --lora forager-lora-v1=/path/to/adapter --max-lora-rank 32

    RemoteGateway(urls, "Qwen/Qwen3-8B", adapters={"forager-lora-v1": "/path/to/adapter"})
    cog.assign(ids, model="forager-lora-v1")   # these agents now ask the adapter

`--runtime-lora` lets the gateway load more adapters into the running servers (RemoteGateway.load_adapter).

The servers keep a prefix cache (`--enable-prefix-caching`; `--no-prefix-caching` turns it off), so
the part of a prompt shared with earlier requests is not computed again. Replicas run independently:
one that stops or does not start leaves the others serving (the gateway fails over), and the command
ends when the last one stops. `--stop-together` stops all replicas when one stops.
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

POLL_S = 5.0  # seconds between checks of the running replicas

def wait_ready(url: str, proc: subprocess.Popen, timeout: float) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url + "/models", timeout=5):
                return True
        except Exception:
            time.sleep(3)
    return False


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    extra = []
    if "--" in argv:
        k = argv.index("--")
        argv, extra = argv[:k], argv[k + 1:]
    ap = argparse.ArgumentParser(prog="python -m murmind.serve", description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--gpus", required=True, help="GPU indices for the servers, e.g. 1,2,3")
    ap.add_argument("--gpus-per-replica", type=int, default=1, help="tensor parallel size of each replica")
    ap.add_argument("--port", type=int, default=8001, help="port of the first replica; the others count up")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    ap.add_argument("--vllm", default="vllm", help="vllm executable")
    ap.add_argument("--log-dir", default="serve_logs")
    ap.add_argument("--urls-file", default=None, help="also write the URLs to this file")
    ap.add_argument("--timeout", type=float, default=900.0, help="seconds to wait for each server")
    ap.add_argument("--lora", action="append", default=[], metavar="NAME=PATH",
                    help="serve a LoRA adapter as model NAME (repeat for several)")
    ap.add_argument("--max-lora-rank", type=int, default=None, help="largest adapter rank (vLLM default if not given)")
    ap.add_argument("--max-loras", type=int, default=None, help="adapters in one batch (vLLM default if not given)")
    ap.add_argument("--runtime-lora", action="store_true", help="allow loading adapters while the servers run")
    ap.add_argument("--no-prefix-caching", dest="prefix_caching", action="store_false",
                    help="start the servers without a prefix cache")
    ap.add_argument("--stop-together", action="store_true",
                    help="stop every replica when one stops or does not start (default: the others keep serving)")
    a = ap.parse_args(argv)

    gpus = [g.strip() for g in a.gpus.split(",") if g.strip()]
    k = a.gpus_per_replica
    if len(gpus) % k:
        ap.error(f"{len(gpus)} GPUs do not split into replicas of {k}")
    groups = [gpus[i:i + k] for i in range(0, len(gpus), k)]
    logs = Path(a.log_dir)
    logs.mkdir(parents=True, exist_ok=True)

    lora = []
    if a.lora or a.runtime_lora:
        bad = [x for x in a.lora if "=" not in x]
        if bad:
            ap.error(f"--lora takes NAME=PATH, got {bad[0]}")
        lora = ["--enable-lora"] + (["--lora-modules", *a.lora] if a.lora else [])
        lora += ["--max-lora-rank", str(a.max_lora_rank)] if a.max_lora_rank else []
        lora += ["--max-loras", str(a.max_loras)] if a.max_loras else []
    procs, urls = [], []
    for r, g in enumerate(groups):
        port = a.port + r
        cmd = [a.vllm, "serve", a.model, "--host", a.host, "--port", str(port),
               "--gpu-memory-utilization", str(a.gpu_memory_utilization), "--tensor-parallel-size", str(k),
               "--enable-prefix-caching" if a.prefix_caching else "--no-enable-prefix-caching", *lora, *extra]
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(g)}
        if a.runtime_lora:
            env["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "True"
        log = open(logs / f"replica{r}.log", "w")
        procs.append(subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True))
        urls.append(f"http://{a.host}:{port}/v1")
        print(f"replica {r}: GPUs {','.join(g)}, {urls[-1]}, log {log.name}", flush=True)

    def stop(*_):
        for p in procs:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGTERM)
        for p in procs:
            try:
                p.wait(30)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
        sys.exit(0)

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    ready = []
    for r, (u, p) in enumerate(zip(urls, procs)):
        if wait_ready(u, p, a.timeout):
            ready.append(u)
            continue
        print(f"replica {r} did not start, see {logs / f'replica{r}.log'}", flush=True)
        if a.stop_together:
            stop()
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGTERM)
    if not ready:
        print("no replica started", flush=True)
        stop()
    line = ",".join(ready)
    if a.urls_file:
        Path(a.urls_file).write_text(line + "\n")
    print(f"ready: {line}", flush=True)
    if a.lora:
        print(f"models: {a.model}, " + ", ".join(x.split("=", 1)[0] for x in a.lora), flush=True)
    watch = {r for r, u in enumerate(urls) if u in ready}
    while watch:
        time.sleep(POLL_S)
        for r in sorted(watch):
            if procs[r].poll() is not None:
                watch.discard(r)
                print(f"replica {r} stopped (exit code {procs[r].returncode}), see {logs / f'replica{r}.log'}; "
                      f"{len(watch)} still serving", flush=True)
                if a.stop_together:
                    print("shutting down the others", flush=True)
                    stop()
    print("all replicas stopped", flush=True)
    stop()

if __name__ == "__main__":
    main()
