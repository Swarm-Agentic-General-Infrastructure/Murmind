"""Start model servers on chosen GPUs, one replica per GPU group, and print their URLs.

Keep the simulation on its own GPU and the model servers on the others:

    python -m murmind.serve --model Qwen/Qwen3-8B --gpus 1,2,3 --port 8001 -- --max-model-len 4096

prints the URLs as one comma-separated line, ready for `RemoteGateway` (or `--url` in the
examples), and keeps the servers running until it is stopped. Arguments after `--` go to every
server. The servers are vLLM; any OpenAI-compatible server works with the gateway, started by hand.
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
    a = ap.parse_args(argv)

    gpus = [g.strip() for g in a.gpus.split(",") if g.strip()]
    k = a.gpus_per_replica
    if len(gpus) % k:
        ap.error(f"{len(gpus)} GPUs do not split into replicas of {k}")
    groups = [gpus[i:i + k] for i in range(0, len(gpus), k)]
    logs = Path(a.log_dir)
    logs.mkdir(parents=True, exist_ok=True)

    procs, urls = [], []
    for r, g in enumerate(groups):
        port = a.port + r
        cmd = [a.vllm, "serve", a.model, "--host", a.host, "--port", str(port),
               "--gpu-memory-utilization", str(a.gpu_memory_utilization), "--tensor-parallel-size", str(k), *extra]
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(g)}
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
    for r, (u, p) in enumerate(zip(urls, procs)):
        if not wait_ready(u, p, a.timeout):
            print(f"replica {r} did not start, see {logs / f'replica{r}.log'}", flush=True)
            stop()
    line = ",".join(urls)
    if a.urls_file:
        Path(a.urls_file).write_text(line + "\n")
    print(f"ready: {line}", flush=True)
    while all(p.poll() is None for p in procs):
        time.sleep(5)
    print("a replica stopped; shutting down the others", flush=True)
    stop()


if __name__ == "__main__":
    main()
