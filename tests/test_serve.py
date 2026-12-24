"""Model servers: sticky routing in the gateway (each agent on its own replica, failover while it is down), the prefix
cache flag of murmind.serve, and replicas that run independently unless --stop-together."""
import http.server
import json
import socket
import sys
import threading
import time

import pytest

from murmind import serve
from murmind.inference import RemoteGateway, Request


def _server(hits, name):
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            hits.append((name, body["messages"][-1]["content"]))
            out = json.dumps({"choices": [{"message": {"content": "{}"}}], "usage": {"prompt_tokens": 3, "completion_tokens": 1}})
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(out.encode())

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/v1"


def _ask(gw, agents):
    for a in agents:
        gw.complete(Request(a, str(a), 8, 0.0, messages=[{"role": "user", "content": str(a)}]))


def test_sticky_routing_keeps_each_agent_on_its_replica():
    hits = []
    (s0, u0), (s1, u1) = _server(hits, 0), _server(hits, 1)
    try:
        gw = RemoteGateway([u0, u1], model="m", routing="sticky")
        _ask(gw, [0, 1, 2, 3, 4, 5, 0, 1])
        assert [h for h, _ in hits] == [a % 2 for a in [0, 1, 2, 3, 4, 5, 0, 1]]
        s0.shutdown()
        s0.server_close()
        hits.clear()
        _ask(gw, [0, 2, 1])  # replica 0 is gone: its agents fail over to replica 1
        assert [h for h, _ in hits] == [1, 1, 1] and gw.stats.http_errors == 1
        gw.close()
    finally:
        s1.shutdown()


def test_default_routing_is_least_busy():
    hits = []
    (s0, u0), (s1, u1) = _server(hits, 0), _server(hits, 1)
    try:
        gw = RemoteGateway([u0, u1], model="m")
        assert gw.routing == "least_busy"
        _ask(gw, [1, 3, 5])  # nothing in flight: the first replica, whatever the agent
        assert [h for h, _ in hits] == [0, 0, 0]
        gw.close()
        with pytest.raises(ValueError):
            RemoteGateway([u0], model="m", routing="round_robin")
    finally:
        s0.shutdown()
        s1.shutdown()


# ---- murmind.serve with a stand-in for vllm --------------------------------------------------------------
FAKE = """#!{python}
import http.server, json, os, sys, threading, time
argv = sys.argv[1:]
port = int(argv[argv.index("--port") + 1])
with open(os.environ["FAKE_ARGS"] + f".{{port}}", "w") as f:
    json.dump(argv, f)
life = json.loads(os.environ["FAKE_PLAN"]).get(str(port), 60)
if life < 0:
    sys.exit(3)
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b'{{"data": []}}')
    def log_message(self, *a):
        pass
srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
time.sleep(life)
"""


def _ports(k):
    for _ in range(50):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            p = s.getsockname()[1]
        ok = True
        for q in range(p, p + k):
            with socket.socket() as s:
                try:
                    s.bind(("127.0.0.1", q))
                except OSError:
                    ok = False
        if ok:
            return p
    pytest.skip("no free ports")


def _serve(tmp_path, monkeypatch, plan, *args):
    """Run murmind.serve with two fake replicas; plan: replica -> seconds it serves (-1: it does not start)."""
    exe = tmp_path / "vllm"
    exe.write_text(FAKE.format(python=sys.executable))
    exe.chmod(0o755)
    port = _ports(2)
    monkeypatch.setenv("FAKE_ARGS", str(tmp_path / "args"))
    monkeypatch.setenv("FAKE_PLAN", json.dumps({str(port + r): v for r, v in plan.items()}))
    monkeypatch.setattr(serve.signal, "signal", lambda *a: None)
    monkeypatch.setattr(serve, "POLL_S", 0.2)
    real_sleep = time.sleep
    monkeypatch.setattr(serve.time, "sleep", lambda s: real_sleep(min(s, 0.2)))
    with pytest.raises(SystemExit):
        serve.main(["--model", "m", "--gpus", "0,1", "--port", str(port), "--vllm", str(exe), "--log-dir",
                    str(tmp_path / "logs"), "--timeout", "30", *args])
    return port, {r: json.loads((tmp_path / f"args.{port + r}").read_text()) for r in plan}


def test_serve_replicas_run_independently(tmp_path, monkeypatch, capsys):
    t0 = time.perf_counter()
    port, argv = _serve(tmp_path, monkeypatch, {0: 1, 1: 4})
    out = capsys.readouterr().out
    assert f"ready: http://127.0.0.1:{port}/v1,http://127.0.0.1:{port + 1}/v1" in out
    assert "replica 0 stopped" in out and "1 still serving" in out and "all replicas stopped" in out
    assert "shutting down" not in out and time.perf_counter() - t0 > 3.5  # replica 1 served to its end
    assert all("--enable-prefix-caching" in a for a in argv.values())


def test_serve_stop_together(tmp_path, monkeypatch, capsys):
    t0 = time.perf_counter()
    _serve(tmp_path, monkeypatch, {0: 1, 1: 30}, "--stop-together", "--no-prefix-caching")
    out = capsys.readouterr().out
    assert "replica 0 stopped" in out and "shutting down the others" in out
    assert time.perf_counter() - t0 < 20


def test_serve_replica_that_does_not_start(tmp_path, monkeypatch, capsys):
    port, argv = _serve(tmp_path, monkeypatch, {0: -1, 1: 1}, "--no-prefix-caching")
    out = capsys.readouterr().out
    assert "replica 0 did not start" in out and f"ready: http://127.0.0.1:{port + 1}/v1\n" in out
    assert all("--no-enable-prefix-caching" in a and "--enable-prefix-caching" not in a for a in argv.values())
