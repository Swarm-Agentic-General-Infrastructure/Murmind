"""Speed: answers in fast mode block only when due, the speed numbers, prefix cache counters, the timeline of a staged
run, worlds with clocks of their own, the loop time-cap schedule and the merge of skills made apart."""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from murmind import skillkit
from murmind.inference import FixedLatency, FunctionBackend, Request
from murmind.speed import SpeedMeter, combine, prefix_cache_counters, speed_numbers
from murmind.stages import LoopSchedule, StageError, Stages, merge_records, timeline, write_timeline

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "skill_evolution"


def slow_answer(r):
    time.sleep(0.3)
    return '{"skill_calls": []}'


def test_fast_mode_waits_only_for_due_answers():
    b = FunctionBackend(slow_answer, latency=FixedLatency(2.0))
    try:
        t = b.submit(Request(0, "x", 8, submit_time=0.0))
        t0 = time.perf_counter()
        assert b.poll(1.9) == [] and time.perf_counter() - t0 < 0.1  # not due yet: no waiting at all
        assert b.stats.stall < 0.1
        assert b.poll(2.0) == [t] and t.done and t.finish_time == 2.0  # due: waits for the server, lands at 2 s
        assert b.stats.stall > 0.1
        t0 = time.perf_counter()
        for k in range(100):  # nothing in flight: polling costs nothing
            b.poll(2.0 + k)
        assert time.perf_counter() - t0 < 0.05
        m = SpeedMeter(b)
        b.submit(Request(1, "y", 8, submit_time=10.0))
        b.poll(12.0)
        s = m.window(sim_s=10.0, robots=1, wall_s=0.5)
        assert s["requests"] == 1 and s["seconds_per_call"] == 10.0 and s["declared_latency_s"] == 2.0
        assert 0.25 < s["latency_p50"] < 1.0 and s["model_wait_share"] > 0.2 and s["limit"] == "latency"
    finally:
        b.close()


def test_speed_numbers_and_bounds():
    s = speed_numbers(sim_s=60.0, wall_s=6.0, decisions=200, robots=100, servers=2, server_rps=25.0,
                      prompt_tokens=200 * 600, cached_tokens=200 * 500, wait_s=4.0, output_tokens=200 * 40,
                      latencies=[0.2] * 150 + [0.6] * 50, declared_s=2.0)
    assert s["seconds_per_call"] == 30.0 and s["requests_per_s"] == pytest.approx(33.333, abs=1e-3)
    assert s["realtime_factor"] == 10.0 and s["prefix_cache_hit_rate"] == pytest.approx(0.8333, abs=1e-4)
    assert s["robots_per_server_realtime"] == 750.0 and s["throughput_bound"] == 15.0
    assert s["latency_p50"] == 0.2 and s["latency_p90"] == 0.6 and s["latency_bound"] == 10.0
    assert s["stepping_bound"] == 30.0 and s["limit"] == "latency" and s["output_tokens_per_call"] == 40.0
    o = speed_numbers(60.0, 6.0, 200, 100)
    assert o["server_rps_source"] == "observed" and "throughput_bound" not in o and "limit" not in o
    c = combine([s, s])
    assert c["requests"] == 400 and c["seconds_per_call"] == 30.0 and c["realtime_factor"] == 10.0
    assert c["latency_bound"] == 10.0 and c["server_rps_source"] == "given"


def test_prefix_cache_counters_from_metrics():
    body = (b"# HELP x\nvllm:prefix_cache_queries_total{engine=\"0\"} 1000.0\n"
            b"vllm:prefix_cache_hits_total{engine=\"0\"} 750.0\nvllm:prefix_cache_hits_total{engine=\"1\"} 50.0\n")

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            ok = self.path == "/metrics"
            self.send_response(200 if ok else 404)
            self.end_headers()
            if ok:
                self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        assert prefix_cache_counters(f"http://127.0.0.1:{srv.server_port}/v1") == (1000.0, 800.0)
    finally:
        srv.shutdown()
    assert prefix_cache_counters("http://127.0.0.1:9/v1", timeout=0.2) is None


def test_loop_time_cap_and_schedule():
    prev = skillkit.set_limits(max_loop_time=300.0, loop_time_cap=30.0)
    try:
        assert skillkit.loop_cap(None, True) == 30.0 and skillkit.loop_cap(100.0, True) == 30.0
        assert skillkit.loop_cap(None, False) == np.inf
        skillkit.set_limits(loop_time_cap=float("inf"))
        assert skillkit.loop_cap(None, True) == 300.0
    finally:
        skillkit.set_limits(**prev)
    sc = LoopSchedule({"name": "s", "loop_time_schedule": {"steps": [30, 60, 120], "tol": 0.1}})
    rows, caps = [], []
    for v in (1.0, 1.0, 0.5, 0.6, 0.6, 0.6):
        caps.append(sc.cap)
        rows.append({"score": {"mean": v}, **sc.record()})
        sc.after(rows)
    assert caps == [30, 60, 120, 120, 120, 120] or caps == [30.0, 60.0, 120.0, 120.0, 120.0, 120.0]
    sc = LoopSchedule({"name": "s", "loop_time_schedule": [30, 60, 120]})
    rows = []
    for v in (1.0, 0.5, 0.5):  # a drop holds the cap; no drop raises it again
        rows.append({"score": {"mean": v}})
        sc.after(rows)
    assert sc.caps == [30.0, 60.0, 60.0] and sc.cap == 120.0 and rows[1]["loop_time_raised"] is False
    for bad in ([], [60, 30], {"steps": [30], "every": 2}):
        with pytest.raises(StageError):
            LoopSchedule({"name": "s", "loop_time_schedule": bad})
    with pytest.raises(StageError):
        Stages({"runner": {"call": "x.py:f"}, "stages": [{"name": "a", "agents": 2, "duration": 10, "max_loop_time": 60,
                                                         "loop_time_schedule": [30, 120]}]})


def test_worlds_checks():
    with pytest.raises(StageError):  # worlds need a runner
        Stages({"scenario": "x.yaml", "stages": [{"name": "a", "agents": 4, "isolated": True, "worlds": 2}]})
    with pytest.raises(StageError):
        Stages({"runner": {"call": "x.py:f"}, "stages": [{"name": "a", "agents": 4, "duration": 10, "worlds": 2,
                                                         "join": {"every_s": 5}}]})


def test_merge_records_renames_clashes():
    a = {"name": "zz_a_then_b", "kind": "composite", "description": "",
         "definition": {"steps": [{"skill": "stop", "args": {}}, {"skill": "stop", "args": {}}], "params": {}}}
    b = {"name": "zz_a_then_b", "kind": "composite", "description": "",
         "definition": {"steps": [{"skill": "stop", "args": {}}], "params": {}}}
    c = {"name": "zz_top", "kind": "composite", "description": "",
         "definition": {"steps": [{"skill": "zz_a_then_b", "args": {}}, {"skill": "stop", "args": {}}], "params": {}}}
    pool: dict = {}
    try:
        assert merge_records(pool, [a]) == {"zz_a_then_b": "zz_a_then_b"}
        assert merge_records(pool, [a]) == {"zz_a_then_b": "zz_a_then_b"}  # the same definition: the same skill
        names = merge_records(pool, [b, c], tag="w")
        assert names["zz_a_then_b"] == "zz_a_then_b_w1" and "zz_a_then_b_w1" in skillkit.REGISTRY
        top = pool[names["zz_top"]]["definition"]["steps"][0]["skill"]
        assert top == "zz_a_then_b_w1"  # references follow the rename
    finally:
        for n in reversed(list(pool)):
            skillkit.unregister(n, force=True)


def _write(p: Path, rows: list) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_timeline_from_records(tmp_path):
    t = 1_000_000.0
    _write(tmp_path / "0_individual" / "generations.jsonl",
           [{"stage": "individual", "round": 0, "stage_index": 0, "sim_s": 60.0, "wall_t0": t, "wall_t1": t + 10}])
    _write(tmp_path / "0_individual" / "r000" / "generations.jsonl",
           [{"window": 0, "t0": 0.0, "t": 30.0, "wall_t0": t, "wall_t1": t + 5, "population": 3, "decisions": 9,
             "speed": {"requests": 9, "requests_per_s": 1.8, "latency_p50": 0.3}, "joins": []},
            {"window": 1, "t0": 30.0, "t": 60.0, "wall_t0": t + 5, "wall_t1": t + 8, "population": 3,
             "speed": {"requests": 6}, "joins": []}])
    _write(tmp_path / "1_group" / "generations.jsonl",  # a round without window records: one row
           [{"stage": "group", "round": 0, "stage_index": 1, "sim_s": 40.0, "wall_t0": t + 12, "wall_t1": t + 16,
             "members": 4, "join_times": [10.0], "speed": {"requests": 20}}])
    tl = write_timeline(tmp_path)
    w = tl["windows"]
    assert [x["stage"] for x in w] == ["individual", "individual", "group"]
    assert [x["wall_start"] for x in w] == [0.0, 5.0, 12.0] and [x["sim_start"] for x in w] == [0.0, 30.0, 60.0]
    assert w[0]["speed"] == 6.0 and w[1]["speed"] == 10.0 and w[2]["speed"] == 10.0 and w[0]["calls"] == 9
    assert tl["joins"] == [{"stage": "group", "stage_index": 1, "round": 0, "world": None, "robot": None, "sim": 70.0,
                            "wall": None}]
    assert [s["stage"] for s in tl["stages"]] == ["individual", "group"]
    assert (tmp_path / "timeline.csv").read_text().splitlines()[0].startswith("stage,stage_index,round,world,window")
    assert timeline(tmp_path)["windows"] == w


RUNNER_ARGS = ["--controller", "primitive", "--alone", "--seeds", "40", "--clusters", "2", "--half-size", "5.4",
               "--lifespan", "300", "--regrow", "0.12", "--window", "30", "--heartbeat", "30", "--replace",
               "--latency", "fixed:2", "--p-summarize", "0.3", "--p-chain", "0.3"]


@pytest.mark.slow
def test_worlds_and_timeline_with_the_mock_model(tmp_path, monkeypatch):
    """An individual stage in two worlds of their own (per-world clocks), then a group joined one at a time; the same
    world seeds give the same worlds when run alone; one timeline holds every window and join."""
    spec = {"seed": 1, "runner": {"call": f"{EXAMPLES / 'continuous.py'}:stage_round", "args": RUNNER_ARGS},
            "stages": [{"name": "individual", "agents": 4, "isolated": True, "duration": 60, "max_rounds": 1,
                        "worlds": 2, "loop_time_schedule": [30, 60]},
                       {"name": "group", "agents": 3, "allowed": ["environment", "social"], "duration": 90,
                        "max_rounds": 1, "join": {"start": 1, "every_s": 30}}]}
    import os

    root = str(Path(__file__).resolve().parents[1])  # the runs in subprocesses import this murmind
    monkeypatch.setenv("PYTHONPATH", root + os.pathsep + os.environ.get("PYTHONPATH", ""))
    r = Stages(spec, out=tmp_path, device="cpu").run()
    ind = r["stages"][0]
    assert ind["worlds"] == 2 and ind["loop_time_caps"] == [30.0] and ind["speed"]["requests"] > 0
    row = json.loads((tmp_path / "0_individual" / "generations.jsonl").read_text().splitlines()[0])
    assert row["clock"] == "per_world" and len(row["worlds"]) == 2 and row["world_speed"] > 0
    assert json.loads((tmp_path / "0_individual" / "r000" / "w00" / "stage.json").read_text())["loop_time_cap"] == 30.0
    # world 1 alone, with its seed, gives the same deliveries
    import subprocess
    import sys

    w1 = tmp_path / "0_individual" / "r000" / "w01"
    alone = tmp_path / "alone"
    subprocess.run([sys.executable, str(EXAMPLES / "continuous.py"), *RUNNER_ARGS, "--n", "2", "--seed",
                    str(json.loads(json.dumps(row["worlds"][1]["seed"]))), "--hours", repr(60 / 3600.0), "--device", "cpu",
                    "--out", str(alone), "--stage", str(w1 / "stage.json"), "--checkpoint-every", "0"],
                   check=True, capture_output=True)
    assert (alone / "deliveries.jsonl").read_text() == (w1 / "deliveries.jsonl").read_text()
    tl = write_timeline(tmp_path)
    worlds = {x["world"] for x in tl["windows"] if x["stage"] == "individual"}
    assert worlds == {0, 1} and all(x["speed"] and x["speed"] > 0 for x in tl["windows"])
    grp = [x for x in tl["windows"] if x["stage"] == "group"]
    assert len(grp) == 3 and grp[0]["sim_start"] == 60.0 and min(x["wall_start"] for x in grp) >= \
        max(x["wall_end"] for x in tl["windows"] if x["stage"] == "individual")
    assert [j["robot"] for j in tl["joins"]] == [1, 2] and [j["sim"] for j in tl["joins"]] == [90.0, 120.0]


def test_prompt_puts_the_library_ahead_of_the_observation():
    from murmind.agents import Event, EventKind, Observation
    from murmind.inference import default_prompt

    def obs(t, x):
        return Observation(time=t, type=0, position=(x, 0.0), heading=(1.0, 0.0), speed=0.0, skill="stop",
                           skill_status="done", neighbors=[], inbox=[], memory={}, skills=["stop", "my_long_skill"])

    a = default_prompt(0, Event(EventKind.HEARTBEAT, 1.0), obs(1.0, 2.0), "S")
    b = default_prompt(1, Event(EventKind.HEARTBEAT, 7.0), obs(7.0, 3.0), "S")
    shared = len(next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b))) * "x")
    assert a.index('"skills"') < a.index('"event"') and shared > a.index('"event"')  # system and library shared
    c = default_prompt(0, Event(EventKind.HEARTBEAT, 1.0), obs(1.0, 2.0), "S", stable_first=False)
    assert c.index('"skills"') > c.index('"observation"')


GATE: list = []


def gate_round(stage, round, members, **_):
    """A runner whose skills get longer every round: call_interval_s 10, 20, 30, ...; score 1.0 then 0.5 later."""
    GATE.append((stage["name"], round))
    return {"row": {"call_interval_s": 10.0 * (round + 1), "score": {"mean": 1.0 if round < 2 else 0.5}},
            "members": [{"library": [], "alleles": {}, "score": 0.0} for _ in members]}


def test_skill_length_gate(tmp_path):
    import sys

    call = f"{Path(__file__).resolve()}:gate_round"
    two = [{"name": "solo", "agents": 2, "isolated": True, "duration": 10, "max_rounds": 6,
            "target_call_interval_s": 25},
           {"name": "g", "agents": 2, "duration": 10, "max_rounds": 1}]
    r = Stages({"runner": {"call": call}, "stages": two}, out=tmp_path / "a").run()
    solo = r["stages"][0]
    assert solo["rounds"] == 3 and solo["end"] == "gate" and solo["gate"]["reached"] and len(r["stages"]) == 2
    two[0]["score_floor"] = "first_round"  # round 3 reaches 30 s but its score fell: the gate never holds
    two[0]["max_rounds"] = 4
    r = Stages({"runner": {"call": call}, "stages": two}, out=tmp_path / "b").run()
    assert r["stages"][0]["gate"]["status"] == "gate_not_reached" and r["stages"][0]["end"] == "max_rounds"
    assert len(r["stages"]) == 1 and r["stopped"] == {"after": "solo", "reason": "gate_not_reached"}
    two[0]["on_gate_fail"] = "continue"
    r = Stages({"runner": {"call": call}, "stages": two}, out=tmp_path / "c").run()
    assert len(r["stages"]) == 2 and "stopped" not in r
    two[0]["score_floor"] = 0.4
    assert Stages({"runner": {"call": call}, "stages": two}, out=tmp_path / "d").run()["stages"][0]["rounds"] == 3
    with pytest.raises(StageError):
        Stages({"runner": {"call": call}, "stages": [{"name": "s", "agents": 1, "duration": 1,
                                                      "target_call_interval_s": -1}]})
    assert sys.modules  # the runner module was loaded from this file


def table_round(stage, round, members, **_):
    """A runner that plays the stage's `mock` rows: (call_interval_s, score, realtime_factor) per round."""
    ci, sc, rf = stage["mock"][min(round, len(stage["mock"]) - 1)]
    return {"row": {"call_interval_s": ci, "score": {"mean": sc}, "realtime_factor": rf},
            "members": [{"library": [], "alleles": {}, "score": 0.0} for _ in members]}


def test_gate_floors_against_the_previous_stage(tmp_path):
    call = f"{Path(__file__).resolve()}:table_round"

    def spec(dflt, **group):
        return {"runner": {"call": call}, "defaults": {"group": {"gate": dflt}},
                "stages": [{"name": "solo", "agents": 2, "isolated": True, "duration": 10, "max_rounds": 1,
                            "mock": [(10.0, 1.0, 5.0)]},
                           {"name": "g", "agents": 2, "duration": 10, "max_rounds": 1, **group,
                            "mock": [(8.0, 1.0, 4.0), (12.0, 0.9, 4.0), (12.0, 1.0, 4.0)]}]}

    both = {"score_floor": "previous_stage", "target_call_interval_s": "previous_stage", "max_rounds": 6}
    r = Stages(spec({**both, "min_rounds": 3}), out=tmp_path / "a").run()
    g = r["stages"][1]["gate"]
    assert r["stages"][1]["rounds"] == 3 and r["stages"][1]["end"] == "gate" and g["ended_by"] == "gate"
    assert g["min_rounds"] == 3 and g["held"] == [False, False, True] and g["status"] == "gate_reached"
    score, ci = g["floors"]
    assert score["reference"] == 1.0 and score["values"] == [1.0, 0.9, 1.0] and score["held"] == [True, False, True]
    assert ci["reference"] == 10.0 and ci["values"] == [8.0, 12.0, 12.0] and ci["held"] == [False, True, True]
    # a tolerance lets the score fall 15% below the previous stage
    r = Stages(spec({**both, "score_tol": 0.15}), out=tmp_path / "b").run()
    assert r["stages"][1]["rounds"] == 2 and r["stages"][1]["gate"]["floors"][0]["threshold"] == 0.85
    # the stage's own min_rounds holds without a gate key, and the defaults fill only what the stage leaves out
    r = Stages(spec({**both, "score_tol": 0.15}, min_rounds=4, gate={"max_rounds": 4}), out=tmp_path / "c").run()
    assert r["stages"][1]["rounds"] == 4 and r["stages"][1]["end"] == "gate"
    # speed floor: 4 sim s per wall s is below the solo stage's 5; with 25% tolerance it holds
    r = Stages(spec({**both, "speed_floor": "previous_stage"}), out=tmp_path / "d").run()
    g = r["stages"][1]["gate"]
    assert g["status"] == "gate_not_reached" and g["ended_by"] == "cap" and r["stages"][1]["rounds"] == 6
    assert "stopped" not in r  # the last stage: nothing after it to stop
    r = Stages(spec({**both, "speed_floor": "previous_stage", "speed_tol": 0.25}), out=tmp_path / "e").run()
    assert r["stages"][1]["rounds"] == 3 and r["stages"][1]["gate"]["floors"][2]["held"] == [True, True, True]
    tl = timeline(tmp_path / "e")  # the timeline export reads gated runs
    assert tl is not None
    # a number and a stage name as floors; on_gate_fail inside the gate
    s = spec({"speed_floor": 4.5, "max_rounds": 2, "on_gate_fail": "stop"})
    s["stages"].append({"name": "h", "agents": 2, "duration": 10, "max_rounds": 1, "mock": [(1.0, 1.0, 1.0)]})
    r = Stages(s, out=tmp_path / "f").run()
    assert r["stopped"] == {"after": "g", "reason": "gate_not_reached"} and len(r["stages"]) == 2
    s["stages"][2]["gate"] = {"target_call_interval_s": "solo"}
    s["defaults"]["group"]["gate"]["speed_floor"] = 3.0
    assert Stages(s, out=tmp_path / "g").run()["stages"][2]["gate"]["floors"][0]["reference"] == 10.0


def test_gate_defaults_off_and_errors():
    call = f"{Path(__file__).resolve()}:table_round"
    one = {"name": "s", "agents": 1, "isolated": True, "duration": 1, "mock": [(1.0, 1.0, 1.0)]}
    r = Stages({"runner": {"call": call}, "stages": [dict(one, max_rounds=2)]}).run()
    assert "gate" not in r["stages"][0] and r["stages"][0]["rounds"] == 2
    for bad in ({"stages": [dict(one, gate={"score_floor": "previous_stage"})]},
                {"stages": [dict(one, gate={"score_flor": 1.0})]},
                {"stages": [dict(one, gate={"speed_floor": 0})]},
                {"stages": [dict(one, gate={"score_floor": 1.0, "score_tol": -0.1})]},
                {"stages": [dict(one, min_rounds=0, gate={"score_floor": 1.0})]},
                {"stages": [dict(one, gate={"on_gate_fail": "maybe", "score_floor": 1.0})]},
                {"stages": [one], "defaults": {"groups": {}}}):
        with pytest.raises(StageError):
            Stages({"runner": {"call": call}, **bad})


def test_rounds_fixed_and_scaled_with_the_robots(tmp_path):
    from murmind.stages import _rounds

    call = f"{Path(__file__).resolve()}:table_round"
    stages = [{"name": "solo", "agents": 2, "isolated": True, "duration": 1, "rounds": 2, "mock": [(1.0, 1.0, 1.0)]}] + \
        [{"name": f"g{n}", "agents": n, "duration": 1, "mock": [(1.0, 1.0, 1.0)]} for n in (2, 4, 8)]
    stages[2]["rounds"] = 3  # a stage's own number wins over the defaults
    r = Stages({"runner": {"call": call}, "defaults": {"group": {"rounds": {"log2": 2, "min": 1}}}, "stages": stages},
               out=tmp_path / "a").run()
    assert [s["rounds"] for s in r["stages"]] == [2, 1, 3, 5]
    assert [s["rounds_set"] for s in r["stages"]] == [2, 1, 3, 5] and r["stages"][3]["rounds_rule"] == {"log2": 2, "min": 1}
    # a ladder: 10 robots 4 rounds, 20: 7, 40: 10, 80: 13, 160: 16
    assert [_rounds({"agents": n, "rounds": {"log2": 3, "min": 4}}, 10) for n in (10, 20, 40, 80, 160)] == [4, 7, 10, 13, 16]
    assert [_rounds({"agents": n, "rounds": {"per_robots": 0.1, "min": 4, "max": 40}}, 10)
            for n in (10, 80, 160, 1000)] == [4, 8, 16, 40]
    # rounds with an until or a gate: the gate may not end the stage before its rounds
    s = {"runner": {"call": call}, "stages": [dict(stages[0], rounds=3, gate={"score_floor": 0.5})]}
    assert Stages(s).run()["stages"][0]["rounds"] == 3
    for bad in ({"rounds": 0}, {"rounds": 2, "max_rounds": 3}, {"rounds": {"log2": 1, "per_robots": 1}},
                {"rounds": {"step": 1}}):
        with pytest.raises(StageError):
            Stages({"runner": {"call": call}, "stages": [dict(stages[0], **bad)]})


def plan_round(stage, round, members, out=None, args=None, values=None, p_edit=None, **_):
    """A runner that records its options and plays `mock` rows; its skill library grows by one skill per round and its
    values count one call per round on top of the carried ones."""
    Path(out).mkdir(parents=True, exist_ok=True)  # what it was given, for the test
    (Path(out) / "seen.json").write_text(json.dumps({"args": list(args or []), "values": values, "p_edit": p_edit}))
    ci, sc, rf = stage["mock"][min(round, len(stage["mock"]) - 1)]
    out = {"row": {"call_interval_s": ci, "score": {"mean": sc}, "realtime_factor": rf, "calls_per_min": 6.0 / ci},
           "members": [{"library": list(m.get("library") or []) + [f"s{round}"], "alleles": {}, "score": 0.0}
                       for m in members]}
    if values is not None:
        out["values"] = {"s0": {"calls": (values.get("s0") or {}).get("calls", 0.0) + 1.0, "hits": 1.0}}
    return out


def test_schedules_keep_best_value_carry_and_converge(tmp_path):
    from murmind.stages import _scheduled

    call = f"{Path(__file__).resolve()}:plan_round"
    st = {"name": "solo", "agents": 2, "isolated": True, "duration": 10, "max_rounds": 5,
          "runner": {"args": ["--p-summarize", 0.3], "p_edit": 0.5},
          "schedules": {"p_summarize": {"start": 0.4, "factor": 0.5, "min": 0.06}, "p_edit": {"start": 0.5, "end": 0.1},
                        "p_chain": [0.2, 0.1]},
          "keep_best": {"metric": "both", "tol": 0.1}, "value_carry": 0.5,
          "converge": {"k": 2, "cv": 0.05},
          "mock": [(10.0, 1.0, 1.0), (12.0, 0.5, 1.0), (12.0, 1.0, 1.0), (12.0, 1.0, 1.0), (12.0, 1.0, 1.0)]}
    r = Stages({"runner": {"call": call}, "stages": [st]}, out=tmp_path).run()
    rows = [json.loads(x) for x in (tmp_path / "0_solo" / "generations.jsonl").read_text().splitlines()]
    SEEN = [json.loads((tmp_path / "0_solo" / f"r{i:03d}" / "seen.json").read_text()) for i in range(5)]
    # schedules: exponential (clamped at min), linear over max_rounds, a list per round; passed to the runner
    assert [x["schedule"]["p_summarize"] for x in rows] == [0.4, 0.2, 0.1, 0.06, 0.06]
    assert [x["schedule"]["p_edit"] for x in rows] == [0.5, 0.4, 0.3, 0.2, 0.1]
    assert [x["schedule"]["p_chain"] for x in rows] == [0.2, 0.1, 0.1, 0.1, 0.1]
    assert SEEN[1]["args"][-4:] == ["--p-summarize", 0.2, "--p-chain", 0.1] and SEEN[1]["p_edit"] == 0.4
    # keep_best: round 1 lost half its score, so round 2 starts from round 0's libraries
    assert rows[1]["keep_best"] == {"kept": False, "worse": ["score.mean"], "restored_from": 0}
    solo = r["stages"][0]
    assert solo["keep_best"]["restored"] == 1 and solo["keep_best"]["kept_round"] == 4
    held = json.loads((tmp_path / "0_solo" / "stage.json").read_text())["members"][0]["library"]
    assert held == ["s0", "s2", "s3", "s4"]
    # value carry: the runner gets the values of the round before, times 0.5 (after a restore: the kept round's)
    assert SEEN[0]["values"] == {} and SEEN[1]["values"] == {"s0": {"calls": 0.5, "hits": 0.5}}
    assert SEEN[2]["values"] == {"s0": {"calls": 0.5, "hits": 0.5}} and rows[0]["values_carried"] == 1
    # converge: calls per minute and score steady over the last 2 rounds from round 3 on
    c = solo["converge"]
    assert c["converged"] and c["first_round"] == 3 and c["keys"]["score.mean"]["cv"] == 0.0
    assert solo["rounds"] == 5
    st["converge"]["end"] = True
    r = Stages({"runner": {"call": call}, "stages": [st]}, out=tmp_path / "b").run()
    assert r["stages"][0]["rounds"] == 4 and r["stages"][0]["end"] == "converged"
    assert _scheduled({"schedules": {"x": {"start": 1.0, "end": 0.0}}, "max_rounds": 1}, 0) == {"x": 1.0}


def test_round_mechanisms_off_and_errors(tmp_path):
    call = f"{Path(__file__).resolve()}:plan_round"
    one = {"name": "s", "agents": 1, "isolated": True, "duration": 1, "max_rounds": 2, "mock": [(1.0, 1.0, 1.0)]}
    r = Stages({"runner": {"call": call}, "stages": [one]}, out=tmp_path).run()
    seen = json.loads((tmp_path / "0_s" / "r000" / "seen.json").read_text())
    assert seen["values"] is None and seen["args"] == [] and not {"keep_best", "converge"} & set(r["stages"][0])
    for bad in ({"schedules": {"p": {"start": 1}}}, {"schedules": {"p": []}}, {"keep_best": {"metric": "speed"}},
                {"value_carry": 2}, {"converge": {"k": 1}}):
        with pytest.raises(StageError):
            Stages({"runner": {"call": call}, "stages": [dict(one, **bad)]})
    with pytest.raises(StageError):  # keep_best and value_carry run with a runner
        Stages({"scenario": {}, "stages": [dict(one, keep_best={"metric": "score"})]})


def test_skill_value_carried_and_seeded():
    from types import SimpleNamespace

    from murmind.skilllearn.value import SkillValue

    libs = SimpleNamespace(libs=[["a"], ["a", "b"]], n=2, generation=0, value=None)
    v = SkillValue(libs, reference=0.5)
    v.tally[v.origin[0]["a"]].update(calls=4.0, hits=3.0)
    got = v.carried()
    assert got["a"]["calls"] == 4.0 and got["a"]["hits"] == 3.0 and got["b"]["calls"] == 0.0
    w = SkillValue(SimpleNamespace(libs=[["a"]], n=1, generation=0, value=None), reference=0.5)
    w.seed({"a": {"calls": 2.0, "hits": 1.5, "skill": "x"}})
    assert w.of(0, "a")["calls"] == 2.0 and w.of(0, "a")["hits"] == 1.5


@pytest.mark.slow
def test_value_carry_and_schedules_with_the_mock_model(tmp_path, monkeypatch):
    """continuous.py rounds: the skill values at the end of a round seed the next round's SkillValue (value_carry), and
    p_summarize follows its schedule as a flag of each run."""
    import os

    args = RUNNER_ARGS + ["--value", "shared", "--value-min", "1", "--first-life", "0.2", "0.4"]
    spec = {"seed": 2, "runner": {"call": f"{EXAMPLES / 'continuous.py'}:stage_round", "args": args},
            "stages": [{"name": "individual", "agents": 4, "isolated": True, "duration": 240, "rounds": 2,
                        "value_carry": 0.5, "schedules": {"p_summarize": {"start": 1.0, "factor": 0.5}}}]}
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[1]) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    import importlib
    import sys

    for m in [m for m in list(sys.modules.values())
              if str(getattr(m, "__file__", "")).endswith("skill_evolution/primitives.py")]:
        importlib.reload(m)  # an earlier test's primitives left the registry (conftest), the module stayed loaded
    Stages(spec, out=tmp_path, device="cpu").run()
    o = tmp_path / "0_individual"
    rows = [json.loads(x) for x in (o / "generations.jsonl").read_text().splitlines()]
    assert [x["schedule"]["p_summarize"] for x in rows] == [1.0, 0.5]
    end0 = json.loads((o / "r000" / "members.json").read_text())["values"]
    start1 = json.loads((o / "r001" / "stage.json").read_text())["values"]
    assert end0 and set(start1) == set(end0)
    s = next(k for k in end0 if end0[k].get("calls"))
    assert start1[s]["calls"] == pytest.approx(0.5 * end0[s]["calls"])
    assert json.loads((o / "r000" / "stage.json").read_text())["values"] == {}
    assert '"p_summarize": 0.5' in (o / "r001" / "run.json").read_text()  # the run took the scheduled flag
