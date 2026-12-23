"""Slow regression checks: the same run reached by two routes gives the same numbers (a Python script and its scenario
file; fast mode with and without server delays)."""
import json

import pytest

from _util import EXAMPLES, ROOT, run_python, strip_wall

pytestmark = pytest.mark.slow


def rows(p, extra=()):
    return [strip_wall(json.loads(line), extra) for line in p.read_text().splitlines() if line.strip()]


@pytest.mark.parametrize("ctrl,dist,seed", [("random", "power_law", 0), ("fidelity", "clustered", 1)])
def test_foraging_bench_equals_scenario(ctrl, dist, seed, monkeypatch):
    """murmind.bench foraging (examples/foraging/foraging.py) and examples/scenarios/foraging.yaml: same final state."""
    monkeypatch.syspath_prepend(str(EXAMPLES / "foraging"))
    import rules  # noqa: F401  (registers the rule controllers)

    from murmind import bench, scenario
    from murmind.bench import foraging as bf

    scenes = []
    build_scene = bf.build_scene
    monkeypatch.setattr(bf, "build_scene", lambda *a, **k: scenes.append(build_scene(*a, **k)) or scenes[-1])

    def final(world, regions):
        return {"pos": world.pos.numpy().tobytes(), "vel": world.vel.numpy().tobytes(), "tick": world.tick,
                "obj": world.objects.pos.numpy().tobytes(), "held": world.objects.held.numpy().tobytes(),
                "log": regions.log(), "deliveries": regions.deliveries().tolist()}

    p = {"controller": ctrl, "distribution": dist, "n": 30, "seeds": 120, "half_size": 10.0, "seconds": 30.0}
    a = bench.run("foraging", p, seed=seed, device="cpu", sample_every=5.0)
    fa = final(scenes[-1].world, scenes[-1].regions)
    sc = scenario.load(EXAMPLES / "scenarios" / "foraging.yaml",
                       {"vars.controller": ctrl, "vars.distribution": dist, "vars.n": 30, "vars.seeds": 120, "vars.half": 10.0,
                        "duration": 30.0, "seed": seed, "world.device": "cpu"})
    task = scenario.ScenarioTask(sc)
    b = bench.run(task, {}, seed=seed, device="cpu", sample_every=5.0)
    assert fa == final(task.last_run.world, task.last_run.regions)
    # bench samples one tick after each multiple of 5 s, scenarios on the multiples: the sampled carrying share differs
    ra = {k: v for k, v in a["result"].items() if k not in ("carrying", "realtime_factor", "wall_s")}
    rb = {k: v for k, v in b["result"].items() if k not in ("carrying", "realtime_factor", "wall_s")}
    assert ra == rb
    keys = ("delivered", "messages")
    assert [{k: r[k] for k in keys} for r in a["series"]] == [{k: r[k] for k in keys} for r in b["series"]]


def test_skill_evolution_script_equals_scenario(tmp_path):
    """examples/skill_evolution/skill_evolution.py (mock model) and examples/scenarios/skill_evolution.yaml."""
    run_python([EXAMPLES / "skill_evolution" / "skill_evolution.py", "--generations", "2", "--n", "30", "--seconds", "30",
                "--half-size", "10", "--seeds", "150", "--device", "cpu", "--out", tmp_path / "py"], tmp_path)
    run_python(["-m", "murmind.cli", "run", EXAMPLES / "scenarios" / "skill_evolution.yaml", "--set", "vars.n=30",
                "vars.half=10.0", "vars.seeds=150", "duration=30", "generations.count=2", "world.device=cpu",
                "--out", tmp_path / "sc", "--quiet"], tmp_path)
    a, b = rows(tmp_path / "py" / "generations.jsonl"), rows(tmp_path / "sc" / "generations.jsonl")
    for r in a + b:
        r["metric"].pop("carrying", None)
    assert a and a == b
    assert rows(tmp_path / "py" / "skills.jsonl") == rows(tmp_path / "sc" / "skills.jsonl")


def test_fast_mode_independent_of_server_delays(tmp_path):
    """Fast mode: the mock model behind random wall delays gives the same generations as without delays."""
    script = ROOT / "tests" / "scripts" / "skill_evolution_delayed.py"
    common = ["--generations", "2", "--n", "20", "--seconds", "30", "--half-size", "8", "--seeds", "80", "--device", "cpu",
              "--latency", "fixed:1.5", "--p-summarize", "0.3", "--p-chain", "0.3", "--keep-logs"]
    for tag, seed, delay in (("a", 1, "0.0"), ("b", 2, "0.03")):
        run_python([script, seed, delay, *common, "--out", tmp_path / tag], tmp_path)
    extra = {"time", "gateway", "args", "sources"}
    files = sorted(p.name for p in (tmp_path / "a").iterdir() if p.suffix in (".json", ".jsonl"))
    assert files
    for name in files:
        fa, fb = tmp_path / "a" / name, tmp_path / "b" / name
        if fa.suffix == ".json":
            assert strip_wall(json.loads(fa.read_text()), extra) == strip_wall(json.loads(fb.read_text()), extra), name
        else:
            assert rows(fa, extra) == rows(fb, extra), name
