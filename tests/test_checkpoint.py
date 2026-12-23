"""Checkpoints: requests in flight at save time, forks of an evolving world, round trips through a fresh process
(uninterrupted run == run to T/2, save, restore in a new process, run to T), and scenario runs resumed from the CLI."""
import json
import pickle
import time

import numpy as np
import pytest

from _util import EXAMPLES, ROOT, run_python
from murmind import AgentSpec, Skill, World, WorldConfig
from murmind.checkpoint import CheckpointError, fork

ROUNDTRIP = ROOT / "tests" / "scripts" / "roundtrip.py"
CASES = ["forage", "eco", "model", "births", "model_tr", "births_tr"]


def test_requests_in_flight(tmp_path):
    """A backend that cannot be saved (FunctionBackend) with requests in flight: save refuses unless told to drop them."""
    from murmind.cognition import Cognition, CognitionConfig
    from murmind.inference import FunctionBackend, ModelController, default_prompt

    def slow(req):
        time.sleep(0.5)
        return json.dumps({"skill_calls": [{"skill": "flock"}]})

    def build():
        rng = np.random.default_rng(0)
        w = World(WorldConfig(half_size=10, device="cpu"), AgentSpec(pos=rng.uniform(-8, 8, (50, 2))))
        w.set_skill(slice(None), Skill.FLOCK)
        gw = FunctionBackend(slow, max_concurrency=4, time_scale=1000.0)
        cog = Cognition(w, [(np.arange(5), ModelController(gw, lambda i, e, o: default_prompt(i, e, o)))], CognitionConfig(),
                        gateway=gw)
        return w, cog, gw

    w, cog, gw = build()
    w.step(200)
    assert cog.pending
    ck = tmp_path / "inflight.mckpt"
    with pytest.raises(CheckpointError):
        w.save(ck)
    w.save(ck, in_flight="drop")
    w2, cog2, gw2 = build()
    w2.restore(ck)
    assert w2.tick == w.tick and not cog2.pending
    gw.close()
    gw2.close()


def test_fork_evolving_world():
    """Forks of a world with a Lifecycle and a changing random field: same seed same run, another seed another run."""
    from murmind.ecology import EcologyConfig, random_resources
    from murmind.environment import Environment
    from murmind.evolution import Lifecycle, forage_genome

    def build():
        rng = np.random.default_rng(0)
        g = forage_genome(0.05)
        w = World(WorldConfig(half_size=12, seed=0, device="cpu", ecology=EcologyConfig()),
                  AgentSpec(pos=rng.uniform(-11, 11, (300, 2))), Environment(resources=random_resources(12, 1000, 5, 30, seed=0)))
        p = np.zeros((300, 8), np.float32)
        p[:120] = g.random(120, rng)
        w.assign_skills(np.full(300, int(Skill.FORAGE)), p)
        w.kill(np.arange(120, 300))
        Lifecycle(w, g, seed=0)
        return w

    w = build()
    w.step(2500)
    ck = w.snapshot()
    res = []
    for wf in fork(build, ck, (5, 5, 6)):
        wf.step(2500)
        res.append((wf.pos.numpy().tobytes(), wf.fields["resource_capacity"].numpy().tobytes(), wf.n_alive))
    a, b, c = res
    assert a == b
    assert a[0] != c[0] and a[1] != c[1]


def test_snapshot_restore_in_process():
    """Continue after a snapshot, go back to it in a fresh world and continue again: bitwise the same."""
    def build():
        rng = np.random.default_rng(2)
        w = World(WorldConfig(half_size=10, seed=2, device="cpu"), AgentSpec(pos=rng.uniform(-8, 8, (200, 2))))
        w.set_skill(slice(None), Skill.FLOCK)
        return w

    a = build()
    a.step(503)  # mid skill period
    snap = a.snapshot()
    a.step(1000)
    b = build()
    b.restore(snap)
    b.step(1000)
    for k, v in a.agent_state().items():
        assert np.array_equal(v, b.agent_state()[k]), k


# ---- round trips through a fresh process (tests/scripts/roundtrip.py) -----------------------------------------
def diff(a, b, path=""):
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k not in a or k not in b:
                out.append(f"{path}/{k}: only in {'first' if k in a else 'second'}")
            else:
                out += diff(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} vs {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            out += diff(x, y, f"{path}/{i}")
    elif a != b and not (isinstance(a, float) and isinstance(b, float) and np.isnan(a) and np.isnan(b)):
        out.append(f"{path}: {str(a)[:120]} vs {str(b)[:120]}")
    return out


def compare_states(d, case, ta, tb):
    ma, aa = pickle.load(open(d / f"{case}_{ta}.state", "rb"))
    mb, ab = pickle.load(open(d / f"{case}_{tb}.state", "rb"))
    bad = diff(ma, mb)
    bad += [k for k in sorted(set(aa) | set(ab)) if k not in aa or k not in ab or aa[k].shape != ab[k].shape
            or aa[k].tobytes() != ab[k].tobytes()]
    assert not bad, f"{case} state {ta} vs {tb}: {bad[:10]}"


def compare_records(d, case, ta, tb):
    bad = diff(json.loads((d / f"{case}_{ta}.json").read_text()), json.loads((d / f"{case}_{tb}.json").read_text()))
    assert not bad, f"{case} records {ta} vs {tb}: {bad[:10]}"


@pytest.mark.slow
@pytest.mark.parametrize("case", CASES)
def test_round_trip_fresh_process(case, tmp_path):
    for mode in ("full", "save", "resume"):
        run_python([ROUNDTRIP, case, mode, tmp_path], tmp_path)
    compare_states(tmp_path, case, "saved", "restored")
    compare_states(tmp_path, case, "full", "resume")
    compare_records(tmp_path, case, "full", "resume")
    for stem in ("births.jsonl", "generations.jsonl", "skills.jsonl"):
        full = tmp_path / f"{case}_full_{stem}"
        if full.exists():
            joined = (tmp_path / f"{case}_save_{stem}").read_text() + (tmp_path / f"{case}_resume_{stem}").read_text()
            assert full.read_text() == joined, f"{case} {stem}: full != saved + resumed"


@pytest.mark.slow
@pytest.mark.parametrize("case", CASES)
def test_round_trip_same_process(case, tmp_path):
    run_python([ROUNDTRIP, case, "full", tmp_path], tmp_path)
    run_python([ROUNDTRIP, case, "inproc", tmp_path], tmp_path)
    compare_states(tmp_path, case, "full", "inproc")
    compare_records(tmp_path, case, "full", "inproc")


# ---- scenario runs from the command line ---------------------------------------------------------------------
def murmind_run(scenario, out, *extra):
    return run_python(["-m", "murmind.cli", "run", EXAMPLES / "scenarios" / scenario, *extra, "--out", out, "--quiet"], out.parent)


def result(d):
    return {k: v for k, v in json.loads((d / "result.json").read_text()).items()
            if k not in ("wall_s", "realtime_factor", "resumed_from")}


def metrics(d):
    rows = [json.loads(line) for line in (d / "metrics.jsonl").read_text().splitlines() if line.strip()]
    return [{k: v for k, v in r.items() if k not in ("wall_s", "realtime_factor")} for r in rows]


@pytest.mark.slow
def test_scenario_resume_flocking(tmp_path):
    s = ["--set", "vars.n=200", "duration=10", "world.device=cpu", "record=null"]
    murmind_run("flocking.yaml", tmp_path / "plain", *s)
    murmind_run("flocking.yaml", tmp_path / "full", *s, 'checkpoint={"at":[5]}')
    murmind_run("flocking.yaml", tmp_path / "res", *s, 'checkpoint={"at":[5]}', "--resume",
                tmp_path / "full" / "checkpoints" / "t5.mckpt")
    assert result(tmp_path / "plain") == result(tmp_path / "full") and metrics(tmp_path / "plain") == metrics(tmp_path / "full")
    assert result(tmp_path / "full") == result(tmp_path / "res") and metrics(tmp_path / "full") == metrics(tmp_path / "res")


@pytest.mark.slow
def test_scenario_resume_informed_flock(tmp_path):
    s = ["--set", "vars.n=200", "vars.models=20", "duration=20", "world.device=cpu", "record=null", 'checkpoint={"every":10}']
    murmind_run("informed_flock.yaml", tmp_path / "full", *s)
    murmind_run("informed_flock.yaml", tmp_path / "res", *s, "--resume", tmp_path / "full" / "checkpoints" / "t10.mckpt")
    assert result(tmp_path / "full") == result(tmp_path / "res") and metrics(tmp_path / "full") == metrics(tmp_path / "res")
