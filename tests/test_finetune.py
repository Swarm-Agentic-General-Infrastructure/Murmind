"""Fine-tuning data (mock model, CPU): dataset rows with tools and images, the scenario `models` section, fast-mode
rollouts with per-agent tools, playbooks, images and scheduled model switches, share_skill in the tools, situations
replayed exactly, and a checkpoint across a scheduled switch."""
import json
import os

import numpy as np
import pytest

from _util import EXAMPLES, run_python
from murmind import dataset, scenario
from murmind.records import DecisionLog

YAML = EXAMPLES / "finetune" / "features.yaml"


@pytest.fixture(autouse=True)
def _finetune_path(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLES / "finetune"))


@pytest.fixture
def sc():
    return scenario.load(YAML, {"world.device": "cpu"})


def test_dataset_tools_images():
    rows = [{"type": "tools", "key": "k1", "tools": [{"type": "function", "function": {"name": "explore"}}]},
            {"t": 1.0, "agent": 0, "id": 0, "event": {}, "prompt": "p",
             "answer": '{"content": "", "tool_calls": [{"name": "explore", "arguments": "{\\"timeout\\": 3}"}]}',
             "error": None, "messages": [{"role": "user", "content": "p"}], "tools": "k1",
             "images": ["data:image/png;base64,AAAA"]},
            {"t": 2.0, "agent": 1, "id": 1, "event": {}, "prompt": "q", "answer": "{}", "error": None, "images": 2}]
    recs = dataset.join(rows)
    assert recs[0]["tools"] == rows[0]["tools"]
    t = dataset.trl(dataset.sft(recs))
    assert t[0]["completion"][0]["tool_calls"][0]["function"] == {"name": "explore", "arguments": {"timeout": 3}}
    assert t[0]["prompt"][-1]["content"][1] == {"type": "image"} and t[0]["images"] == rows[1]["images"]
    assert t[1] == {"prompt": [{"role": "user", "content": "q"}], "completion": [{"role": "assistant", "content": "{}"}],
                    "meta": t[1]["meta"]}
    assert dataset.model_input(recs[0], images="openai")[-1]["content"][1]["image_url"]["url"].startswith("data:")
    with pytest.raises(ValueError):
        DecisionLog(None, images="files")  # files without a folder


@pytest.mark.parametrize("bad,msg", [([{"agents": ["nope"], "model": "x"}], "no group"), ([{"pending": "keep"}], "pending")])
def test_models_section_rejected(bad, msg):
    with pytest.raises(scenario.ScenarioError) as e:
        scenario.load(YAML, {"models": bad})
    assert msg in str(e.value)


def test_fast_mode_rollouts(sc, tmp_path):
    from murmind.finetune import Rollouts

    eps = [Rollouts(sc, [0], seconds=24, log_dir=str(tmp_path / f"ro{k}")).run() for k in range(2)]

    def strip(xs):
        return [{k: v for k, v in x.items() if k != "images"} for x in xs]

    assert strip(eps[0]) == strip(eps[1]), "fast mode rollouts differ"
    assert [[os.path.basename(p) for p in x["images"]] for x in eps[0]] == \
        [[os.path.basename(p) for p in x["images"]] for x in eps[1]]
    s = eps[0]
    assert all(x["timing"] == {"mode": "fast", "latency": {"kind": "fixed", "seconds": 1.5}} for x in s)
    assert all(os.path.exists(p) for x in s for p in x["images"])
    path = tmp_path / "ro0" / "decisions_seed0.jsonl"
    recs = dataset.load(str(path))
    model = [r for r in recs if dataset.is_model(r)]
    for r in model:
        names = [t["function"]["name"] for t in r["tools"]]
        assert ("search_and_pick" in names) == (r["agent"] % 2 == 0), (r["agent"], names)
        assert "read_skill" in names
        if r["t"] < 20:
            assert r["model"] == ("mock-lora-v1" if r["agent"] < 4 else "mock"), (r["agent"], r["t"], r["model"])
    assert any(r["t"] > 22 and r["model"] == "mock-lora-v1" and r["agent"] >= 4 for r in model), "scheduled switch"
    read = [r for r in model if r.get("playbook_text")]
    assert read, "no playbook read"
    assert "send a short message with where you found it" in dataset.model_input(read[0])[-1]["content"][0]["text"]
    assert "share_finds" in dataset.model_input(model[0])[0]["content"]  # offered in the system message
    rows = dataset.trl(dataset.sft(recs))
    assert len(rows) == len(model) and all("tools" in r and r["images"] for r in rows)
    assert sum(r["prompt"][-1]["content"][-1] == {"type": "image"} for r in rows) == len(rows)
    dataset.load_images(rows[0]["images"])
    assert sum(1 for line in open(path) if '"type": "tools"' in line) == 2  # two tool sets, each written once


def test_share_skill_in_tools():
    from murmind.finetune import Rollouts

    ro = Rollouts(scenario.load(YAML, {"world.device": "cpu", "libraries.transfer": {}}), [0], seconds=12, images="count")
    for x in ro.run():
        names = [t["function"]["name"] for t in x["tools"]]
        assert ("share_skill" in names) == (x["agent"] % 2 == 0 and "search_and_pick" in names), (x["agent"], names)
    assert any("share_skill" in [t["function"]["name"] for t in r["tools"]]
               for r in dataset.trl(dataset.sft(ro.episodes[0]["records"])))


@pytest.mark.slow
@pytest.mark.parametrize("agent,at", [(3, 12.0), (6, 24.0)])
def test_situation_replays_exactly(agent, at, tmp_path):
    from murmind.finetune import Scorer, Situations, _build, advance

    sc_i = scenario.load(YAML, {"world.device": "cpu", "cognition.log": {"images": "inline"}})
    sit = Situations.collect(sc_i, [0], times=[at], agents=[agent], others="keep")
    sit.save(str(tmp_path / "sit"))
    sit = Situations.load(str(tmp_path / "sit"))
    st = sit.items[0]
    assert st.tools and len(st.images) == 1 and st.prompt[-1]["content"][-1] == {"type": "image"}
    live = _build(sc_i, 0)
    log = live.fresh_log()
    advance(live.world, st.time + 3.0)
    ans = [r["answer"] for r in dataset.join(log.rows) if r["agent"] == agent and dataset.is_model(r)
           and dataset.model_input(r) == st.prompt]
    assert len(ans) == 1
    res = Scorer(sc_i, sit, others="keep", horizon=5.0).simulate(st, ans[0])
    assert res.matched and res.record["answer"] == ans[0]
    w = res.run.world
    ref = _build(sc_i, 0)
    ref.fresh_log("count")
    advance(ref.world, w.tick / w.cfg.physics_hz)
    assert ref.world.tick == w.tick
    for k in ("pos", "vel", "heading"):
        assert np.array_equal(getattr(w, k).numpy(), getattr(ref.world, k).numpy()), k
    assert res.run.cognition.memory == ref.cognition.memory


@pytest.mark.slow
def test_checkpoint_across_scheduled_switch(tmp_path):
    base = ["-m", "murmind", "run", YAML, "--set", "world.device=cpu"]
    run_python([*base, "checkpoint.at=[15]", "--out", tmp_path / "full"], tmp_path)
    run_python([*base, "--out", tmp_path / "res", "--resume", tmp_path / "full" / "checkpoints" / "t15.mckpt"], tmp_path)
    for f in ("metrics.jsonl", "decisions.jsonl"):
        assert (tmp_path / "full" / f).read_text() == (tmp_path / "res" / f).read_text(), f
    assert json.loads((tmp_path / "full" / "result.json").read_text())
