"""Scenario keys: each one declared, built and run on CPU (with a plugin that registers a controller, an extension, a
placement, an event source and a latency by name), and misspelt or wrong ones rejected with a clear error."""
import json
import shutil

import pytest

from _util import DATA
from murmind import scenario, skillkit
from murmind.scenario import ScenarioError

BASE = {"world": {"half_size": 10.0, "device": "cpu"}, "duration": 2.0, "metrics": {"every": 1.0, "log": ["order"]},
        "agents": [{"name": "a", "count": 20, "placement": {"shape": "uniform", "extent": 0.5}}]}


def merge(d, **kw):
    out = json.loads(json.dumps(d))
    out.update(kw)
    return out


@pytest.fixture
def here(tmp_path):
    """Load a scenario from a file in a copy of tests/data/scenario_plugin (plugins and skill folders resolve there)."""
    d = tmp_path / "files"
    shutil.copytree(DATA / "scenario_plugin", d)

    def load(raw):
        p = d / "_s.json"
        p.write_text(json.dumps(raw))
        return scenario.load(p)

    return load


def test_objects_regions_placements_metrics(here):
    raw = merge(BASE, plugins=["zplug.py"], objects=[
        {"name": "seeds", "count": 30, "radius": 0.1, "placement": {"shape": "scatter", "clustering": 0.5, "clusters": 3}},
        {"name": "crates", "count": 3, "shape": "box", "size": [0.4, 0.2], "mass": [1.0, 2.0, 3.0], "type_id": 1,
         "placement": {"shape": "points", "points": [[1, 1], [2, 2], [3, 3]]}}],
        regions=[{"name": "nest", "radius": 2.0, "deliver": "count"}, {"name": "dock", "box": [5, 5, 8, 8], "types": [1]}],
        metrics={"every": 1.0, "log": [{"type": "deliveries", "objects": "seeds", "types": [0, 1]}, "holding", "order"]})
    raw["agents"][0]["placement"] = {"shape": "line", "gap": 0.4}
    r = here(raw).run(device="cpu")
    assert "delivered" in r["result"] and "carrying" in r["result"], r["result"]
    run = here(raw).build(write=False)
    assert list(run.objects) == ["seeds", "crates"] and len(run.objects["seeds"]) == 30
    assert run.world.objects.mass.numpy()[30:33].tolist() == [1.0, 2.0, 3.0]
    assert abs(run.world.pos.numpy()[1, 0] - run.world.pos.numpy()[0, 0] - 0.4) < 1e-5  # placement from the plugin


def test_sunflower_and_distribution_placements():
    scenario.load(merge(BASE, agents=[{"count": 30, "placement": {"shape": "sunflower", "spacing": 0.5}}],
                        objects=[{"count": 40, "placement": {"shape": "distribution", "name": "power_law",
                                                             "keep_out": [[0, 0], 3.0]}}])).run(device="cpu")


def plugin_raw():
    raw = merge(BASE, plugins=["zplug.py"], extensions=[{"type": "counter", "start": 3}],
                skills={"playbooks": [{"name": "wait_for_goal", "description": "Wait.", "instructions": "Stay put."}],
                        "folders": ["skills"]},
                backends={"m": {"type": "function", "fn": {"ref": "murmind.bench.informed:mock_model"}, "latency": "fixed:0.5"}},
                cognition={"channel": {"type": "local", "range": 2.0}, "events": [{"type": "every_agent_once", "at": 0.5}],
                           "playbooks": "progressive", "playbook_keep": 2.0, "log": {"path": "d.jsonl", "observations": False}})
    raw["agents"][0]["controller"] = {"type": "goto", "x": 1.0, "y": 2.0}
    return raw


def test_registered_controller_extension_channel_events_playbooks(here):
    sc = here(plugin_raw())
    sc.run(device="cpu")
    assert "wait_for_goal" in skillkit.PLAYBOOKS and any("relay" in k for k in skillkit.PLAYBOOKS), list(skillkit.PLAYBOOKS)
    rn = sc.build(write=False)
    assert rn.extensions[0].n == 3 and rn.extensions[0].run is rn
    assert type(rn.cognition.channel).__name__ == "LocalChannel" and rn.cognition.channel.cfg.range == 2.0
    assert rn.cognition.cfg.playbooks == "progressive"


@pytest.mark.parametrize("lat,kind", [("fixed:0.5", "fixed"), ("tokens:0.3,0.01", "tokens"),
                                      ({"type": "half", "seconds": 0.25}, "half"), (2, "fixed")])
def test_latency_forms(here, lat, kind):
    raw = plugin_raw()
    raw["backends"]["m"]["latency"] = lat
    rn = here(raw).build(write=False)
    assert rn.backends["m"].latency.describe()["kind"] == kind
    rn.close()


def test_per_agent_models(here):
    raw = merge(BASE, backends={"m": {"type": "mock", "respond": {"call": "murmind.bench.informed:mock_model",
                                                                    "goal_radius": 3.0, "p_invalid": 0.0}}})
    raw["agents"][0]["controller"] = {"backend": "m", "model": "small", "name": "small"}
    raw["agents"][0]["subsets"] = [{"name": "big", "count": 5, "controller": {"backend": "m", "model": "large", "name": "large"}}]
    rn = here(raw).build(write=False)
    own = {c.name: ids for ids, c in [(rn.cognition.ctrl == k, c) for k, c in enumerate(rn.cognition.controllers)]}
    assert own["large"].sum() == 5 and own["small"].sum() == 15


def test_record_maps(here):
    here(merge(BASE, fields={"food": {"type": "uniform_resources", "total": 100.0}},
               record={"fps": 2, "maps": ["food"], "map_every": 2})).run(device="cpu")


def _model_agents():
    r = merge(BASE, backends={"m": {"type": "mock", "respond": {"ref": "x:y"}}})
    r["agents"][0]["controller"] = {"backend": "m"}
    return r


def _ctrl(c):
    r = merge(BASE)
    r["agents"][0]["controller"] = c
    return r


BAD = [
    ("unknown top-level key", merge(BASE, objcts=[]), "did you mean 'objects'"),
    ("unknown object key", merge(BASE, objects=[{"count": 2, "mas": 1}]), "did you mean 'mass'"),
    ("box without size", merge(BASE, objects=[{"count": 2, "shape": "box"}]), "a box needs size"),
    ("object shape", merge(BASE, objects=[{"count": 2, "shape": "ball"}]), "'ball'"),
    ("unknown placement", merge(BASE, objects=[{"count": 2, "placement": {"shape": "distribtion"}}]), "did you mean 'distribution'"),
    ("placement option", merge(BASE, objects=[{"count": 2, "placement": {"shape": "scatter", "clustring": 0.2}}]),
     "did you mean 'clustering'"),
    ("built-in placement option", merge(BASE, objects=[{"count": 2, "placement": {"shape": "uniform", "extnt": 0.2}}]),
     "did you mean 'extent'"),
    ("region deliver", merge(BASE, regions=[{"name": "n", "deliver": "take"}]), "'take'"),
    ("region twice", merge(BASE, regions=[{"name": "n"}, {"name": "n"}]), "used twice"),
    ("region key", merge(BASE, regions=[{"name": "n", "radus": 1}]), "did you mean 'radius'"),
    ("regions mapping key", merge(BASE, regions={"areas": [{"name": "n"}], "credit": 1}), "did you mean 'credit_window'"),
    ("extension name", merge(BASE, extensions=["countr"]), "no extension named 'countr'"),
    ("extension regions", merge(BASE, extensions=["regions"]), "`regions` section"),
    ("latency text", merge(BASE, backends={"m": {"type": "mock", "respond": {"ref": "x:y"}, "latency": "fixd:2"}}), ""),
    ("latency text (function backend)", merge(BASE, backends={"m": {"type": "function", "fn": {"ref": "x:y"},
                                                                     "latency": "fixd:2"}}), "cannot read latency"),
    ("latency name", merge(BASE, backends={"m": {"type": "function", "fn": {"ref": "x:y"}, "latency": {"type": "fixd"}}}),
     "did you mean 'fixed'"),
    ("event name", merge(BASE, cognition={"events": ["regons"]}), "did you mean 'regions'"),
    ("regions event without regions", merge(BASE, cognition={"events": ["regions"]}), "needs a regions section"),
    ("log key", merge(BASE, cognition={"log": {"pth": "x"}}), "did you mean 'path'"),
    ("channel type", merge(BASE, cognition={"channel": {"type": "locl"}}), "did you mean 'local'"),
    ("channel option", merge(BASE, cognition={"channel": {"type": "local", "rang": 2}}), "did you mean 'range'"),
    ("playbook key", merge(BASE, skills={"playbooks": [{"name": "p", "description": "d", "instruction": "i"}]}),
     "did you mean 'instructions'"),
    ("playbook folder", merge(BASE, skills={"folders": ["/nonexistent"]}), "no folder"),
    ("controller type", _ctrl({"type": "rul", "skill": "flock"}), "did you mean 'rule'"),
    ("controller key", _ctrl({"type": "rule", "skill": "flock", "speeed": 1}), "unknown key 'speeed'"),
    ("libraries without model controllers", merge(BASE, libraries={"base": ["flock"]}), "model controllers"),
    ("library base skill", merge(_model_agents(), libraries={"base": ["flok"]}), "did you mean 'flock'"),
    ("operator", merge(_model_agents(), libraries={"base": ["flock"], "operators": ["forgt"]}), "did you mean 'forget'"),
    ("operator option", merge(_model_agents(), libraries={"base": ["flock"], "operators": [{"type": "chain", "q": 1}]}),
     "has no option 'q'"),
    ("selection", merge(_model_agents(), libraries={"base": ["flock"], "selection": "tournment"}), "did you mean 'tournament'"),
    ("generations without libraries", merge(BASE, generations={"count": 2}), "needs a libraries section"),
    ("generations seed", merge(_model_agents(), libraries={"base": ["flock"], "score": {"type": "attribute", "name": "alive"}},
                               generations={"count": 2, "seed": "seed + gen"}), "unknown name 'gen'"),
    ("checkpoint time", merge(BASE, checkpoint={"at": [1.5]}), "multiple of metrics.every"),
    ("checkpoint in_flight", merge(BASE, checkpoint={"in_flight": "keep"}), "'keep'"),
    ("checkpoint key", merge(BASE, checkpoint={"evry": 1}), "did you mean 'every'"),
]


@pytest.mark.parametrize("raw,expect", [b[1:] for b in BAD], ids=[b[0] for b in BAD])
def test_rejected_with_a_clear_error(raw, expect):
    with pytest.raises(ScenarioError) as e:
        scenario.load(raw)
    assert expect in str(e.value)
