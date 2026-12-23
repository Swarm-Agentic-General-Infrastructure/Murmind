"""Scenarios that ship inside the package: listed, loaded by name, identical to examples/scenarios, and never in
the way of a file of the same name."""
import json

import pytest

from _util import EXAMPLES
from murmind import cli, scenario, scenarios


def test_names_and_descriptions():
    names = scenarios.names()
    assert "flocking" in names
    for n in names:
        assert scenarios.find(n) is not None and scenarios.describe(n)
    assert scenarios.find("flocking.yaml") == scenarios.find("flocking")
    assert scenarios.find("nope") is None and scenarios.find("../flocking") is None


@pytest.mark.parametrize("name", scenarios.names())
def test_bundled_equals_examples(name):
    src = EXAMPLES / "scenarios" / scenarios.find(name).name
    if not src.exists():
        pytest.skip("no examples folder")
    assert scenarios.find(name).read_bytes() == src.read_bytes()
    for side in scenarios.DIR.iterdir():
        if side.suffix == ".txt":
            assert side.read_bytes() == (EXAMPLES / "scenarios" / side.name).read_bytes()


@pytest.mark.parametrize("name", scenarios.names())
def test_load_by_name_runs(name):
    small = {"vars.n": 60, "vars.models": 10} if name == "informed_flock" else {"vars.n": 60}
    sc = scenario.load(name, {**small, "world.device": "cpu", "duration": 1.0})
    assert sc.name == name and sc.source == str(scenarios.find(name))
    if sc.spec.generations is None and not sc.populations:
        r = sc.run()
        assert r["result"] is not None


def test_file_wins_over_bundled(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "flocking.yaml").write_text(json.dumps({"name": "mine", "world": {"half_size": 5.0, "device": "cpu"},
                                                       "duration": 1.0, "agents": [{"count": 5}]}))
    assert scenario.load("flocking.yaml").name == "mine"
    assert scenario.load("flocking").name == "flocking"


def test_unknown_name():
    with pytest.raises(FileNotFoundError, match="bundled"):
        scenario.load("no_such_scenario")
    with pytest.raises(FileNotFoundError):
        scenario.load("missing/flocking.yaml")


def test_cli_scenarios(capsys):
    assert cli.main(["scenarios"]) == 0
    out = capsys.readouterr().out
    assert all(n in out for n in scenarios.names())
    assert cli.main(["validate", "flocking", "--set", "vars.n=100"]) == 0
