"""Staged training: an isolated individual pool, then groups joined one at a time by newcomers from the pool."""
import json
from pathlib import Path

import numpy as np
import pytest

from murmind import skillkit
from murmind.skilllearn.phases import skill_categories
from murmind.stages import Stages, StageError, group_holds, plateau, sample_members

STAGED = Path(__file__).resolve().parents[1] / "examples" / "skill_evolution" / "staged.yaml"


def test_end_conditions_and_sampling():
    assert not plateau([1, 2, 3], 2) and plateau([1, 4, 3, 2], 2) and not plateau([1, 4, 3, 5], 2)
    rows = [{"delivered": 1, "bad_share": 0.0, "diversity": {"genotypes": 3}}]
    assert group_holds({"at_most": {"bad_share": 0.1}, "at_least": {"diversity.genotypes": 2}}, rows)
    assert not group_holds({"at_least": {"call_interval_s": 10}}, rows)  # missing: not reached
    pool = [{"library": [], "score": 1.0}, {"library": ["deliver"], "score": 0.0}, {"library": [], "score": 0.5}]
    two = sample_members(pool, 2, "diverse", np.random.default_rng(0))
    assert [m["score"] for m in two] == [1.0, 0.0]  # the best, then the most different
    assert len(sample_members(pool, 5, "random", np.random.default_rng(0))) == 5
    with pytest.raises(StageError):
        sample_members(pool, 1, "nearest", np.random.default_rng(0))


def test_stage_file_checks():
    with pytest.raises(StageError):
        Stages({"scenario": "x.yaml", "stages": [{"name": "a", "agents": 2}, {"name": "b", "agents": 2,
                                                                              "join": {"from": "c"}}]})
    with pytest.raises(StageError):
        Stages({"scenario": "x.yaml", "stages": [{"name": "a", "agents": 0}]})


def test_join_schedule_and_rules():
    s = Stages(STAGED, device="cpu")
    st = s.spec["stages"][1]
    sc, gi = s._scenario(st, 2, [20.0])
    g = sc.spec.agents[gi]
    assert (g.count, g.alive) == (3, 2)
    spawn = [a for a in sc.spec.schedule if a.do == "spawn"]
    assert len(spawn) == 1 and spawn[0].at == 20.0 and spawn[0].options["count"] == 1
    iso = s._rules(s.spec["stages"][0])
    assert iso.forbidden == {"social"} and iso.allowed == {"core", "environment"}
    grp = s._rules(st)
    assert grp.allowed == {"environment", "social"} and not grp.forbidden


@pytest.mark.slow
def test_staged_foragers(tmp_path):
    ov = {"set.duration": 20, "stages.0.agents": 4, "stages.0.max_rounds": 2, "stages.1.max_rounds": 2,
          "stages.1.join.every_s": 5, "stages.2.agents": 4, "stages.2.max_rounds": 1, "stages.2.join.every_s": 5}
    out = Stages(STAGED, ov, tmp_path, device="cpu").run()
    assert [r["stage"] for r in out["stages"]] == ["individual", "group_3", "group_6"]
    ind = json.loads((tmp_path / "0_individual" / "stage.json").read_text())
    assert len(ind["members"]) == 4 and ind["rules"]["forbidden"] == ["social"]
    for m in ind["members"]:
        for name in m["library"]:
            assert name not in skillkit.REGISTRY or "social" not in skill_categories(name)
    g3 = json.loads((tmp_path / "1_group_3" / "stage.json").read_text())
    assert [m.get("joined") for m in g3["members"]] == ["group_3"] * 3
    g6 = json.loads((tmp_path / "2_group_6" / "stage.json").read_text())
    assert [m.get("joined") for m in g6["members"]] == ["group_3"] * 3 + ["group_6"]  # carried, then a newcomer
    lines = (tmp_path / "1_group_3" / "generations.jsonl").read_text().splitlines()
    assert len(lines) == g3["rounds"] and "call_interval_s" in json.loads(lines[0])
