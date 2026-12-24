"""Labels from later events: decisions marked by whether the same agent produced a matching event within a window
(strictly after, open windows unlabeled), the delay, a match rule, SFT and preference scores, the dataset command line."""
import json
import subprocess
import sys

from murmind import dataset


def test_label_decisions_by_later_events(tmp_path):
    rows = [{"t": t, "agent": a, "id": k, "event": {}, "prompt": "p", "answer": "{}", "error": None}
            for k, (a, t) in enumerate([(0, 1.0), (0, 5.0), (1, 1.0), (1, 9.5)])]
    ev = tmp_path / "deliveries.jsonl"
    ev.write_text("".join(json.dumps(x) + "\n" for x in [{"t": 3.0, "agent": 0, "n": 1}, {"t": 10.0, "agent": 2, "n": 1},
                                                         {"t": 1.0, "agent": 1, "n": 1}]))
    recs = dataset.label(dataset.join(rows), str(ev), window=3.0)
    assert [r["later"]["hit"] for r in recs] == [True, False, False, None]  # strictly after; the last one's window is open
    assert recs[0]["later"]["delay"] == 2.0 and recs[1]["later"]["delay"] is None
    s = dataset.sft(recs, keep=dataset.hit)
    assert len(s) == 1 and s[0]["meta"]["later"]["hit"] is True
    assert [dataset.hit_score(r) for r in recs] == [1.0, 0.0, 0.0, 0.0]
    only2 = dataset.label(dataset.join(rows), str(ev), window=3.0, match=lambda e: e["agent"] != 0, key="y")
    assert only2[0]["y"]["hit"] is False and "later" not in only2[0]
    log = tmp_path / "d.jsonl"
    log.write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = tmp_path / "sft.jsonl"
    subprocess.run([sys.executable, "-m", "murmind.dataset", "sft", str(log), "--events", str(ev), "--event-window", "3",
                    "--keep", "hit", "--out", str(out)], check=True, capture_output=True)
    assert [json.loads(x)["meta"]["id"] for x in open(out)] == [0]
    assert "later" not in dataset.sft(dataset.join(rows))[0]["meta"]  # unlabeled rows as before


def test_slot_reused_by_a_newborn(tmp_path):
    # slot 0 dies and a refill takes it: the newborn's delivery must not label its predecessor's decisions
    import numpy as np

    from murmind import AgentSpec, Skill, World, WorldConfig
    from murmind.agents import Decision, RuleController, SkillCall
    from murmind.cognition import Cognition, CognitionConfig
    from murmind.evolution import Genome, Lifecycle
    from murmind.records import DecisionLog

    w = World(WorldConfig(half_size=12.0, seed=0, device="cpu"), AgentSpec(pos=np.array([[0, 0], [3, 0], [0, 3], [3, 3.0]])))
    w.set_skill(slice(None), Skill.FLOCK)
    lc = Lifecycle(w, Genome([], [], [], []), skill="flock", ready=lambda w: np.zeros(w.n, bool), population="fixed",
                   seed=0, log_path=str(tmp_path / "births.jsonl"))
    log = DecisionLog(None)
    cog = Cognition(w, [(np.arange(4), RuleController(lambda a, ev, obs: Decision([SkillCall("stop")])))],
                    CognitionConfig(heartbeat=1.0), log=log)
    w.step(int(2.2 * w.cfg.physics_hz))
    w.kill([0])
    w.step(lc.every)
    t_born = w.time
    w.step(int(2.2 * w.cfg.physics_hz))
    lc.close()
    cog.close()
    rows = [r for r in log.rows if r.get("type") is None and r["agent"] == 0]
    old = [r for r in rows if "born" not in r]
    new = [r for r in rows if "born" in r]
    assert old and new and all(abs(r["born"] - t_born) < 0.6 and r["t"] >= r["born"] for r in new), rows
    assert all("born" not in r for r in log.rows if r.get("agent") in (1, 2, 3))  # slots without a birth as before
    x = new[0]["t"] + 0.5  # the newborn delivers
    ev = [{"t": x, "agent": 0}]
    recs = dataset.label(dataset.join(log.rows), ev, window=30.0, horizon=60.0)
    mine = {r["id"]: r["later"]["hit"] for r in recs if r["agent"] == 0}
    assert all(mine[r["id"]] is False for r in old) and mine[new[0]["id"]] is True
    # the same from the birth log alone, decisions without `born` (as in a log written before births were recorded)
    births = dataset.read_events(str(tmp_path / "births.jsonl"))
    plain = [{k: v for k, v in r.items() if k != "born"} for r in rows]
    lab = dataset.Later(ev, window=30.0, horizon=60.0, births=births)
    assert [lab(r) for r in plain[:len(old)]] == [False] * len(old)
    # by the user's own key
    who = dataset.Later([{"t": x, "agent": 0, "life": 1}], window=30.0, horizon=60.0, who=lambda r: (r["agent"], r.get("life", 0)))
    assert who({"t": x - 1, "agent": 0}) is False and who({"t": x - 1, "agent": 0, "life": 1}) is True
