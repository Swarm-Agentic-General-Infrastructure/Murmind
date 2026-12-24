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
