"""Every major example runs at a tiny size on CPU, twice, in fresh processes: both runs complete and give the same
output (printed JSON lines and written files), wall-clock values aside."""
import pytest

from _util import EXAMPLES, json_lines, run_python

# name: (script, arguments, output files, slow)
CASES = {
    "flocking": ("flocking/flocking.py", ["--n", "200", "--seconds", "5", "--report-every", "1", "--out", "flock.jsonl"],
                 ["flock.jsonl"], False),
    "informed_flock": ("informed_flock/informed_flock.py", ["--n", "200", "--models", "20", "--seconds", "20",
                                                            "--out", "inf.jsonl", "--log", "inf_log.jsonl"],
                       ["inf.jsonl", "inf_log.jsonl"], False),
    "evolution": ("evolution/evolution.py", ["--n-max", "300", "--n0", "100", "--half", "15", "--total", "1500",
                                             "--minutes", "0.5", "--report-every", "10", "--out", "evo.jsonl",
                                             "--births", "births.jsonl"],
                  ["evo.jsonl", "births.jsonl"], False),
    "transport": ("transport/transport.py", ["--n", "60", "--objects", "6", "--carriers", "1", "2", "--seconds", "10",
                                             "--out", "transport.jsonl"], ["transport.jsonl"], False),
    "learned_skill": ("rl/learned_skill.py", ["--n", "30", "--half", "8", "--horizon", "10", "--iterations", "2",
                                              "--pairs", "2", "--seconds", "10", "--out", "ls"],
                      ["ls/gather.policy.json", "ls/skills.jsonl"], False),
    "vlm_camera": ("sensors/vlm_camera.py", ["--n", "60", "--models", "4", "--seconds", "5", "--half", "8", "--size", "16",
                                             "--figure", ""], [], False),
    "foraging": ("foraging/foraging.py", ["--controllers", "random", "fidelity", "--clustering", "0.5", "--n", "20",
                                          "--seeds", "1", "--seconds", "20", "--set", "seeds=60", "half_size=8",
                                          "--out", "forage.jsonl"], ["forage.jsonl"], True),
    "skill_evolution_mock": ("skill_evolution/skill_evolution.py", ["--generations", "2", "--n", "20", "--seeds", "60",
                                                                    "--half-size", "8", "--seconds", "20", "--out", "se",
                                                                    "--keep-logs"],
                             ["se/generations.jsonl", "se/skills.jsonl", "se/summary.json"], True),
    "skill_evolution_primitive": ("skill_evolution/continuous.py", ["--controller", "primitive", "--n", "30", "--seeds", "150",
                                                                    "--half-size", "10", "--clusters", "3", "--lifespan", "40",
                                                                    "--window", "30", "--hours", "0.025", "--replace",
                                                                    "--value-forget", "--value-min", "2", "--regrow", "0.05",
                                                                    "--keep-logs", "1", "--out", "sp"],
                                  ["sp/generations.jsonl", "sp/skills.jsonl", "sp/births.jsonl", "sp/deliveries.jsonl"], True),
    "skill_learning_composite": ("skill_learning/skill_learning.py", ["composite", "--seconds", "20", "--seeds", "1",
                                                                      "--library", "lib.jsonl"], ["lib.jsonl"], True),
    "skill_learning_playbook": ("skill_learning/skill_learning.py", ["playbook", "--seconds", "20", "--seeds", "1",
                                                                     "--library", "pb.jsonl", "--skills-dir", "skills"],
                                ["pb.jsonl"], True),
}

# values that differ between two runs: time stamps and temporary source paths of proposals and library entries
VOLATILE = {"time", "created", "t_wall", "sources"}  # sources: temporary file paths


def outputs(d, files):
    out = {}
    for f in files:
        p = d / f
        assert p.exists(), f"{f} was not written"
        out[f] = json_lines(p.read_text(), VOLATILE) if p.suffix in (".jsonl", ".json") else p.read_bytes()
        if p.suffix == ".json" and not out[f]:  # a multi-line JSON document
            import json

            out[f] = json_lines(json.dumps(json.loads(p.read_text())), VOLATILE)
    return out


def text_lines(stdout):
    """Printed lines that are not JSON and not Warp's start-up banner."""
    return [line for line in stdout.splitlines()
            if line.strip() and not line[0].isspace() and not line.startswith(("Warp ", "Module ", "{", "["))]


def run_twice(name, tmp_path):
    script, args, files, _ = CASES[name]
    if name == "vlm_camera":
        pytest.importorskip("PIL")
    got = []
    for tag in ("a", "b"):
        d = tmp_path / tag
        d.mkdir()
        stdout = run_python([EXAMPLES / script, *args, "--device", "cpu"], d)
        got.append((json_lines(stdout, VOLATILE), outputs(d, files), stdout))
    (sa, fa, raw), (sb, fb, _) = got
    assert raw.strip(), "no output"
    assert sa == sb, "printed JSON lines differ between two runs"
    if name == "vlm_camera":  # prints plain text
        assert text_lines(raw) and text_lines(raw) == text_lines(got[1][2])
    for f in files:
        assert fa[f] == fb[f], f"{f} differs between two runs"
    return got[0]


@pytest.mark.parametrize("name", [k for k, v in CASES.items() if not v[3]])
def test_example_reproducible(name, tmp_path):
    run_twice(name, tmp_path)


@pytest.mark.slow
@pytest.mark.parametrize("name", [k for k, v in CASES.items() if v[3]])
def test_example_reproducible_slow(name, tmp_path):
    run_twice(name, tmp_path)



@pytest.mark.slow
def test_continuous_checkpoint_resume(tmp_path):
    """skill_evolution/continuous.py (primitive controller, --replace --value-forget): a run that saves a checkpoint after
    every window, and a run resumed from its checkpoint halfway, write what a run that never saves writes."""
    script, args, files, _ = CASES["skill_evolution_primitive"]
    args = [x for x in args if x not in ("--keep-logs", "1")]
    h = args.index("--hours")
    del args[h:h + 2]
    files = [f for f in files if not f.endswith("births.jsonl")]  # a resumed run writes births_1.jsonl
    runs = {"plain": [["--hours", "0.05", "--checkpoint-every", "0"]],  # six windows of 30 s
            "saved": [["--hours", "0.05", "--checkpoint-every", "1e-9"]],  # a checkpoint after every window
            "resumed": [["--hours", "0.025", "--checkpoint-every", "1e-9"], ["--hours", "0.05", "--checkpoint-every", "0", "--resume"]]}
    got = {}
    for tag, steps in runs.items():
        d = tmp_path / tag
        d.mkdir()
        for extra in steps:
            run_python([EXAMPLES / script, *args, *extra, "--device", "cpu"], d)
        got[tag] = outputs(d, files)
    for f in files:
        assert got["saved"][f] == got["plain"][f], f"{f}: saving checkpoints changed the run"
        assert got["resumed"][f] == got["plain"][f], f"{f}: the resumed run differs"
