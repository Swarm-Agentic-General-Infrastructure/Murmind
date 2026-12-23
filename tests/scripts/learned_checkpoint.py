"""A checkpoint and a library with a learned skill, saved in one process and loaded in a fresh one.

    python learned_checkpoint.py save <dir>
    python learned_checkpoint.py restore <dir>     prints a JSON line with the checks
"""
import json
import sys
from pathlib import Path

import numpy as np
import warp as wp

wp.config.quiet = True

from murmind import AgentSpec, Skill, World, WorldConfig, skillkit  # noqa: E402
from murmind.learned import Policy, learned_skill  # noqa: E402
from murmind.sensors import Neighbors  # noqa: E402
from murmind.skillkit import Param  # noqa: E402

KEYS = ["neighbors:3", "self:nbr_count", "self:vel_body", "param:count", "sensor:neighbors.count"]
PARAMS = {"speed": Param(0.1, "max_speed", 0.5, "speed"), "count": Param(1, 8, 3, "int")}
TERM = [{"when": "self:nbr_count", "op": ">=", "value": "$count"}]


def build(seed=11, n=40):
    rng = np.random.default_rng(seed)
    w = World(WorldConfig(half_size=10, seed=seed, device="cpu"),
              AgentSpec(pos=rng.uniform(-8, 8, (n, 2)), k_nearest=7, sense_radius=3.0))
    w.set_skill(slice(None), Skill.FLOCK)
    w.add_sensor(Neighbors())
    return w


def save(out: Path):
    w = build()
    pol = Policy.init(KEYS, w, hidden=(8,), seed=1)
    learned_skill("gather", pol, PARAMS, "Move toward robots until you see count of them.", scale="$speed", termination=TERM)
    skillkit.preset("gather_fast", "gather", {"speed": 0.9}, "Gather quickly.", expose=["count"])
    skillkit.save_library(str(out / "lib.jsonl"), ["gather", "gather_fast"])
    w.step(10)
    w.set_skill(np.arange(20), "gather", {"speed": 0.5, "count": 6})
    w.step(30)
    w.save(out / "ck.mckpt")
    w.step(40)
    w.sync()
    np.save(out / "full.npy", w.pos.numpy())


def restore(out: Path):
    # the learned skill is not registered in this process: the checkpoint registers it with its id and policy
    w = build()
    w.restore(out / "ck.mckpt")
    w.step(40)
    w.sync()
    full = np.load(out / "full.npy")
    res = {"bitwise": full.tobytes() == w.pos.numpy().tobytes(), "restored_kind": skillkit.get("gather").kind}
    skillkit.unregister("gather", force=True)
    loaded = skillkit.load_library(str(out / "lib.jsonl"))
    res["loaded_kinds"] = [s.kind for s in loaded]
    res["registered"] = [skillkit.get(n).kind for n in ("gather", "gather_fast")]
    print(json.dumps(res))


if __name__ == "__main__":
    {"save": save, "restore": restore}[sys.argv[1]](Path(sys.argv[2]))
