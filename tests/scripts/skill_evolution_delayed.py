"""examples/skill_evolution with the mock model behind random wall-clock delays.

    python skill_evolution_delayed.py <seed> <max delay [s]> <skill_evolution.py arguments...>
"""
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "examples" / "skill_evolution"))

import foragers  # noqa: E402
import skill_evolution  # noqa: E402

seed, delay = int(sys.argv[1]), float(sys.argv[2])
rnd = random.Random(seed)
orig = foragers.mock_model


def slow(nest, half):
    f = orig(nest, half)

    def g(req):
        time.sleep(rnd.random() * delay)
        return f(req)
    return g


foragers.mock_model = slow
sys.argv = ["skill_evolution"] + sys.argv[3:]
skill_evolution.main()
