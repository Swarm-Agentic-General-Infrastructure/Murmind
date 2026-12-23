"""Checkpoint round trips: run T uninterrupted vs run T/2, save, restore in a fresh process, run T/2.

    python roundtrip.py <case> full|save|resume|inproc <dir>

Cases: forage (objects grown and removed, regions, home vector with drift, rule controller as extra),
eco (random field, Lifecycle, proprio and home drift, a reseed before the checkpoint),
model (model foragers in fast mode, RecordedLatency, per-agent SkillLibraries, generations every W seconds),
births (model controllers in an ecology: deaths, Lifecycle births, kills from the script),
model_tr and births_tr (the same with skill transfer between neighbors).
`full` writes <dir>/<case>_full.{state,json}; `save` writes the checkpoint and its records; `resume` writes
<dir>/<case>_resume.{state,json}; `inproc` runs to T, goes back to T/2 in the same process and runs to T again.
tests/test_checkpoint.py compares them.
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

TREE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TREE / "examples/foraging"))
sys.path.insert(0, str(TREE / "examples/skill_evolution"))

import warp as wp  # noqa: E402

from murmind import checkpoint  # noqa: E402

wp.config.quiet = True

CASE, MODE, OUT = sys.argv[1], sys.argv[2], Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)


class Extra:
    """User-side state as an `extra` entry: attributes listed in `keys`, arrays and plain values."""

    def __init__(self, obj, keys, fix=None):
        self.obj, self.keys, self.fix = obj, keys, fix

    def state_dict(self):
        out = {}
        for k in self.keys:
            v = getattr(self.obj, k)
            out[k] = v.bit_generator.state if isinstance(v, np.random.Generator) else v
        return out

    def load_state_dict(self, d):
        for k in self.keys:
            v = getattr(self.obj, k)
            if isinstance(v, np.random.Generator):
                v.bit_generator.state = d[k]
            elif isinstance(v, np.ndarray):
                setattr(self.obj, k, np.asarray(d[k], v.dtype))
            else:
                setattr(self.obj, k, d[k])
        if self.fix:
            self.fix(self.obj)


class Driver:
    """Host-side loop state of the test (what a user's script keeps)."""

    def __init__(self):
        self.t_marks = {}


# ---- case: foraging with objects, regions, home vector ---------------------------------------------------
def build_forage():
    import rules  # noqa: F401  (registers the rule controllers)
    from murmind.bench.foraging import CONTROLLERS, Foraging, build_scene

    p = dict(Foraging.defaults)
    p.update(controller="fidelity", n=40, seeds=60, half_size=10.0, heavy_fraction=0.2, carriers=2, odometry_drift=0.05,
             decide_every=0.5, cuda_graph=False)
    scene = build_scene(p, 3, "cpu")
    ctrl = CONTROLLERS["fidelity"](scene, p, 3)
    w = scene.world
    every = max(1, int(round(p["decide_every"] * w.cfg.physics_hz / w.ticks_per_skill))) * w.ticks_per_skill
    hz = w.cfg.physics_hz
    rng_events = {int(10 * hz): "add", int(25 * hz): "remove", int(40 * hz): "add"}

    def tick_hook():
        ev = rng_events.get(w.tick)
        if ev == "add":  # storage grows past its capacity (60 -> 120)
            r = np.random.default_rng(w.tick)
            w.add_objects(r.uniform(-8, 8, (70, 2)), radius=0.1, mass=2.0, friction=0.08)
        elif ev == "remove":
            alive = np.flatnonzero(w.objects.alive.numpy())
            w.remove_objects(alive[::7])
        if w.tick % every == 0:
            ctrl()

    extra = {"ctrl": Extra(ctrl, ["rng", "state", "since", "site", "site_seeds", "best", "best_t"]),
             "scene": Extra(scene, ["messages"])}

    def records():
        return {"regions_log": scene.regions.log(), "delivered": scene.regions.delivered(),
                "deliveries": scene.regions.deliveries().tolist(), "events": w.events, "messages": scene.messages}

    return w, tick_hook, extra, records, 60.0


# ---- case: ecology + Lifecycle -----------------------------------------------------------------------------
def build_eco():
    from murmind import AgentSpec, Skill, World, WorldConfig
    from murmind.ecology import EcologyConfig, random_resources
    from murmind.environment import Environment
    from murmind.evolution import Lifecycle, forage_genome
    from murmind.sensors import HomeVector
    from murmind.sensors.proprio import Proprioception

    rng = np.random.default_rng(0)
    g = forage_genome(0.05)
    res = random_resources(15, 1500, 6, 30, seed=0)
    n = 500
    w = World(WorldConfig(half_size=15, seed=0, device="cpu", ecology=EcologyConfig(), cuda_graph=False),
              AgentSpec(pos=rng.uniform(-14, 14, (n, 2))), Environment(resources=res))
    p = np.zeros((n, 8), np.float32)
    p[:200] = g.random(200, rng)
    w.assign_skills(np.full(n, int(Skill.FORAGE)), p)
    w.kill(np.arange(200, n))
    w.add_sensor(HomeVector((0.0, 0.0), drift=0.1, beacon_range=2.0, home_radius=2.0))
    w.add_sensor(Proprioception(gyro_noise=0.01, gyro_drift=0.01, vel_noise=0.02))
    life = Lifecycle(w, g, seed=0, log_path=str(OUT / f"eco_{MODE}_births.jsonl"))
    hz = w.cfg.physics_hz

    def tick_hook():
        if w.tick == int(10 * hz):
            w.reseed(7)  # the checkpoint is of a reseeded world

    def records():
        life._log.flush()
        return {"stats": life.stats(), "births": life.births, "events": w.events}

    return w, tick_hook, {}, records, 60.0


# ---- case: model foragers, fast mode, per-agent skill libraries --------------------------------------------
GEN_S = 12.0


def build_model(transfer=False):
    import foragers
    from murmind.bench.foraging import Foraging, build_scene
    from murmind.inference import FunctionBackend, RecordedLatency
    from murmind.records import DecisionLog
    from murmind.skilllearn import Chain, Forget, SkillLibraries, Summarize, Tournament

    p = dict(Foraging.defaults)
    p.update(controller="evolving", n=30, seeds=80, half_size=10.0, distribution="clustered", decide_every=0.25,
             cuda_graph=False)
    from skill_evolution import nest_radius

    lat = RecordedLatency([0.5, 1.0, 1.5, 2.0, 3.0], seed=5)
    backend = FunctionBackend(foragers.mock_model(nest_radius(p["n"]), p["half_size"]), max_concurrency=4, model="mock",
                              latency=lat)
    libs = SkillLibraries(p["n"], foragers.BASE, max_skills=6, memory=2, seed=11,
                          operators=[Forget(after=2), Summarize(p=1.0), Chain(p=1.0)],
                          log_path=str(OUT / f"model_{MODE}_generations.jsonl"), tree_path=str(OUT / f"model_{MODE}_skills.jsonl"))
    log = DecisionLog(None, observations=False, meta={"scene": {"task": "foraging"}})
    tr = None
    if transfer:
        from murmind.skilllearn import ModelShares, Periodic, Probability, SkillTransfer

        tr = SkillTransfer(libs, triggers=[ModelShares(), Periodic(every=3.0, pick="random")], accept=Probability(0.7),
                           seed=3, score=lambda a: float(a % 5))
    foragers.CONFIG.update(backend=backend, libraries=libs, transfer=tr, log=log, heartbeat=20.0, encounter=0, pace=False)
    scene = build_scene(p, 4, "cpu")
    ctrl = foragers.EvolvingForagers(scene, p, 4)
    w = scene.world
    every = max(1, int(round(p["decide_every"] * w.cfg.physics_hz / w.ticks_per_skill))) * w.ticks_per_skill
    gen_ticks = int(GEN_S * w.cfg.physics_hz)
    drv = Driver()
    drv.row0 = 0
    drv.score0 = np.zeros(p["n"])
    drv.gens = []

    def tick_hook():
        if w.tick and w.tick % gen_ticks == 0:  # a generation boundary inside the run
            got = scene.regions.deliveries().astype(float)
            libs.observe(log.rows[drv.row0:])
            row = libs.record(metric={"delivered": scene.regions.delivered("nest")})
            row.pop("wall_s", None)
            drv.gens.append(row)
            libs.next_generation(got - drv.score0, Tournament(3))
            drv.row0, drv.score0 = len(log.rows), got
        if w.tick % every == 0:
            ctrl()

    mem = ctrl.memory  # shared with the controller's formatter: restored in place

    def fix(c):
        site = {int(a): tuple(v) for a, v in c.memory["site"].items()}
        c.memory = mem
        mem.clear()
        mem["site"] = site

    extra = {"ctrl": Extra(ctrl, ["memory", "saw", "held_before"], fix), "driver": Extra(drv, ["row0", "score0", "gens"])}

    def records():
        return {"rows": log.rows, "gens": drv.gens, "libs": libs.libs, "pool": sorted(libs.pool),
                "transfers": libs.transfers, "tr": None if tr is None else {k: v for k, v in tr.state_dict().items() if k != "rng"},
                "channel": ctrl.channel.stats,
                "regions_log": scene.regions.log(), "events": w.events, "stats": ctrl.cog.stats,
                "registry": __import__("murmind").skillkit.to_dict and list(__import__("murmind").skillkit.REGISTRY)}

    return w, tick_hook, extra, records, 5 * GEN_S


def build_births(transfer=False):
    """Model controllers in an ecology: GPU deaths, Lifecycle births (fresh minds), kills from the script."""
    import json as _json

    from murmind import AgentSpec, Skill, World, WorldConfig, skillkit
    from murmind.cognition import Cognition, CognitionConfig
    from murmind.comm import ChannelConfig, LocalChannel
    from murmind.ecology import EcologyConfig, random_resources
    from murmind.environment import Environment
    from murmind.evolution import Lifecycle, forage_genome
    from murmind.inference import Gateway, MockBackend, ModelController, ServerModel, default_prompt
    from murmind.records import DecisionLog

    rng = np.random.default_rng(1)
    g = forage_genome(0.05)
    n = 120
    w = World(WorldConfig(half_size=12, seed=1, device="cpu", ecology=EcologyConfig(base_cost=0.15), cuda_graph=False),
              AgentSpec(pos=rng.uniform(-11, 11, (n, 2)), k_nearest=7, sense_radius=3.0),
              Environment(resources=random_resources(12, 900, 5, 20, seed=1)))
    p = np.zeros((n, 8), np.float32)
    p[:] = g.random(n, rng)
    w.assign_skills(np.full(n, int(Skill.FORAGE)), p)
    w.kill(np.arange(50, n))
    life = Lifecycle(w, g, seed=1, reproduce_at=3.0, log_path=str(OUT / f"births_{MODE}_births.jsonl"))

    libs = tr = None
    if transfer:
        import re

        from murmind.skilllearn import LeastRecentlyUsed, ModelShares, Periodic, SkillLibraries, SkillProposal, SkillTransfer

        libs = SkillLibraries(n, ["forage", "stop"], operators=[], max_skills=2, seed=2,
                              tree_path=str(OUT / f"births_tr_{MODE}_tree.jsonl"))
        names = [libs.adopt(SkillProposal("preset", f"flock_rt{k}", "flock", {"base": "flock", "values": {"align": 1.0 + k}}),
                            0, "test") for k in range(3)]
        for a in range(0, 50, 7):
            libs.add(a, names[a % 3])
        tr = SkillTransfer(libs, triggers=[ModelShares(), Periodic(every=2.0, pick="newest")], accept=LeastRecentlyUsed(),
                           cooldown=0.5)
        libs.attach(life)
    share_re = re.compile(r'"shareable":\["([a-z0-9_]+)"') if transfer else None

    def answer(prompt):
        k = len(prompt) % 3
        call = [{"skill": "forage", "args": {}}, {"skill": "stop", "args": {}, "timeout": 1.0},
                {"skill": "forage", "args": {}}][k]
        out = {"skill_calls": [call], "messages": [{"to": None, "text": f"m{k}"}], "memory_update": {"k": k}}
        m = share_re.search(prompt) if share_re else None
        if m and k == 0:
            out["share_skill"] = [{"skill": m.group(1)}]
        return _json.dumps(out)

    gw = Gateway(MockBackend(answer, ServerModel(replicas=1, decode_step_s=0.05)), time_scale=1.0)
    ctrl = ModelController(gw, lambda i, e, o: default_prompt(i, e, o, "sys"), max_tokens=32)
    log = DecisionLog(None, observations=False)
    cog = Cognition(w, [(np.arange(n), ctrl)], CognitionConfig(heartbeat=1.5, cooldown=0.3), gateway=gw,
                    channel=LocalChannel(n, ChannelConfig(range=3.0, delay=0.2), seed=1), log=log, max_speed=0.6,
                    skill_defaults={"forage": skillkit.get("forage").row()},
                    offer=libs.offer if libs is not None else None, transfer=tr)
    hz = w.cfg.physics_hz

    def tick_hook():
        if w.tick in (int(7 * hz), int(16 * hz), int(23 * hz)):  # kills from the script (as a scenario failure would)
            al = np.flatnonzero(w.alive.numpy())
            w.kill(al[: 5])

    def records():
        life._log.flush()
        return {"rows": log.rows, "stats": cog.stats, "births": life.births, "deaths": life.deaths_seen, "events": w.events,
                "memory": cog.memory, "libs": None if libs is None else libs.libs,
                "transfers": None if libs is None else libs.transfers, "channel": cog.channel.stats}

    return w, tick_hook, {}, records, 30.0


BUILD = {"forage": build_forage, "eco": build_eco, "model": build_model, "births": build_births,
         "model_tr": lambda: build_model(True), "births_tr": lambda: build_births(True)}


def run(w, hook, end_tick):
    while w.tick < end_tick:
        hook()
        w.step(1)


def strip(x):
    """Leave out wall-clock values: backend stall and wall latencies, proposal time stamps, and the latency of an
    answer that has arrived but not landed (the server's wall time until the declared latency replaces it)."""
    if isinstance(x, dict):
        drop = {"stall", "latencies", "wall_latency"}
        if "request" in x and "finish_time" in x and not np.isfinite(x["finish_time"]):
            drop.add("latency")
        out = {k: strip(v) for k, v in x.items() if k not in drop}
        if isinstance(out.get("provenance"), dict):
            out["provenance"].pop("time", None)
        return out
    if isinstance(x, list):
        return [strip(v) for v in x]
    return x


def dump(w, extra, records, tag):
    if tag in ("full", "resume", "inproc"):  # records first: reading them may move device logs to the host (Regions.log)
        (OUT / f"{CASE}_{tag}.json").write_text(json.dumps(records(), default=str, sort_keys=True))
    meta, arrays = checkpoint.state(w, extra)
    with open(OUT / f"{CASE}_{tag}.state", "wb") as f:
        pickle.dump((strip(meta), arrays), f)


def main():
    w, hook, extra, records, seconds = BUILD[CASE]()
    total = int(round(seconds * w.cfg.physics_hz))
    half = total // 2 // w.ticks_per_skill * w.ticks_per_skill + 3  # mid skill period on purpose
    ck = OUT / f"{CASE}.mckpt"
    if MODE == "full":
        run(w, hook, total)
        dump(w, extra, records, "full")
    elif MODE == "save":
        run(w, hook, half)
        w.save(ck, extra)
        dump(w, extra, records, "saved")
    elif MODE == "resume":
        w.restore(ck, extra)
        dump(w, extra, records, "restored")
        run(w, hook, total)
        dump(w, extra, records, "resume")
    elif MODE == "inproc":  # fork in the same process: run on past T/2 to T, go back to T/2, run to T again
        run(w, hook, half)
        snap = checkpoint.snapshot(w, extra)
        run(w, hook, total)
        w.restore(snap, extra)
        run(w, hook, total)
        dump(w, extra, records, "inproc")
    print(CASE, MODE, "tick", w.tick, "time", round(w.time, 2))


main()
