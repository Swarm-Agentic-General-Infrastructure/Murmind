"""Baseline foraging controllers for the `foraging` benchmark (murmind.bench.foraging).

Importing this module registers three controllers by name:

    random    random-walk foragers: search (Levy walk) -> pick_up -> carry_home -> release -> search
    fidelity  site fidelity and recruitment by local message (after Hecker and Moses' CPFA, without
              pheromones): a robot that found a seed remembers the spot in its home frame and, if it saw
              more seeds there, goes back after delivering and searches nearby. At the nest it tells
              the robots within radio range (range-and-bearing message: site x, y and how many seeds
              it saw); a searching robot that hears it goes to that site.
    model     the same behaviour written as a mock language model behind the inference gateway, driven
              by murmind.cognition (events: skill done or failed, seed in sight, message, delivery)

The rule controllers are vectorized over the swarm and decide every `decide_every` seconds from
local readings only: their own skill status, what they hold, the home vector (path integration),
the object sensor and the radio.
"""

from __future__ import annotations

import json

import numpy as np

from murmind import skillkit
from murmind.bench.foraging import register_controller

SEARCH, PICK, CARRY, TO_SITE, LOCAL, REST = range(6)


class RuleForagers:
    def __init__(self, scene, p: dict, seed: int, fidelity: bool, recruit_min: int = 2, p_follow: float = 1.0,
                 give_up: float = 30.0, patience: float = 10.0, rest: float = 5.0, walk_mu: float = 2.0,
                 walk_step: float = 1.0, local_step: float = 0.3):
        self.s, self.p, self.fidelity = scene, p, fidelity
        self.recruit_min, self.p_follow, self.give_up, self.patience, self.rest = recruit_min, p_follow, give_up, patience, rest
        w = scene.world
        n = w.n
        self.rng = np.random.default_rng(seed + 101)
        self.state = np.full(n, -1)
        self.since = np.zeros(n)
        self.site = np.zeros((n, 2), np.float32)
        self.site_seeds = np.zeros(n, int)
        self.best = np.full(n, np.inf)
        self.best_t = np.zeros(n)
        heavy = p["heavy_fraction"] > 0
        holders = int(p["carriers"]) if heavy else 1
        nest = scene.nest_radius
        self.tol = max(nest - 1.0, 0.5 * nest)  # drop the seed this far inside the nest edge
        sp = float(p["speed"])
        common = {"sense": p["sense_range"], "max_holders": holders, "min_home": nest}
        rows = {"search": ("search", {"speed": sp, "step": walk_step, "mu": walk_mu, "max_leg": p["half_size"], **common}),
                "local": ("search", {"speed": sp, "step": local_step, "mu": 3.0, "max_leg": 2.0, **common}),
                "pick": ("pick_up", {"speed": sp, "sense": p["sense_range"], "max_holders": holders,
                                     "prefer_held": 1.0 if heavy else 0.0, "min_home": nest}),
                "carry": ("carry_home", {"speed": sp, "tolerance": self.tol}),
                "release": ("release", {}),
                "site": ("go_to_site", {"x": 0.0, "y": 0.0, "speed": sp, "tolerance": 0.5}),
                "rest": ("explore", {"speed": sp, "step": 1.0, "mu": 3.0, "max_leg": 5.0})}
        self.ids = {k: skillkit.get(s).id for k, (s, _) in rows.items()}
        self.rows = {k: np.asarray(skillkit.get(s).row(v), np.float32) for k, (s, v) in rows.items()}
        self.width = max(len(r) for r in self.rows.values())

    def _assign(self, mask: np.ndarray, key: str, sk: np.ndarray, pr: np.ndarray) -> None:
        sk[mask] = self.ids[key]
        pr[mask] = 0.0
        r = self.rows[key]
        pr[mask, : len(r)] = r

    def __call__(self) -> None:
        s, w = self.s, self.s.world
        now = w.time
        st = w.status.numpy()
        held = w.objects.held.numpy()
        home = s.home.read("pos")
        dist = np.hypot(home[:, 0], home[:, 1])
        alive = w.alive.numpy() != 0
        state, old = self.state, self.state.copy()
        sk = w.skill.numpy().copy()
        cur = w.params.numpy()
        pr = np.zeros((w.n, max(self.width, cur.shape[1])), np.float32)
        pr[:, : cur.shape[1]] = cur
        holding = held >= 0
        first = state < 0
        state[first] = SEARCH

        # picked something up: remember the site and how many free seeds are in sight there
        got = holding & (state != CARRY)
        if got.any():
            ids, hold = s.objects.read("id"), s.objects.read("holders")
            free = ((ids >= 0) & (hold == 0)).sum(1)
            self.site[got] = home[got]
            self.site_seeds[got] = free[got]
            state[got] = CARRY
            self.best[got], self.best_t[got] = dist[got], now
        # carrying: done at home -> release; stuck (heavy seed, crowd) -> let go and rest
        carry = state == CARRY
        better = carry & (dist < self.best - 0.2)
        self.best[better], self.best_t[better] = dist[better], now
        stuck = carry & holding & (now - self.best_t > self.patience)
        state[stuck] = REST
        lost = carry & ~holding
        arrived = carry & holding & (old == CARRY) & (st == 1) & ~stuck
        # after the release (one decision later) the seed is delivered; decide where to go next
        dropped = lost & (old == CARRY) & (dist < s.nest_radius + 1.0)
        state[lost & ~dropped] = SEARCH
        if self.fidelity:
            back = dropped & (self.site_seeds >= 1)
            state[back] = TO_SITE
            tell = back & (self.site_seeds >= self.recruit_min)
            if tell.any():
                ids = np.flatnonzero(tell)
                s.radio.send(ids, np.c_[self.site[ids], self.site_seeds[ids], np.ones(len(ids))])
                s.messages += len(ids)
            state[dropped & ~back] = SEARCH
        else:
            state[dropped] = SEARCH
        # searching robots that hear of a site go there (fidelity only)
        if self.fidelity:
            cnt = s.radio.read("count")
            heard = (state == SEARCH) & ~holding & (cnt > 0) & (self.rng.random(w.n) < self.p_follow)
            if heard.any():
                msg = s.radio.read("msg")[heard, 0]
                self.site[heard] = msg[:, :2]
                self.site_seeds[heard] = 0
                state[heard] = TO_SITE
        # seed in sight -> pick it up; pick-up failed -> search again
        searching = np.isin(state, (SEARCH, LOCAL)) & (st == 1) & (old == state)
        state[searching] = PICK
        failed = (state == PICK) & (old == PICK) & (st == 2) & ~holding
        state[failed] = SEARCH
        reached = (state == TO_SITE) & (old == TO_SITE) & (st == 1)
        state[reached] = LOCAL
        late = (state == old) & (((state == LOCAL) & (now - self.since > self.give_up)) |
                                 ((state == TO_SITE) & (now - self.since > 3.0 * self.give_up)))
        state[late] = SEARCH
        rested = (state == REST) & (old == REST) & (now - self.since > self.rest)
        state[rested] = SEARCH

        changed = (state != old) | first
        self.since[changed] = now
        for key, code in (("search", SEARCH), ("local", LOCAL), ("pick", PICK), ("carry", CARRY), ("rest", REST)):
            self._assign(changed & (state == code), key, sk, pr)
        self._assign(arrived, "release", sk, pr)
        stuck_ids = np.flatnonzero(stuck)
        if len(stuck_ids):
            w.objects.release(stuck_ids)
        m = changed & (state == TO_SITE)
        self._assign(m, "site", sk, pr)
        pr[m, 0], pr[m, 1] = self.site[m, 0], self.site[m, 1]
        upd = np.flatnonzero((changed | arrived) & alive)
        if len(upd):
            w.set_skills(upd, sk[upd], pr[upd])


register_controller("random", lambda scene, p, seed: RuleForagers(scene, p, seed, fidelity=False))
register_controller("fidelity", lambda scene, p, seed: RuleForagers(scene, p, seed, fidelity=True))


# ---- a mock model behind the cognition layer -------------------------------------------------------
SYSTEM = ("You control one foraging robot. The nest is at (0, 0) of your home frame, radius {nest:.1f} m. "
          "Find seeds, bring them home, tell nestmates where seeds are. Answer with JSON skill_calls, messages, memory.")


def mock_forager(nest_radius: float, half_size: float):
    """A stand-in for a language model: reads the JSON prompt, writes the JSON answer (site fidelity and recruitment)."""
    tol = max(nest_radius - 1.0, 0.5 * nest_radius)
    search = {"skill": "search", "args": {"step": 1.0, "mu": 2.0, "max_leg": half_size}}
    local = {"skill": "search", "args": {"step": 0.3, "mu": 3.0, "max_leg": 2.0}, "timeout": 30}

    def respond(prompt: str) -> str:
        q = json.loads(prompt)
        o, ev = q["observation"], q["event"]
        mem, me = o["memory"], o["self"]
        sens = o.get("sensors", {})
        home = (sens.get("home") or [{}])[0]
        objs = sens.get("objects", [])
        released = me["skill"] == "release" and me["status"] == "done"
        picked = me["skill"] == "pick_up" and me["status"] == "done"
        seen_held = any(x.get("held_by_me") for x in objs)  # the object sensor may lag the gripper by a moment
        if picked or (seen_held and not released):
            if me["skill"] == "carry_home":
                return json.dumps({"skill_calls": [{"skill": "bring_home", "args": {"tolerance": tol}}]})
            free = sum(1 for x in objs if x["holders"] == 0) - (0 if seen_held else 1)
            site = [home.get("est_x", 0.0), home.get("est_y", 0.0)]
            return json.dumps({"skill_calls": [{"skill": "bring_home", "args": {"tolerance": tol}}],
                               "memory": {"site": site, "seeds": free}})
        delivered = ev.get("event") == "delivered" or released
        heard = [m["text"].split() for m in o["inbox"] if m["text"].startswith("site ")]
        if delivered:
            site, seeds = mem.get("site"), mem.get("seeds", 0)
            if site and seeds >= 1:
                msgs = [{"text": f"site {site[0]:.1f} {site[1]:.1f} {seeds}"}] if seeds >= 2 else []
                return json.dumps({"skill_calls": [{"skill": "go_to_site", "args": {"x": site[0], "y": site[1]}, "timeout": 90}],
                                   "messages": msgs})
        if heard and me["skill"] in ("search", "stop") and not mem.get("site"):
            x, y = float(heard[0][1]), float(heard[0][2])
            return json.dumps({"skill_calls": [{"skill": "go_to_site", "args": {"x": x, "y": y}, "timeout": 90}],
                               "memory": {"site": [x, y], "seeds": 0}})
        if me["skill"] == "search" and me["status"] == "done":
            return json.dumps({"skill_calls": [{"skill": "pick_up"}]})
        if me["skill"] == "go_to_site" and me["status"] == "done":
            return json.dumps({"skill_calls": [local]})
        if ev["kind"] == "timeout" or (me["skill"] == "pick_up" and me["status"] == "failed"):
            return json.dumps({"skill_calls": [search], "memory": {"site": None, "seeds": 0}})
        if me["skill"] in ("search", "go_to_site") and me["status"] == "running":
            return json.dumps({"skill_calls": []})  # carry on
        return json.dumps({"skill_calls": [search]})

    return respond


class ModelForagers:
    """Cognition over every robot, with a mock model (MockBackend timed like an 8B model server)."""

    def __init__(self, scene, p: dict, seed: int):
        from murmind.cognition import Cognition, CognitionConfig
        from murmind.comm import ChannelConfig, LocalChannel
        from murmind.inference import Gateway, MockBackend, ModelController, ServerModel, default_prompt

        w = scene.world
        self.s = scene
        gateway = Gateway(MockBackend(mock_forager(scene.nest_radius, p["half_size"]), ServerModel(replicas=4)))
        system = SYSTEM.format(nest=scene.nest_radius)
        ctrl = ModelController(gateway, lambda i, e, o: default_prompt(i, e, o, system), max_tokens=96)
        self.channel = LocalChannel(w.n, ChannelConfig(range=float(p["comm_range"])), seed=seed)
        self.cog = Cognition(w, [(np.arange(w.n), ctrl)], CognitionConfig(heartbeat=20.0, cooldown=0.5), channel=self.channel,
                             max_speed=float(p["speed"]) / 0.8,
                             sensors={"home": scene.home.describe, "objects": scene.objects.describe},
                             skill_defaults={"search": {"sense": p["sense_range"], "min_home": scene.nest_radius},
                                             "pick_up": {"sense": p["sense_range"], "min_home": scene.nest_radius}})
        self.cog.add_event_source(scene.regions.event_source(("delivered",)))

    def __call__(self) -> None:
        self.s.messages = self.channel.stats["messages"]


register_controller("model", ModelForagers)
