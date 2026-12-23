"""Hook for examples/scenarios/warehouse.yaml: the robots' task logic and what each robot knows about the blockage.

The scenario file declares the warehouse (racks, the fallen rack as an obstacle that is switched on by the schedule),
the two maps of every robot (navigation fields without and with the fallen rack), the AMRs and their speeds. This
hook stands in for the robots' decision layer, as in warehouse.py: every `every` seconds a robot that sees the fallen
rack, or has a neighbor that knows, switches to its second map; robots that arrived dwell, then get their next pick
face or dock. It reports the numbers warehouse.py prints.
"""

from __future__ import annotations

import numpy as np

TO_PICK, TO_DOCK, DWELL = 0, 1, 2


class WarehouseTasks:
    def __init__(self, run, picks: int, docks: int, obstacle: str = "fallen_rack", group: str = "amrs",
                 lane_bias: float = 0.6, jam_noise: float = 0.25, every: float = 0.2):
        w = run.world
        self.world, self.rng, self.every = w, run.rng, every
        self.n_picks, self.n_goals = picks, picks + docks
        self.block_index = run.obstacles[obstacle]
        self.block = run.boxes[self.block_index]
        self.lane_bias, self.jam_noise = lane_bias, jam_noise
        n = w.n
        self.speed = run.draws[group]["speed"].astype(np.float32)
        self.task = np.full(n, TO_PICK, np.int8)
        self.goal = self.rng.integers(0, picks, n)
        self.knows = np.zeros(n, np.int8)
        self.dwell_until = np.zeros(n)
        self.deliveries = self.window = 0
        self.last = 0.0
        self.push()

    def push(self) -> None:
        # FIELD params: field id, speed, w_separate, sep_dist, lane_bias, tolerance, noise, jam_noise
        n, task, goal = self.world.n, self.task, self.goal
        p = np.zeros((n, 8), np.float32)
        p[:, 0] = goal + self.n_goals * self.knows
        p[:, 1] = np.where(task == DWELL, 0.0, self.speed)
        p[:, 2] = 0.3
        p[:, 3] = 1.4
        p[:, 4] = self.lane_bias
        p[:, 5] = np.where(goal < self.n_picks, 0.8, 1.5)  # stop precisely at a pick face, anywhere along a dock
        p[:, 6] = 0.02
        p[:, 7] = self.jam_noise
        self.world.set_skill(slice(None), "field", p)

    def on_step(self, run) -> None:
        w, rng, n = self.world, self.rng, self.world.n
        now = w.time
        pos = w.pos.numpy()[:, :2]
        if w.env.active[self.block_index]:  # see the blockage, or hear about it from a neighbor
            x0, y0, x1, y1 = self.block
            dx = np.maximum(np.maximum(x0 - pos[:, 0], pos[:, 0] - x1), 0)
            dy = np.maximum(np.maximum(y0 - pos[:, 1], pos[:, 1] - y1), 0)
            sees = np.hypot(dx, dy) < w.sense_radius.numpy()
            cap = w.cfg.neighbor_capacity
            nbr = w.nbr.numpy().reshape(n, cap)
            valid = np.arange(cap)[None, :] < w.nbr_count.numpy()[:, None]
            heard = (self.knows[np.maximum(nbr, 0)] * valid).any(1)
            self.knows = (self.knows.astype(bool) | sees | heard).astype(np.int8)
        task, goal = self.task, self.goal
        arrived = (w.status.numpy() == 1) & (task != DWELL)
        prev = task.copy()
        task[arrived] = DWELL
        self.dwell_until[arrived] = now + np.where(prev[arrived] == TO_PICK, 3.0, 2.0)
        done = (task == DWELL) & (now >= self.dwell_until)
        was_pick = done & (goal < self.n_picks)
        was_dock = done & (goal >= self.n_picks)
        goal[was_pick] = self.n_picks + rng.integers(0, self.n_goals - self.n_picks, was_pick.sum())
        task[was_pick] = TO_DOCK
        goal[was_dock] = rng.integers(0, self.n_picks, was_dock.sum())
        task[was_dock] = TO_PICK
        self.window += int(was_dock.sum())
        self.deliveries += int(was_dock.sum())
        self.push()

    def sample(self, run) -> dict:
        w = self.world
        now = w.time
        pos, vel = w.pos.numpy()[:, :2], w.vel.numpy()[:, :2]
        moving = self.task != DWELL
        near = (np.abs(pos[:, 0] - 2.0) < 6) & (np.abs(pos[:, 1]) < 5)
        y = pos[:, 1]
        row = {"blocked": bool(w.env.active[self.block_index]),
               "deliveries_per_min": round(self.window * 60.0 / (now - self.last), 1) if now > self.last else 0.0,
               "knows": round(float(self.knows.mean()), 3),
               "mean_speed_moving": round(float(np.linalg.norm(vel[moving], axis=1).mean()), 3) if moving.any() else 0.0,
               "near_block": int(near.sum()), "in_top": int((y > 30).sum()), "in_mid": int((np.abs(y) < 5).sum()),
               "in_bottom": int((y < -30).sum()), "deliveries": self.deliveries}
        self.last, self.window = now, 0
        return row

    def result(self, run) -> dict:
        return {"deliveries": self.deliveries}
