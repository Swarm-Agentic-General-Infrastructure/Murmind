"""Hook for sensors.yaml: what examples/sensors/sensors.py does in Python besides configuration.

Every skill period a small Warp kernel, written like a skill, reads the lidar and touch outputs and
broadcasts them on the range-and-bearing radio. Once a second the odometry error of the legged
robots is measured. At the end it prints what one robot of each kind senses and, with `out`,
saves a snapshot of positions and sensor outputs (.npz), as the example script does.
"""

from __future__ import annotations

import json

import numpy as np
import warp as wp

TYPES = {0: "legged", 1: "wheeled"}


@wp.kernel
def broadcast(ranges: wp.array2d(dtype=float), lidar_ok: wp.array(dtype=int), bumped: wp.array(dtype=int),
              type_id: wp.array(dtype=int), vel: wp.array(dtype=wp.vec3), tx: wp.array2d(dtype=float),
              tx_on: wp.array(dtype=int)):
    """Each agent tells its neighbors: its type, the free distance ahead (lidar, -1 if none), its speed, a bump."""
    i = wp.tid()
    front = float(-1.0)
    if lidar_ok[i] != 0:
        front = wp.min(wp.min(ranges[i, 0], ranges[i, 1]), ranges[i, ranges.shape[1] - 1])
    tx[i, 0] = float(type_id[i])
    tx[i, 1] = front
    tx[i, 2] = wp.length(vel[i])
    tx[i, 3] = float(bumped[i])
    tx_on[i] = 1


class SensorsHook:
    def __init__(self, run, out: str | None = None):
        w = self.world = run.world
        self.every = 1.0 / w.cfg.skill_hz  # simulated seconds: once per skill period
        s = run.sensors
        self.contact, self.odo, self.nbrs = s["contact"], s["proprio"], s["neighbors"]
        self.lidar, self.camera, self.radio = s["lidar"], s["camera"], s["rab"]
        self.out = out
        self.tid = wp.array(w.type_id.astype(np.int32), dtype=int, device=w.cfg.device)
        self.pos0 = w.pos.numpy()[:, :2].copy()
        self.h0 = w.heading.numpy()[:, :2].copy()
        self.legged = w.type_id == 0
        self.errors, self.snap = [], {}
        self.seen = self._seen(0)

    def _seen(self, period: int):
        w = self.world
        if self.out and period % self.camera.every == 0:
            return w.pos.numpy()[:, :2], w.heading.numpy()[:, :2]
        return None

    def on_step(self, run) -> None:
        w = self.world
        period = w.tick // w.ticks_per_skill - 1  # the period that just ended
        if self.seen:  # every sensor updated at the start of this period: keep what they saw, and from where
            self.snap = {"pos": self.seen[0], "heading": self.seen[1], "time": w.time - w.ticks_per_skill * w.dt,
                         **{f"{s.name}.{k}": s.read(k).copy() for s in (self.lidar, self.camera, self.radio, self.nbrs)
                            for k in s.outputs}}
        wp.launch(broadcast, dim=w.n, inputs=[self.lidar.outputs["ranges"], self.lidar.valid,
                                              self.contact.outputs["bumped"], self.tid, w.vel,
                                              self.radio.inputs["tx"], self.radio.inputs["tx_on"]], device=w.cfg.device)
        if (period + 1) % w.cfg.skill_hz == 0:  # odometry error of the legged robots, once a second
            d = w.pos.numpy()[:, :2] - self.pos0
            h0, legged = self.h0, self.legged
            true = np.c_[h0[:, 0] * d[:, 0] + h0[:, 1] * d[:, 1], -h0[:, 1] * d[:, 0] + h0[:, 0] * d[:, 1]]
            err = np.hypot(*(self.odo.read("odom")[legged, :2] - true[legged]).T)
            self.errors.append((w.time, float(err.mean()), float(np.hypot(*d[legged].T).mean())))
        self.seen = self._seen(period + 1)

    def result(self, run) -> dict:
        if not self.errors:
            return {}
        return {"odometry_error": self.errors[-1][1], "legged_traveled": self.errors[-1][2],
                "touching": int(self.contact.read("bumped").sum())}

    def close(self, run) -> None:
        w, lidar, camera, radio, contact, nbrs, odo = (self.world, self.lidar, self.camera, self.radio, self.contact,
                                                      self.nbrs, self.odo)
        w.sync()
        type_id, legged = w.type_id, self.legged
        i = int(np.flatnonzero(type_id == 1)[0])
        j = int(np.flatnonzero(legged)[0])
        print(f"\nwheeled robot {i}")
        print("  lidar ranges [m]:", np.round(lidar.read("ranges")[i].astype(float), 1).tolist())
        print("  camera:", json.dumps(camera.describe(i, TYPES)))
        print("  radio:", json.dumps([{**m, "range": round(m["range"], 2), "bearing": round(m["bearing"], 2),
                                       "msg": [round(x, 2) for x in m["msg"]]} for m in radio.received(i)]))
        print("  touch [N]:", np.round(contact.read("sector_force")[i].astype(float), 1).tolist(),
              "bumped", int(contact.read("bumped")[i]))
        c = int(nbrs.read("count")[j])
        print(f"\nlegged robot {j}")
        print("  neighbors (id, range m, bearing deg):",
              [(int(a), round(float(r), 2), round(float(np.degrees(b)))) for a, r, b in
               zip(nbrs.read("ids")[j, :c], nbrs.read("range")[j, :c], nbrs.read("bearing")[j, :c])])
        print("  odometry (x, y, yaw):", np.round(odo.read("odom")[j].astype(float), 2).tolist())
        if self.out:
            np.savez_compressed(self.out, **self.snap, radius=w.radius.numpy(), type_id=type_id, boxes=w.env.boxes,
                                agent=i, beams=lidar.angles(), odom_error=np.array(self.errors))
