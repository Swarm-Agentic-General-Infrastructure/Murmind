"""Home vector: where the agent thinks it is relative to a home point (a nest, a dock), by path integration.

Real robots and ants know the way home from odometry (path integration) and a compass, not from
a global position. This sensor gives the agent its estimated position relative to `home` in
compass axes (x east, y north), the distance and the body-frame bearing to home, and whether it
believes it is home. The estimate is the true offset plus an error that grows as a random walk
with the distance travelled (`drift` [m per sqrt(m)]): after travelling s meters its standard
deviation per axis is drift * sqrt(s). Within `beacon_range` of home the agent sees a landmark
(e.g. a light or tag at the nest) and the error is reset to zero.

Outputs: `pos` (2,) estimated own position relative to home [m], `distance` [m], `bearing` [rad,
body frame, toward home], `home` (1 if the estimated distance is below `home_radius`).
Skills read it as "sensor:home.pos" (see murmind.foraging).
"""

from __future__ import annotations

import numpy as np
import warp as wp

from murmind.sensors.base import Sensor, sensor_start
from murmind.sensors.geometry import body_bearing


@wp.kernel
def _home(count: wp.array(dtype=int), every: int, mounted: wp.array(dtype=int), alive: wp.array(dtype=int),
          seed: int, dropout: float, valid: wp.array(dtype=int),
          pos: wp.array(dtype=wp.vec3), heading: wp.array(dtype=wp.vec3), hx: float, hy: float, drift: float,
          beacon: float, home_radius: float, prev: wp.array(dtype=wp.vec3), err: wp.array(dtype=wp.vec3),
          out_pos: wp.array2d(dtype=float), out_dist: wp.array(dtype=float), out_bearing: wp.array(dtype=float),
          out_home: wp.array(dtype=int)):
    i = wp.tid()
    p = pos[i]
    if sensor_start(i, count, every, mounted, alive, seed, dropout, valid) == 0:
        if count[0] % every == 0:
            prev[i] = p
        return
    rel = wp.vec3(p[0] - hx, p[1] - hy, 0.0)
    e = err[i]
    if drift > 0.0:
        s = wp.length(p - prev[i])
        if s > 0.0:
            rng = wp.rand_init(seed + count[0], i)
            k = drift * wp.sqrt(s)
            e = e + wp.vec3(k * wp.randn(rng), k * wp.randn(rng), 0.0)
    if wp.length(rel) < beacon:
        e = wp.vec3(0.0, 0.0, 0.0)
    err[i] = e
    prev[i] = p
    est = rel + e
    d = wp.length(est)
    out_pos[i, 0] = est[0]
    out_pos[i, 1] = est[1]
    out_dist[i] = d
    out_bearing[i] = body_bearing(heading[i], -est)
    h = int(0)
    if d < home_radius:
        h = 1
    out_home[i] = h


class HomeVector(Sensor):
    """Path-integrated position relative to a home point, with drift and a landmark reset (see the module docstring)."""

    def __init__(self, home=(0.0, 0.0), drift: float = 0.0, beacon_range: float = 0.0, home_radius: float = 1.0,
                 name: str = "home", rate_hz: float | None = None, dropout: float = 0.0):
        super().__init__(name, rate_hz, None, dropout)
        self.home = (float(home[0]), float(home[1]))
        self.drift, self.beacon_range, self.home_radius = float(drift), float(beacon_range), float(home_radius)

    def declare(self, world) -> dict:
        return {"pos": (float, (2,)), "distance": (float, ()), "bearing": (float, ()), "home": (int, ())}

    def setup(self, world) -> None:
        self.prev = wp.clone(world.pos)
        self.err = wp.zeros(self.n, dtype=wp.vec3, device=self.device)

    def ops(self, w) -> list:
        o = self.outputs
        return [(_home, self.n, [*self.args(), w.pos, w.heading, self.home[0], self.home[1], self.drift,
                                 self.beacon_range, self.home_radius, self.prev, self.err, o["pos"], o["distance"],
                                 o["bearing"], o["home"]])]

    def reset(self, ids: np.ndarray) -> None:
        e = self.err.numpy()
        e[ids] = 0.0
        self.err.assign(e)
        p = self.prev.numpy()
        p[ids] = self.world.pos.numpy()[ids]
        self.prev.assign(p)

    def describe(self, i: int) -> list[dict]:
        """Agent i's home vector, e.g. for a prompt: its estimated position in the home frame, distance, bearing."""
        if not self.read("valid")[i]:
            return []
        x, y = self.read("pos")[i]
        return [{"est_x": round(float(x), 2), "est_y": round(float(y), 2),
                 "distance": round(float(self.read("distance")[i]), 2),
                 "bearing_deg": round(float(np.degrees(self.read("bearing")[i])), 1),
                 "at_home": bool(self.read("home")[i])}]
