"""Proprioception: odometry and IMU-like readings with noise and drift, plus the agent's own attributes.

Per reading (every `dt`):
  vel       (2,) body-frame velocity [m/s] with Gaussian noise (wheel/leg odometry)
  yaw_rate  ()   gyro [rad/s]: true turn rate + bias + noise; the bias drifts as a random walk
  accel     (2,) body-frame acceleration [m/s^2] with noise
  odom      (3,) dead-reckoned pose (x, y, yaw) integrated from the noisy vel and yaw_rate, in the
                 agent's own frame: (0, 0, 0) where it was when the sensor was attached or it spawned
  attr      (A,) the agent's own attributes (e.g. energy), copied as they are

Odometry error grows over time as on a real robot; the agent never gets its global pose.
"""

from __future__ import annotations

import numpy as np
import warp as wp

from murmind.sensors.base import Sensor, sensor_start


@wp.kernel
def _proprio(count: wp.array(dtype=int), every: int, mounted: wp.array(dtype=int), alive: wp.array(dtype=int),
             seed: int, dropout: float, valid: wp.array(dtype=int),
             vel: wp.array(dtype=wp.vec3), heading: wp.array(dtype=wp.vec3), dt: float,
             vel_std: float, gyro_std: float, gyro_drift: float, accel_std: float,
             prev_yaw: wp.array(dtype=float), prev_vel: wp.array(dtype=wp.vec3), bias: wp.array(dtype=float),
             odom: wp.array2d(dtype=float), v_out: wp.array2d(dtype=float), yaw_rate: wp.array(dtype=float),
             accel: wp.array2d(dtype=float)):
    i = wp.tid()
    h = heading[i]
    yaw = wp.atan2(h[1], h[0])
    v = vel[i]
    if sensor_start(i, count, every, mounted, alive, seed, dropout, valid) == 0:
        if count[0] % every == 0:
            prev_yaw[i] = yaw
            prev_vel[i] = v
        return
    rng = wp.rand_init(seed + count[0], i)
    c = wp.cos(yaw)
    s = wp.sin(yaw)
    bx = c * v[0] + s * v[1]
    by = -s * v[0] + c * v[1]
    dv = (v - prev_vel[i]) / dt
    ax = c * dv[0] + s * dv[1]
    ay = -s * dv[0] + c * dv[1]
    dyaw = yaw - prev_yaw[i]
    dyaw = dyaw - 2.0 * wp.pi * wp.floor((dyaw + wp.pi) / (2.0 * wp.pi))
    b = bias[i] + gyro_drift * wp.sqrt(dt) * wp.randn(rng)
    bias[i] = b
    w = dyaw / dt + b + gyro_std * wp.randn(rng)
    mx = bx + vel_std * wp.randn(rng)
    my = by + vel_std * wp.randn(rng)
    v_out[i, 0] = mx
    v_out[i, 1] = my
    yaw_rate[i] = w
    accel[i, 0] = ax + accel_std * wp.randn(rng)
    accel[i, 1] = ay + accel_std * wp.randn(rng)
    oy = odom[i, 2] + w * dt
    co = wp.cos(oy)
    so = wp.sin(oy)
    odom[i, 0] = odom[i, 0] + (co * mx - so * my) * dt
    odom[i, 1] = odom[i, 1] + (so * mx + co * my) * dt
    odom[i, 2] = oy - 2.0 * wp.pi * wp.floor((oy + wp.pi) / (2.0 * wp.pi))
    prev_yaw[i] = yaw
    prev_vel[i] = v


@wp.kernel
def _copy_attr(count: wp.array(dtype=int), every: int, mounted: wp.array(dtype=int), alive: wp.array(dtype=int),
               seed: int, dropout: float, valid: wp.array(dtype=int),
               src: wp.array(dtype=float), col: int, out: wp.array2d(dtype=float)):
    i = wp.tid()
    if count[0] % every == 0 and valid[i] != 0:
        out[i, col] = src[i]


class Proprioception(Sensor):
    """Odometry, gyro, accelerometer and own attributes. `attributes`: names of per-agent float arrays
    of the world (`world.attr[name]` if the world has attributes, else `world.<name>`, e.g. "energy")."""

    def __init__(self, vel_noise: float = 0.02, gyro_noise: float = 0.01, gyro_drift: float = 0.002,
                 accel_noise: float = 0.05, attributes: tuple = (), name: str = "proprio",
                 rate_hz: float | None = None, dropout: float = 0.0):
        super().__init__(name, rate_hz, None, dropout)
        self.vel_noise, self.gyro_noise, self.gyro_drift, self.accel_noise = vel_noise, gyro_noise, gyro_drift, accel_noise
        self.attributes = tuple(attributes)

    def declare(self, world) -> dict:
        out = {"odom": (float, (3,)), "vel": (float, (2,)), "yaw_rate": (float, ()), "accel": (float, (2,))}
        if self.attributes:
            out["attr"] = (float, (len(self.attributes),))
        return out

    def setup(self, world) -> None:
        h = world.heading.numpy()
        self.prev_yaw = wp.array(np.arctan2(h[:, 1], h[:, 0]).astype(np.float32), dtype=float, device=self.device)
        self.prev_vel = wp.clone(world.vel)
        self.bias = wp.zeros(self.n, dtype=float, device=self.device)

    def _attr(self, w, name: str) -> wp.array:
        attr = getattr(w, "attr", None)
        return attr[name] if attr is not None and name in attr else getattr(w, name)

    def ops(self, w) -> list:
        o = self.outputs
        ops = [(_proprio, self.n, [*self.args(), w.vel, w.heading, self.dt, self.vel_noise, self.gyro_noise,
                                   self.gyro_drift, self.accel_noise, self.prev_yaw, self.prev_vel, self.bias,
                                   o["odom"], o["vel"], o["yaw_rate"], o["accel"]])]
        for col, name in enumerate(self.attributes):
            ops.append((_copy_attr, self.n, [*self.args(), self._attr(w, name), col, o["attr"]]))
        return ops

    def reset(self, ids: np.ndarray) -> None:
        w = self.world
        for arr, val in ((self.outputs["odom"], 0.0), (self.bias, 0.0)):
            x = arr.numpy()
            x[ids] = val
            arr.assign(x)
        h = w.heading.numpy()[ids]
        y = self.prev_yaw.numpy()
        y[ids] = np.arctan2(h[:, 1], h[:, 0])
        self.prev_yaw.assign(y)
        v = self.prev_vel.numpy()
        v[ids] = w.vel.numpy()[ids]
        self.prev_vel.assign(v)

    def describe(self, i: int) -> list[dict]:
        """Agent i's readings, e.g. for a prompt: odometry pose in its own start frame, body-frame velocity,
        turn rate, acceleration and its own attributes."""
        if not self.read("valid")[i]:
            return []
        o, v, a = self.read("odom")[i], self.read("vel")[i], self.read("accel")[i]
        d = {"odom": {"x": round(float(o[0]), 2), "y": round(float(o[1]), 2), "yaw_deg": round(float(np.degrees(o[2])), 1)},
             "vel": {"forward": round(float(v[0]), 3), "left": round(float(v[1]), 3)},
             "yaw_rate_deg_s": round(float(np.degrees(self.read("yaw_rate")[i])), 1),
             "accel": {"forward": round(float(a[0]), 3), "left": round(float(a[1]), 3)}}
        if self.attributes:
            x = self.read("attr")[i]
            d["attributes"] = {k: round(float(x[c]), 3) for c, k in enumerate(self.attributes)}
        return [d]
