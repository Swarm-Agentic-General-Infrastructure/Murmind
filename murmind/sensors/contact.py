"""Contact (touch) sensor: contact force in K angular sectors of the body, and a bump flag.

The force is collected in the same pass as the contact forces of the physics (World's
`contact_forces` adds the normal force of every contact, with agents, boxes and walls, to the
sector it comes from), so it costs almost nothing. Sector 0 is centered straight ahead and the
sectors go counterclockwise. A reading is the mean force per sector over the physics ticks
since the last reading; `bumped` is 1 if there was any contact in that window. Without a contact
sensor the physics does not collect anything and its results are unchanged.
"""

from __future__ import annotations

import numpy as np
import warp as wp

from murmind.sensors.base import GaussianNoise, Sensor, sensor_start


@wp.func
def touch(acc: wp.array(dtype=float), i: int, n_sectors: int, h: wp.vec3, n: wp.vec3, fn: float):
    """Add contact force fn, pushing agent i along n, to the sector the contact lies in (toward -n)."""
    a = wp.atan2(-h[0] * n[1] + h[1] * n[0], -h[0] * n[0] - h[1] * n[1])
    s = int(wp.floor(a * float(n_sectors) / (2.0 * wp.pi) + 0.5))
    s = s % n_sectors
    if s < 0:
        s = s + n_sectors
    acc[i * n_sectors + s] = acc[i * n_sectors + s] + fn


@wp.kernel
def _publish(count: wp.array(dtype=int), every: int, mounted: wp.array(dtype=int), alive: wp.array(dtype=int),
             seed: int, dropout: float, valid: wp.array(dtype=int),
             acc: wp.array(dtype=float), n_sectors: int, std: float, rel: float,
             sector_force: wp.array2d(dtype=float), bumped: wp.array(dtype=int)):
    i = wp.tid()
    if count[0] % every != 0:
        return
    ok = sensor_start(i, count, every, mounted, alive, seed, dropout, valid)
    rng = wp.rand_init(seed + count[0], i)
    hit = int(0)
    for s in range(n_sectors):
        f = acc[i * n_sectors + s] / float(every)
        acc[i * n_sectors + s] = 0.0
        if f > 0.0:
            hit = 1
        if ok != 0:
            z = wp.randn(rng)
            if std > 0.0 or rel > 0.0:
                f = wp.max(f + (std + rel * f) * z, 0.0)
            sector_force[i, s] = f
    if ok != 0:
        bumped[i] = hit


class Contact(Sensor):
    """Touch sensor. Outputs: `sector_force` (K,) mean normal force [N] per sector, `bumped` () 0 or 1.

    rate_hz None reads at every skill period (the window is the whole period); one contact sensor per world.
    """

    stage = "physics"

    def __init__(self, n_sectors: int = 8, name: str = "contact", rate_hz: float | None = None,
                 noise: GaussianNoise | None = None, dropout: float = 0.0):
        super().__init__(name, rate_hz, noise, dropout)
        self.n_sectors = n_sectors

    def attach(self, world, mask) -> None:
        if self.rate_hz is None:
            self.rate_hz = world.cfg.skill_hz
        super().attach(world, mask)

    def declare(self, world) -> dict:
        return {"sector_force": (float, (self.n_sectors,)), "bumped": (int, ())}

    def setup(self, world) -> None:
        assert world._contact_sectors == 0, "only one contact sensor per world"
        self.acc = wp.zeros(self.n * self.n_sectors, dtype=float, device=self.device)
        world._contact_acc, world._contact_sectors = self.acc, self.n_sectors

    def ops(self, world) -> list:
        return [(_publish, self.n, [*self.args(), self.acc, self.n_sectors, self.noise.std, self.noise.rel,
                                    self.outputs["sector_force"], self.outputs["bumped"]])]

    def describe(self, i: int, min_force: float = 0.0) -> list[dict]:
        """Agent i's touches, e.g. for a prompt: whether it bumped, and each sector pressed harder than `min_force`
        with its direction (body frame, counterclockwise from straight ahead)."""
        if not self.read("valid")[i]:
            return []
        f = self.read("sector_force")[i]
        step = 360.0 / self.n_sectors
        touches = [{"bearing_deg": round(float((k * step + 180.0) % 360.0 - 180.0), 1), "force": round(float(f[k]), 2)}
                   for k in range(self.n_sectors) if f[k] > min_force]
        return [{"bumped": bool(self.read("bumped")[i]), "touches": touches}]
