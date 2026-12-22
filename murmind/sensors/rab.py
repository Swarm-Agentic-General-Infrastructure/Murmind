"""Range-and-bearing communication: the skill-level local channel (design 11.6), on the GPU.

Each agent that carries the device may broadcast a small vector (`dim` floats) per update: it
writes `tx[i, :]` and sets `tx_on[i] = 1`, from a skill kernel or from Python with `send()`.
At the next update the message is on the air; after `delay` updates (1: the next skill period)
every carrier within `max_range` receives it, together with the sender's range and bearing as
measured by the receiver at that moment, as on real range-and-bearing boards. A receiver keeps
the `k` nearest messages. Each delivery is lost with probability `loss`, and with
`occlude_boxes` obstacle boxes block the signal. Unless `beacon` is set, `tx_on` is cleared once
the message is on the air, so a message is sent once.

Outputs per slot (k): `msg` (k, dim), `sender` (id, -1 empty), `range` [m], `bearing` [rad, body
frame], and `count`. Inputs: `inputs["tx"]` (N, dim) float and `inputs["tx_on"]` (N,) int.
"""

from __future__ import annotations

import numpy as np
import warp as wp

from murmind.grid import GridView, grid_bucket, grid_coord, grid_end
from murmind.sensors.base import Sensor, sensor_start
from murmind.sensors.geometry import BoxIndex, body_bearing, box_index, boxes_block


@wp.kernel
def _on_air(count: wp.array(dtype=int), every: int, mounted: wp.array(dtype=int), alive: wp.array(dtype=int),
            dim: int, delay: int, beacon: int, tx: wp.array2d(dtype=float), tx_on: wp.array(dtype=int),
            hist: wp.array3d(dtype=float), hist_on: wp.array2d(dtype=int)):
    i = wp.tid()
    if count[0] % every != 0:
        return
    slot = (count[0] // every) % delay
    on = 0
    if tx_on[i] != 0 and mounted[i] != 0 and alive[i] != 0:
        on = 1
        for m in range(dim):
            hist[slot, i, m] = tx[i, m]
    hist_on[slot, i] = on
    if beacon == 0:
        tx_on[i] = 0


@wp.kernel
def _receive(count: wp.array(dtype=int), every: int, mounted: wp.array(dtype=int), alive: wp.array(dtype=int),
             seed: int, dropout: float, valid: wp.array(dtype=int),
             grid: GridView, pos: wp.array(dtype=wp.vec3), heading: wp.array(dtype=wp.vec3),
             dim: int, delay: int, k: int, max_range: float, loss: float, occ_boxes: int,
             bidx: BoxIndex,
             range_std: float, bearing_std: float, hist: wp.array3d(dtype=float), hist_on: wp.array2d(dtype=int),
             msg: wp.array3d(dtype=float), sender: wp.array2d(dtype=int), rng_out: wp.array2d(dtype=float),
             bearing: wp.array2d(dtype=float), n_out: wp.array(dtype=int)):
    i = wp.tid()
    if sensor_start(i, count, every, mounted, alive, seed, dropout, valid) == 0:
        if count[0] % every == 0 and mounted[i] != 0:
            n_out[i] = 0
        return
    slot = (count[0] // every + 1) % delay  # what went on the air `delay` updates ago
    p = pos[i]
    h = heading[i]
    rng = wp.rand_init(seed + count[0], i)
    c = int(0)
    x0 = grid_coord((p[0] - max_range) * grid.inv)
    x1 = grid_end(x0, grid_coord((p[0] + max_range) * grid.inv), grid.dim)
    y0 = grid_coord((p[1] - max_range) * grid.inv)
    y1 = grid_end(y0, grid_coord((p[1] + max_range) * grid.inv), grid.dim)
    for cy in range(y0, y1 + 1):
        for cx in range(x0, x1 + 1):
            bk = grid_bucket(cx, cy, grid.dim)
            for s in range(grid.starts[bk], grid.ends[bk]):
                j = grid.ids[s]
                if j != i and hist_on[slot, j] != 0 and alive[j] != 0:
                    d = wp.length(pos[j] - p)
                    if d < max_range and (c < k or d < rng_out[i, k - 1]):
                        ok = True
                        if loss > 0.0:
                            ok = wp.randf(rng) >= loss
                        if ok and occ_boxes != 0:
                            ok = boxes_block(p, pos[j], bidx, -1) == 0
                        if ok:
                            sl = c
                            if c < k:
                                c += 1
                            else:
                                sl = k - 1
                            while sl > 0 and (rng_out[i, sl - 1] > d or (rng_out[i, sl - 1] == d and sender[i, sl - 1] > j)):
                                sender[i, sl] = sender[i, sl - 1]
                                rng_out[i, sl] = rng_out[i, sl - 1]
                                sl -= 1
                            sender[i, sl] = j
                            rng_out[i, sl] = d
    n_out[i] = c
    for m in range(c):
        j = sender[i, m]
        for q in range(dim):
            msg[i, m, q] = hist[slot, j, q]
        br = body_bearing(h, pos[j] - p)
        if range_std > 0.0 or bearing_std > 0.0:
            rng_out[i, m] = wp.max(rng_out[i, m] + range_std * wp.randn(rng), 0.0)
            br = br + bearing_std * wp.randn(rng)
            br = br - 2.0 * wp.pi * wp.floor((br + wp.pi) / (2.0 * wp.pi))
        bearing[i, m] = br
    for m in range(c, k):
        sender[i, m] = -1


class RangeBearing(Sensor):
    """Local broadcast of `dim` floats with range and bearing of the sender (see the module docstring)."""

    def __init__(self, dim: int = 4, k: int = 8, max_range: float = 3.0, loss: float = 0.0, delay: int = 1,
                 occlude_boxes: bool = False, beacon: bool = False, range_noise: float = 0.0,
                 bearing_noise: float = 0.0, name: str = "rab", rate_hz: float | None = None, dropout: float = 0.0):
        super().__init__(name, rate_hz, None, dropout)
        assert delay >= 1, "delay is counted in updates and is at least 1"
        self.dim, self.k, self.max_range, self.loss, self.delay = dim, k, float(max_range), float(loss), int(delay)
        self.occlude_boxes, self.beacon = occlude_boxes, beacon
        self.range_noise, self.bearing_noise = float(range_noise), float(bearing_noise)

    def declare(self, world) -> dict:
        return {"msg": (float, (self.k, self.dim)), "sender": (int, (self.k,)), "range": (float, (self.k,)),
                "bearing": (float, (self.k,)), "count": (int, ())}

    def setup(self, world) -> None:
        self.outputs["sender"].fill_(-1)
        d = self.device
        self.inputs = {"tx": wp.zeros((self.n, self.dim), dtype=float, device=d),
                       "tx_on": wp.zeros(self.n, dtype=int, device=d)}
        self._hist = wp.zeros((self.delay, self.n, self.dim), dtype=float, device=d)
        self._hist_on = wp.zeros((self.delay, self.n), dtype=int, device=d)

    def ops(self, w) -> list:
        o = self.outputs
        return [(_on_air, self.n, [self.count, self.every, self.mounted, w.alive, self.dim, self.delay,
                                   int(self.beacon), self.inputs["tx"], self.inputs["tx_on"], self._hist, self._hist_on]),
                (_receive, self.n, [*self.args(), w.sense_grid.view, w.pos, w.heading, self.dim, self.delay, self.k,
                                    self.max_range, self.loss, int(self.occlude_boxes), box_index(w), self.range_noise, self.bearing_noise, self._hist, self._hist_on,
                                    o["msg"], o["sender"], o["range"], o["bearing"], o["count"]])]

    def send(self, ids, vectors) -> None:
        """Broadcast from Python: agents `ids` send `vectors` (len(ids), dim) at the next update."""
        ids = np.asarray(ids)
        tx, on = self.inputs["tx"].numpy(), self.inputs["tx_on"].numpy()
        tx[ids] = np.asarray(vectors, np.float32).reshape(len(ids), self.dim)
        on[ids] = 1
        self.inputs["tx"].assign(tx)
        self.inputs["tx_on"].assign(on)

    def received(self, i: int) -> list[dict]:
        """Agent i's current messages, nearest sender first."""
        if not self.read("valid")[i]:
            return []
        return [{"sender": int(self.read("sender")[i, m]), "range": float(self.read("range")[i, m]),
                 "bearing": float(self.read("bearing")[i, m]), "msg": self.read("msg")[i, m].tolist()}
                for m in range(int(self.read("count")[i]))]

    def describe(self, i: int, digits: int = 3) -> list[dict]:
        """Agent i's received vectors, nearest sender first, e.g. for a prompt (cognition.localize turns the sender
        into a handle)."""
        return [{"sender": d["sender"], "range": round(d["range"], 2), "bearing_deg": round(float(np.degrees(d["bearing"])), 1),
                 "msg": [round(x, digits) for x in d["msg"]]} for d in self.received(i)]
