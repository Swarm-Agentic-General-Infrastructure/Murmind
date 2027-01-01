"""Sensors: field sensor, image camera, describe() of every sensor, observation(), the VLM path (images in requests),
checkpoints with sensors, sensors declared in scenario files."""
import base64
import http.server
import io
import json
import threading

import _refs
import numpy as np
import pytest
import warp as wp

from murmind import AgentSpec, Skill, World, WorldConfig, skillkit
from murmind.cognition import Cognition, CognitionConfig, localize
from murmind.environment import Environment
from murmind.fields import FieldGrid
from murmind.inference import FixedLatency, FunctionBackend, ModelController, RemoteGateway
from murmind.models import ChatFormatter, JsonFormatter
from murmind.regions import Region, Regions
from murmind.sensors import (Contact, FieldSensor, GaussianNoise, HomeVector, ImageCamera, Lidar, Neighbors, ObjectSensor,
                             Proprioception, RangeBearing, SemanticCamera, observation)
from murmind.sensors.image import AGENT0, OBSTACLE, SELF, UNKNOWN, WALL

DEV = "cpu"


def world(n=40, seed=0, boxes=((2, 2, 3, 4),), half=6.0, pos=None, heading=None, types=None):
    rng = np.random.default_rng(seed)
    env = Environment(boxes=np.array(boxes, np.float32).reshape(-1, 4))
    pos = rng.uniform(-4, 4, (n, 2)) if pos is None else np.asarray(pos, float)
    spec = AgentSpec(pos=pos, radius=0.2, k_nearest=7, sense_radius=3.0,
                     type_id=(np.arange(len(pos)) % 3) if types is None else types)
    w = World(WorldConfig(half_size=half, seed=seed, device=DEV), spec, env)
    w.set_skill(slice(None), Skill.FLOCK, skillkit.get("flock").row())
    if heading is not None:
        h = w.heading.numpy()
        h[:, :2] = heading
        w.heading.assign(h)
    return w


def sense(w, n=1):
    """Step to a sensing tick, keep the state sensors see there, step once; returns (pos, heading) as seen."""
    tps = w.ticks_per_skill
    w.step(n * tps + (-w.tick) % tps)
    p, h = w.pos.numpy()[:, :2].copy(), w.heading.numpy()[:, :2].copy()
    w.step(1)
    return p, h


def ramp(w, cell=0.5, name="food"):
    g = FieldGrid.arena(w.cfg.half_size, cell)
    yy, xx = np.mgrid[0:g.shape[0], 0:g.shape[1]]
    return w.add_field(name, g, init=(xx / g.shape[1] + 2 * yy / g.shape[0]).astype(np.float32))


# ---- field sensor ------------------------------------------------------------------------------
def test_field_values_gradient_patch():
    w = world()
    f = ramp(w)
    s = w.add_sensor(FieldSensor("food", patch=3, frame="compass"))
    sb = w.add_sensor(FieldSensor("food", patch=3, name="food_body"))
    p, h = sense(w, 3)
    assert np.allclose(s.read("value")[:, 0], f.sample(p)), "value is the cell value"
    c = f.grid.cell
    gx = (f.sample(p + [c, 0]) - f.sample(p - [c, 0])) / (2 * c)
    gy = (f.sample(p + [0, c]) - f.sample(p - [0, c])) / (2 * c)
    assert np.allclose(s.read("gradient"), np.c_[gx, gy], atol=1e-5)
    fwd = gx * h[:, 0] + gy * h[:, 1]
    left = -gx * h[:, 1] + gy * h[:, 0]
    assert np.allclose(sb.read("gradient"), np.c_[fwd, left], atol=1e-5)
    # compass patch: row 0 north, column 0 west
    pt = s.patch_of(0)
    x, y = p[0]
    assert np.isclose(pt[0, 1], f.sample(np.array([[x, y + c]]))[0]) and np.isclose(pt[1, 0], f.sample(np.array([[x - c, y]]))[0])
    # body patch: row 0 ahead
    pb = sb.patch_of(0)
    ahead = p[0] + c * h[0]
    assert np.isclose(pb[0, 1], f.sample(ahead[None])[0])
    d = sb.describe(0)[0]
    assert set(d) >= {"field", "value", "gradient_per_m", "patch"} and d["field"] == "food"
    json.dumps(d)


def test_field_vec2_noise_replace_mount():
    w = world()
    g = FieldGrid.arena(w.cfg.half_size, 1.0)
    w.add_field("wind", g, init=np.broadcast_to(np.array([1.0, 0.0], np.float32), (*g.shape, 2)), dtype=wp.vec2)
    f = ramp(w)
    s = w.add_sensor(FieldSensor("wind", frame="body"))
    noisy = w.add_sensor(FieldSensor("food", noise=GaussianNoise(0.1), name="nf"), agents=np.arange(10))
    p, h = sense(w, 3)
    assert np.allclose(s.read("value"), np.c_[h[:, 0], -h[:, 1]], atol=1e-5), "east wind in body frame"
    assert "gradient" not in s.outputs
    v = noisy.read("value")[:, 0]
    assert (noisy.read("valid")[10:] == 0).all() and (v[10:] == 0).all()
    err = v[:10] - f.sample(p[:10])
    assert 0.01 < np.abs(err).mean() < 0.5
    # replaced field (new grid): the sensor reads the new one
    g2 = FieldGrid.arena(w.cfg.half_size, 2.0)
    f.replace(g2, np.full(g2.shape, 7.0, np.float32))
    w.step(10)
    assert np.allclose(s.world.sensors["nf"].read("value")[:10, 0], 7.0, atol=0.6)
    w2 = world()
    with pytest.raises(KeyError):
        w2.add_sensor(FieldSensor("nope"))


def test_field_noise_reproducible_graph_free():
    out = []
    for _ in range(2):
        w = world(seed=3)
        ramp(w)
        s = w.add_sensor(FieldSensor("food", patch=2, noise=GaussianNoise(0.05, 0.1)))
        w.step(30)
        out.append(np.concatenate([s.read("value"), s.read("gradient"), s.read("patch")], 1))
    assert np.array_equal(out[0], out[1])


# ---- image camera ------------------------------------------------------------------------------
def cam_world():
    # agent 0 at the origin heading +y (north); a box 2 m ahead; agent 1 (type 1) 1.5 m to its left (west)
    pos = [[0.0, 0.0], [-1.5, 0.0], [4.0, -4.0]]
    w = world(pos=pos, boxes=((-0.5, 2.0, 0.5, 2.5),), heading=[[0, 1], [1, 0], [1, 0]], types=[0, 1, 2])
    w.set_skill(slice(None), Skill.IDLE, np.zeros(skillkit.get("flock").n_params, np.float32)) if hasattr(Skill, "IDLE") else None
    return w


def test_image_layout():
    w = cam_world()
    cam = w.add_sensor(ImageCamera(size=(40, 40), extent=4.0, mode="labels", occlude=True))
    w.step(1)
    w.pos.assign(np.array([[0, 0, 0], [-1.5, 0, 0], [4, -4, 0]], np.float32))
    h = w.heading.numpy()
    h[0] = [0, 1, 0]
    w.heading.assign(h)
    im = cam.render([0])[0]
    mpp = cam.meters_per_pixel
    px = lambda fwd, left: (int(20 - fwd / mpp), int(20 - left / mpp))  # noqa: E731  (row, col) of a body point
    assert im[px(0.05, 0.05)] == SELF
    assert im[px(2.2, 0.0)] == OBSTACLE, im[px(2.2, 0.0)]
    assert im[px(3.5, 0.0)] == UNKNOWN, "hidden behind the box"
    assert im[px(0.0, 1.5)] == AGENT0 + 1, "agent of type 1 to the left"
    assert im[px(-1.0, -1.0)] == 1
    w2 = cam_world()
    cam2 = w2.add_sensor(ImageCamera(size=(40, 40), extent=7.0, mode="labels", fov=np.pi / 2, occlude=False))
    w2.step(1)
    w2.pos.assign(np.array([[0, 0, 0], [-1.5, 0, 0], [4, -4, 0]], np.float32))
    h = w2.heading.numpy()
    h[0] = [0, 1, 0]
    w2.heading.assign(h)
    im2 = cam2.render([0])[0]
    m2 = cam2.meters_per_pixel
    assert im2[int(20 + 2 / m2), 20] == UNKNOWN, "behind the agent is outside a 90 degree fov"
    assert im2[int(20 - 3.5 / m2), 20] == 1, "not occluded"
    assert im2[0, 0] in (WALL, UNKNOWN)


def test_image_rgb_legend_noise_dropout():
    w = world()
    ramp(w)
    w.use(Regions([Region("nest", center=(-3, -3), radius=1.5)]))
    w.add_objects(np.array([[1.0, 1.0], [-2, 2]]), shape="disc", radius=0.3, type_id=1)
    cam = w.add_sensor(ImageCamera(size=(32, 32), field="food", pixel_noise=5.0), agents=np.arange(10))
    w.step(25)
    a = cam.render(np.arange(10))
    b = cam.render(np.arange(10))
    assert a.shape == (10, 32, 32, 3) and a.dtype == np.uint8 and np.array_equal(a, b), "same tick, same noise"
    assert cam.images(20) == [] and len(cam.images(3)) == 1
    assert "top-down" in cam.legend() and cam.describe(0) and cam.describe(20) == []
    off = w.add_sensor(ImageCamera(size=(8, 8), dropout=1.0, name="off", mode="labels"))
    assert (off.render([0, 1]) == UNKNOWN).all()


def test_image_continuous_equals_on_demand():
    w = world()
    ramp(w)
    cont = w.add_sensor(ImageCamera(size=(16, 24), field="food", on_demand=False, name="cont"))
    lazy = w.add_sensor(ImageCamera(size=(16, 24), field="food", name="lazy"))
    w.step(int(w.ticks_per_skill))  # ends on a skill period boundary: positions moved since sensing
    w.step(0)
    t0 = w.last_sense_tick
    assert cont.outputs["image"].shape == (w.n, 16 * 24 * 3)
    # re-render at the sensing state: pos at that time is not kept, so compare at a tick right after a sense
    w2 = world()
    ramp(w2)
    c2 = w2.add_sensor(ImageCamera(size=(16, 24), field="food", on_demand=False, name="cont"))
    l2 = w2.add_sensor(ImageCamera(size=(16, 24), field="food", name="lazy"))
    p, h = sense(w2, 2)
    pos, hd = w2.pos.numpy(), w2.heading.numpy()
    pos[:, :2], hd[:, :2] = p, h  # back to the state the continuous camera saw
    w2.pos.assign(pos)
    w2.heading.assign(hd)
    assert np.array_equal(c2.read("image").reshape(-1, 16, 24, 3), l2.render(np.arange(w2.n)))
    assert t0 >= 0
    obs = observation(w2, ["cont.image", "cont.valid"], ids=[0, 1])
    assert obs.shape == (2, 16 * 24 * 3 + 1) and obs.max() <= 1.0


# ---- describe() of every sensor, through Cognition's localize -----------------------------------
def test_describe_every_sensor():
    w = world(n=60)
    ramp(w)
    w.add_objects(np.array([[0.5, 0.5]]), shape="disc", radius=0.3)
    sensors = [Contact(), Lidar(n_beams=16), Neighbors(), Proprioception(attributes=()), RangeBearing(), SemanticCamera(),
               ObjectSensor(), HomeVector(), FieldSensor("food", patch=2), ImageCamera(size=(8, 8))]
    for s in sensors:
        w.add_sensor(s)
    w.sensors["rab"].send(np.arange(w.n), np.ones((w.n, 4)))
    w.step(60)
    for s in sensors:
        assert hasattr(s, "describe"), s.name
        d = s.describe(0)
        assert isinstance(d, list) and all(isinstance(x, dict) for x in d), s.name
        refs = {"neighbor:0": int(w.nbr.numpy()[0])} if w.nbr_count.numpy()[0] else {}
        json.dumps(localize(d, dict(refs)))
    nb = w.sensors["neighbors"].describe(0)
    loc = localize(nb, {})
    assert all(isinstance(x["id"], str) for x in loc), loc
    assert w.sensors["lidar"].describe(0)[-1]["nearest"]
    assert observation(w, ["lidar.ranges", "field_food.patch", "contact.bumped"]).shape == (w.n, 16 + 4 + 1)


# ---- the VLM path end to end ------------------------------------------------------------------
SEEN = []


class Handler(http.server.BaseHTTPRequestHandler):
    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        user = [m for m in body["messages"] if m["role"] == "user"][-1]
        parts = user["content"] if isinstance(user["content"], list) else [{"type": "text", "text": user["content"]}]
        imgs = [p["image_url"]["url"] for p in parts if p["type"] == "image_url"]
        SEEN.append({"n_images": len(imgs), "first": imgs[0][:40] if imgs else None,
                     "size": _png_size(imgs[0]) if imgs else None})
        ans = json.dumps({"skill_calls": [{"skill": "flock", "args": {}}]})
        out = json.dumps({"choices": [{"message": {"content": ans}}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}})
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(out.encode())

    def log_message(self, *a):
        pass


class Server(http.server.ThreadingHTTPServer):
    request_queue_size = 256  # the gateway opens many connections at once: a short backlog drops some on slow machines


def _png_size(url):
    from PIL import Image

    raw = base64.b64decode(url.split(",", 1)[1])
    return Image.open(io.BytesIO(raw)).size


def test_vlm_remote_gateway_gets_images():
    pytest.importorskip("PIL")
    SEEN.clear()
    srv = Server(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/v1"
    w = world(n=30)
    ramp(w)
    cam = w.add_sensor(ImageCamera(size=(24, 32), field="food"), agents=np.arange(10))
    gw = RemoteGateway(url, model="mock-vlm", latency=FixedLatency(0.5))
    fmt = ChatFormatter(JsonFormatter(), system="You are a robot. " + cam.legend(), images=cam.images)
    ctrl = ModelController(gw, fmt, max_tokens=32)
    cog = Cognition(w, [(np.arange(20), ctrl)], CognitionConfig(heartbeat=1.0, cooldown=0.2), gateway=gw,
                    sensors={"image": cam.describe})
    w.step(int(4 * w.cfg.physics_hz))
    # Requests go out from a thread pool: the last one may still be on its way to the server when the run ends.
    # Wait for every answer before counting what the server received (cam.renders counts at submission).
    gw.drain(w.time)
    cog.close()
    srv.shutdown()
    gw.close()
    # A failed request becomes an invalid decision that wakes the agent again, so it renders once more.
    assert gw.stats.http_errors == 0, gw.stats.http_errors
    with_img = [s for s in SEEN if s["n_images"]]
    assert len(SEEN) > 20 and with_img and len(SEEN) > len(with_img), (len(SEEN), len(with_img))
    assert all(s["size"] == (32, 24) and s["first"].startswith("data:image/png;base64,") for s in with_img)
    wakes_mounted = len(with_img)
    assert cam.renders == wakes_mounted, (cam.renders, wakes_mounted)  # rendered only for woken camera carriers


def test_vlm_function_backend_request_images():
    got = []

    def fn(r):
        got.append((r.agent_id, len(r.images or []), None if not r.images else r.images[0].shape))
        return json.dumps({"skill_calls": [{"skill": "flock", "args": {}}]})

    w = world(n=20)
    cam = w.add_sensor(ImageCamera(size=(16, 16)), agents=[0, 1, 2])
    gw = FunctionBackend(fn, latency=FixedLatency(0.3))
    ctrl = ModelController(gw, ChatFormatter(images=cam.images), max_tokens=16)
    Cognition(w, [(np.arange(6), ctrl)], CognitionConfig(heartbeat=1.0, cooldown=0.2), gateway=gw)
    w.step(int(3 * w.cfg.physics_hz))
    assert got and all((k == 1) == (a < 3) for a, k, _ in got), got[:8]
    assert all(s == (16, 16, 3) for a, k, s in got if k)


# ---- checkpoints ----------------------------------------------------------------------------------
def ck_world():
    w = world(n=50, seed=5)
    ramp(w)
    w.add_sensor(FieldSensor("food", patch=3, noise=GaussianNoise(0.05)))
    w.add_sensor(ImageCamera(size=(12, 12), field="food", pixel_noise=3.0, on_demand=False, name="cont", rate_hz=10))
    w.add_sensor(ImageCamera(size=(12, 12), pixel_noise=3.0, name="lazy"), agents=np.arange(5))
    return w


def test_checkpoint_round_trip():
    a = ck_world()
    a.step(150)
    blob = a.snapshot()
    a.step(150)
    b = ck_world()
    b.restore(blob)
    b.step(150)
    for name, s in a.sensors.items():
        for k in [*s.outputs, "valid"]:
            assert np.array_equal(s.read(k), b.sensors[name].read(k)), (name, k)
    assert np.array_equal(a.sensors["lazy"].render(np.arange(5)), b.sensors["lazy"].render(np.arange(5)))
    assert np.array_equal(a.pos.numpy(), b.pos.numpy())


# ---- scenario files -------------------------------------------------------------------------------
def test_scenario_declares_new_sensors():
    from murmind import scenario

    raw = {"world": {"half_size": 10.0, "device": "cpu"}, "duration": 2.0, "metrics": {"every": 1.0, "log": ["order"]},
           "fields": {"food": {"type": "random", "length": 3.0, "total": 100.0}} if False else None,
           "agents": [{"name": "a", "count": 20, "placement": {"shape": "uniform", "extent": 0.5},
                       "subsets": [{"name": "v", "count": 4,
                                    "controller": {"type": "model", "backend": "fn",
                                                   "formatter": {"type": "chat", "images": "image"}}}]}],
           "backends": {"fn": {"type": "function", "fn": {"ref": "_refs:image_model"}, "latency": "fixed:0.3"}},
           "sensors": [{"type": "image_camera", "size": [16, 16], "agents": ["v"]},
                       {"type": "neighbors", "agents": ["v"]}],
           "cognition": {"heartbeat": 1.0, "observe_sensors": ["image", "neighbors"]}}
    raw.pop("fields")
    sc = scenario.load(raw)
    _refs.SCENARIO_IMAGES.clear()
    r = sc.run(device="cpu")
    seen = _refs.SCENARIO_IMAGES
    assert seen and all(k == 1 for k in seen), seen[:5]
    bad = json.loads(json.dumps(raw))
    bad["sensors"][0]["sizes"] = 3
    with pytest.raises(scenario.ScenarioError, match="sizes"):
        scenario.load(bad).build()
    assert r is not None
