"""Seeing neighbors and acting on them: the Neighbors sensor's range and `holding`, the foraging skills back_trail,
follow_neighbor and disperse, and the primitives example's observation of the robots in sight and its offer filter."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from murmind import AgentSpec, World, WorldConfig, foraging  # noqa: F401  (registers the foraging skills)
from murmind.sensors import HomeVector, Neighbors

DEV = "cpu"


def world(pos, heading, holding=(), objects=((9.0, 9.0),), max_range=3.0, sense=3.0):
    """Agents at `pos` with headings (angles), the objects (far away by default); agent a holds object o for (a, o)
    in `holding`. Sensors: home vector (home at the origin), neighbors with holding."""
    pos = np.asarray(pos, float)
    w = World(WorldConfig(half_size=10.0, seed=0, device=DEV, cuda_graph=False),
              AgentSpec(pos=pos, radius=0.15, k_nearest=7, sense_radius=sense))
    h = w.heading.numpy()
    h[:, 0], h[:, 1] = np.cos(heading), np.sin(heading)
    w.heading.assign(h)
    w.add_objects(np.asarray(objects, float), radius=0.1, mass=1.0)
    for a, o in holding:
        held = w.objects.held.numpy()
        held[a] = o
        w.objects.held.assign(held)
    w.add_sensor(HomeVector((0.0, 0.0)))
    w.add_sensor(Neighbors(max_range=max_range, holding=True))
    return w


def run(w, ids, skill, params, seconds=2.0):
    w.set_skill(ids, skill, params)
    w.step(int(seconds * w.cfg.physics_hz))
    return w.pos.numpy()[:, :2], w.status.numpy()


def test_sensor_range_and_holding():
    w = world([(0, 0), (1, 0), (2.5, 0), (4, 0)], [0, 0, 0, 0], holding=[(2, 0)], objects=((2.5, 0.4),), max_range=3.0,
              sense=5.0)
    w.step(w.ticks_per_skill)
    s = w.sensors["neighbors"]
    d = s.describe(0)
    assert [x["id"] for x in d] == [1, 2]  # the agent at 4 m is beyond the sensor's range (the world's radius is 5 m)
    assert [x["holding"] for x in d] == [-1, 0]
    w2 = world([(0, 0), (1, 0)], [0, 0])
    w2.step(w2.ticks_per_skill)
    assert "holding" in w2.sensors["neighbors"].outputs and Neighbors().max_range == 0.0


def test_back_trail_walks_against_the_carrier():
    # the carrier at (1, 0) heads toward -x (home); the trail leads to +x, behind it
    w = world([(0, 0), (1, 0)], [0.0, np.pi], holding=[(1, 0)])
    w.set_skill([1], "stop")
    p, st = run(w, [0], "back_trail", {"speed": 0.5, "behind": 4.0, "sense": 0.5})
    assert p[0, 0] > 0.5 and abs(p[0, 1]) < 0.3
    assert st[0] == 0
    # nobody carries: fails
    w = world([(0, 0), (1, 0)], [0.0, np.pi])
    w.set_skill([1], "stop")
    p, st = run(w, [0], "back_trail", {"speed": 0.5, "behind": 4.0, "sense": 0.5}, 0.5)
    assert st[0] == 2 and np.allclose(p[0], (0, 0), atol=0.05)


def test_back_trail_keeps_the_point_and_stops_at_a_seed():
    w = world([(0, 0), (0.5, 0)], [0.0, np.pi], holding=[(1, 0)], objects=((9, 9), (2.0, 0.0)))
    w.set_skill([1], "stop")
    p, st = run(w, [0], "back_trail", {"speed": 0.5, "behind": 4.0, "sense": 0.5}, 6.0)
    assert st[0] == 1 and 1.0 < p[0, 0] < 2.0  # done: the free seed at (2, 0) came into sight


def test_follow_neighbor_filters():
    # an unladen robot at (1, 1) heading away from home (+x, +y)
    w = world([(0, 0), (1, 1)], [0.0, np.pi / 4])
    w.set_skill([1], "stop")
    p, st = run(w, [0], "follow_neighbor", {"speed": 0.5, "gap": 0.5, "carrying": 0, "outbound": 1, "sense": 0.5})
    assert st[0] == 0 and p[0, 0] > 0.2 and p[0, 1] > 0.2
    for carrying, outbound, heading in ((1, 0, np.pi / 4), (0, 1, -3 * np.pi / 4)):
        w = world([(0, 0), (1, 1)], [0.0, heading])
        w.set_skill([1], "stop")
        _, st = run(w, [0], "follow_neighbor", {"speed": 0.5, "gap": 0.5, "carrying": carrying, "outbound": outbound,
                                                 "sense": 0.5}, 0.5)
        assert st[0] == 2


def test_disperse_moves_away_until_clear():
    w = world([(0, 0), (-0.6, 0), (0, -0.6), (0.3, 3.0)], [0, 0, 0, 0], holding=[(3, 0)])
    w.set_skill([1, 2, 3], "stop")
    p, st = run(w, [0], "disperse", {"speed": 0.5, "radius": 1.5, "carrying": 0}, 1.0)
    assert p[0, 0] > 0.1 and p[0, 1] > 0.1  # away from both
    p, st = run(w, [0], "disperse", {"speed": 0.5, "radius": 1.5, "carrying": 0}, 6.0)
    assert st[0] == 1  # none within 1.5 m (the carrier does not count)
    d = np.hypot(*(p[[1, 2]] - p[0]).T)
    assert (d >= 1.45).all()


# ---- the primitives example ----------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples" / "skill_evolution"))


def obs(neighbors, x=2.0, y=0.0, heading=(1.0, 0.0)):
    return SimpleNamespace(sensors={"home": [{"est_x": x, "est_y": y, "distance": np.hypot(x, y)}], "neighbors": neighbors},
                           heading=heading)


def test_observation_lines():
    import primitives

    o = obs([{"id": "neighbor:0", "range": 1.0, "bearing_deg": 90.0, "heading_deg": 180.0, "holding": 3},
             {"id": "neighbor:1", "range": 2.0, "bearing_deg": 0.0, "heading_deg": 0.0, "holding": -1}])
    lines = primitives.robot_lines(o)
    assert lines == ["robots in sight: 2",
                     "- carrying a seed, at (2.0, 1.0), 1.0 m away, heading 180 deg, toward home",
                     "- not carrying, at (4.0, 0.0), 2.0 m away, heading 0 deg, away from home"]
    assert primitives.robot_lines(obs([])) == ["robots in sight: none"]
    many = [{"range": 0.5 + k, "bearing_deg": 0.0, "heading_deg": 0.0, "holding": -1} for k in range(7)]
    assert len(primitives.robot_lines(obs(many))) == 1 + primitives.NEIGHBOR_K


def test_offer_filter():
    import primitives

    ctl = SimpleNamespace(s=SimpleNamespace(world=SimpleNamespace(objects=SimpleNamespace(held=SimpleNamespace(
        numpy=lambda: np.array([-1, 4]))))), memory={"site": {}}, libs=None, social=True, base=primitives.base(True))
    offer = lambda a, o: primitives.PrimitiveForagers.offer(ctl, a, o)  # noqa: E731
    carrier = {"range": 2.5, "bearing_deg": 0.0, "heading_deg": 180.0, "holding": 1}
    out_free = {"range": 2.5, "bearing_deg": 0.0, "heading_deg": 0.0, "holding": -1}
    near_in = {"range": 1.0, "bearing_deg": 180.0, "heading_deg": 0.0, "holding": -1}  # at (1, 0) heading +x: outbound
    assert set(offer(0, obs([]))) == {"search_step"}
    assert set(offer(0, obs([carrier]))) == {"search_step", "toward_carrier"}
    assert set(offer(0, obs([out_free]))) == {"search_step", "follow"}
    assert set(offer(0, obs([{**near_in, "heading_deg": 180.0}]))) == {"search_step", "spread"}
    assert set(offer(1, obs([carrier, out_free, near_in]))) == {"carry_step", "release"}  # agent 1 carries
    ctl.social = False
    assert set(offer(0, obs([carrier, out_free, near_in]))) == {"search_step"}
    assert primitives.first_primitive("toward_carrier") == "toward_carrier"


def test_mock_uses_offered_social_primitives():
    import json

    import primitives

    m = primitives.mock_model(2.0, 5.0, social=True)
    text = ("time: 5 s\nevent: x\nyou: not carrying; skill search_step (ended)\nposition: (3.0, 0.0), 3.0 m from home\n"
            "free seeds in sight: none\nlast pick-up: none yet\nrobots in sight: 1\n- carrying a seed, at (3.5, 0.0), 0.5 m "
            "away, heading 180 deg, toward home\ninbox: empty\nskills you can use now: search_step, toward_carrier, follow")
    assert json.loads(m(text))["skill_calls"][0]["skill"] == "toward_carrier"
    plain = primitives.mock_model(2.0, 5.0)
    assert json.loads(plain(text))["skill_calls"][0]["skill"] == "search_step"
