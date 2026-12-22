"""Pluggable sensors (design 11.5) and the skill-level range-and-bearing channel (11.6).

    from murmind.sensors import Contact, Lidar, Neighbors, Proprioception, RangeBearing, SemanticCamera

    world.add_sensor(Lidar(n_beams=32, max_range=8.0), types=[1])   # only agents of type 1 carry it
    world.add_sensor(Contact())                                     # all agents
    world.step(100)
    world.sensors["lidar"].read("ranges")                           # numpy (N, 32)
    world.add_sensor("semantic_camera", k=6)                        # by registered name (murmind.registry)
    world.add_sensor(FieldSensor("food", patch=5))                  # samples of a field around the agent
    cam = world.add_sensor(ImageCamera(size=(48, 48)), agents=ids)  # images for vision-language models

Every built-in sensor has `describe(i)`: agent i's reading as a list of plain dicts for a prompt
(Cognition(sensors={name: sensor.describe})), and its outputs are per-agent arrays that skills bind
("sensor:<name>.<output>") and reinforcement learning reads (`observation`). The image camera also
gives images (`images`, for ChatFormatter(images=...)).

See `murmind.sensors.base` for writing a sensor and for reading outputs in Warp kernels.
"""

import numpy as np

from murmind import registry
from murmind.sensors.base import GaussianNoise, Sensor, SensorLog, sensor_start
from murmind.sensors.camera import SemanticCamera
from murmind.sensors.contact import Contact
from murmind.sensors.field import FieldSensor
from murmind.sensors.home import HomeVector
from murmind.sensors.lidar import Lidar
from murmind.sensors.neighbors import Neighbors
from murmind.sensors.proprio import Proprioception
from murmind.sensors.rab import RangeBearing

for _name, _cls in (("contact", Contact), ("lidar", Lidar), ("neighbors", Neighbors), ("proprioception", Proprioception),
                    ("semantic_camera", SemanticCamera), ("range_bearing", RangeBearing),
                    ("home_vector", HomeVector), ("field", FieldSensor)):
    registry.register("sensor", _name, _cls, description=(_cls.__doc__ or "").split("\n")[0])
registry.register("channel", "range_bearing", RangeBearing, description="skill-level local broadcast with range and bearing")



class _Lazy:
    """A sensor class imported on first use, with the class's signature (so configuration files can check options)."""

    def __init__(self, load):
        self.load = load

    def __call__(self, **kwargs):
        return self.load()(**kwargs)

    @property
    def __signature__(self):
        import inspect

        return inspect.signature(self.load())


registry.register("sensor", "objects", _Lazy(lambda: _object_sensor()),
                  description="nearest objects: range, bearing, size, type, holders (murmind.objects)")
registry.register("sensor", "image_camera", _Lazy(lambda: _image_camera()),
                  description="egocentric top-down image of the surroundings, for vision-language models")


def _object_sensor():
    from murmind.sensors.objects import ObjectSensor  # loaded on use: it needs murmind.objects

    return ObjectSensor


def _image_camera():
    from murmind.sensors.image import ImageCamera  # loaded on use: it needs murmind.objects and murmind.regions

    return ImageCamera


def observation(world, keys, ids=None) -> np.ndarray:
    """Sensor outputs of agents `ids` (all if None) as one float32 matrix (len(ids), sum of output sizes), in the
    order of `keys` ("<sensor>.<output>" or "<sensor>.valid"), e.g. for reinforcement learning. Image outputs
    (uint8) are scaled to 0..1."""
    cols = []
    for key in keys:
        name, _, out = key.rpartition(".")
        s = world.sensors[name]
        x = s.read(out)
        x = x if ids is None else x[np.asarray(ids)]
        x = x.reshape(len(x), -1)
        cols.append(x.astype(np.float32) / 255.0 if x.dtype == np.uint8 else x.astype(np.float32))
    return np.concatenate(cols, axis=1) if cols else np.zeros((world.n if ids is None else len(ids), 0), np.float32)


def __getattr__(name):
    if name == "ObjectSensor":
        return _object_sensor()
    if name == "ImageCamera":
        return _image_camera()
    raise AttributeError(f"module 'murmind.sensors' has no attribute {name!r}")


__all__ = ["ObjectSensor", "Contact", "FieldSensor", "GaussianNoise", "HomeVector", "ImageCamera", "Lidar", "Neighbors", "Proprioception", "RangeBearing", "SemanticCamera",
           "Sensor", "SensorLog", "observation", "sensor_start"]
