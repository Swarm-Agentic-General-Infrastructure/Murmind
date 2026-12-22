"""Pluggable sensors (design 11.5) and the skill-level range-and-bearing channel (11.6).

    from murmind.sensors import Contact, Lidar, Neighbors, Proprioception, RangeBearing, SemanticCamera

    world.add_sensor(Lidar(n_beams=32, max_range=8.0), types=[1])   # only agents of type 1 carry it
    world.add_sensor(Contact())                                     # all agents
    world.step(100)
    world.sensors["lidar"].read("ranges")                           # numpy (N, 32)
    world.add_sensor("semantic_camera", k=6)                        # by registered name (murmind.registry)

See `murmind.sensors.base` for writing a sensor and for reading outputs in Warp kernels.
"""

from murmind import registry
from murmind.sensors.base import GaussianNoise, Sensor, SensorLog, sensor_start
from murmind.sensors.camera import SemanticCamera
from murmind.sensors.contact import Contact
from murmind.sensors.home import HomeVector
from murmind.sensors.lidar import Lidar
from murmind.sensors.neighbors import Neighbors
from murmind.sensors.proprio import Proprioception
from murmind.sensors.rab import RangeBearing

for _name, _cls in (("contact", Contact), ("lidar", Lidar), ("neighbors", Neighbors), ("proprioception", Proprioception),
                    ("semantic_camera", SemanticCamera), ("range_bearing", RangeBearing),
                    ("home_vector", HomeVector)):
    registry.register("sensor", _name, _cls, description=(_cls.__doc__ or "").split("\n")[0])
registry.register("channel", "range_bearing", RangeBearing, description="skill-level local broadcast with range and bearing")

registry.register("sensor", "objects", lambda **kw: _object_sensor()(**kw),
                  description="nearest objects: range, bearing, size, type, holders (murmind.objects)")


def _object_sensor():
    from murmind.sensors.objects import ObjectSensor  # loaded on use: it needs murmind.objects

    return ObjectSensor


def __getattr__(name):
    if name == "ObjectSensor":
        return _object_sensor()
    raise AttributeError(f"module 'murmind.sensors' has no attribute {name!r}")


__all__ = ["ObjectSensor", "Contact", "GaussianNoise", "HomeVector", "Lidar", "Neighbors", "Proprioception", "RangeBearing", "SemanticCamera",
           "Sensor", "SensorLog", "sensor_start"]
