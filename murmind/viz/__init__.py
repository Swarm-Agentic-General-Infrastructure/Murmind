"""Visualization of recordings (optional: `pip install murmind[viz]`; the simulator never needs it).

    render      top-down video or frames of one recording, or several side by side
                (python -m murmind.viz render run.mrec --out run.mp4)
    replay      the recording in the Rerun desktop viewer, with a timeline to scrub
                (python -m murmind.viz replay run.mrec); LiveViewer streams a running World

Rendering is numpy and Pillow (ffmpeg for MP4 and GIF, scipy for cluster colors); replay needs
rerun-sdk. Photoreal renders go through the OpenUSD export (murmind.export) and Isaac Sim.
"""

from murmind._optional import need

need("PIL.Image", "viz", "murmind.viz")

from murmind.viz.canvas import Canvas, View  # noqa: E402
from murmind.viz.color import ClusterTracker, ColorRule, Legend, colormap  # noqa: E402
from murmind.viz.render import (Agents, Camera, Captions, FieldLayer, Floor, Follow, FovWedge, Keyframes, Layer, Objects,  # noqa: E402
                                Obstacles, Panel, Pulses, Rays, Regions, Renderer, Rings, Style, Trails, read_decisions, render)

__all__ = ["Agents", "Camera", "Canvas", "Captions", "ClusterTracker", "ColorRule", "FieldLayer", "Floor", "Follow", "FovWedge",
           "Keyframes", "Layer", "Legend", "Objects", "Obstacles", "Panel", "Pulses", "Rays", "Regions", "Renderer", "Rings",
           "Style", "Trails", "View", "colormap", "read_decisions", "render"]
