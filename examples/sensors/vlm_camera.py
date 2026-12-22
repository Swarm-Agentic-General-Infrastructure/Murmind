"""Vision-language agents: each model-controlled robot gets its own camera image and field reading.

A swarm flocks by rule among pillars, over a food field, with a nest region and a few objects.
Some robots are controlled by a model, one request per robot. They carry an image camera and a
field sensor: when one wakes, its camera renders a small top-down picture of its own
surroundings (only for the robots being woken), and the request carries that image next to the
text observation (with the field reading). The model here is a stand-in that reads the image it
receives and notes which side is greener (richer); any OpenAI-compatible VLM server can take
its place (`--server`). The script saves a strip of the images the model received.

    python examples/sensors/vlm_camera.py --n 400 --models 16 --seconds 20 --device cpu
    python examples/sensors/vlm_camera.py --server http://localhost:8000/v1 --model Qwen/Qwen2.5-VL-7B-Instruct
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from murmind import AgentSpec, Skill, World, WorldConfig, skillkit
from murmind.cognition import Cognition, CognitionConfig
from murmind.fields import FieldGrid
from murmind.inference import FixedLatency, FunctionBackend, ModelController, RemoteGateway
from murmind.models import ChatFormatter, JsonFormatter
from murmind.regions import Region, Regions
from murmind.scenes import pillars
from murmind.sensors import FieldSensor, ImageCamera

SYSTEM = ("You are one robot of a swarm, looking for food. Answer with JSON: "
          '{"skill_calls": [{"skill": <one of your skills>, "args": {...}}], "memory": {...}}.')


def stand_in_vlm(received: list):
    """A stand-in for a VLM: looks at the image it received, notes which side is greener (more food), and flocks."""

    def answer(request) -> str:
        img = np.asarray(request.images[0]) if request.images else None
        received.append((request.agent_id, img))
        if img is None:
            return json.dumps({"skill_calls": [{"skill": "flock", "args": {}}]})
        g = img[..., 1].astype(float) - img[..., 0]
        w = img.shape[1]
        side = "left" if g[:, : w // 2].mean() > g[:, w // 2:].mean() else "right"
        return json.dumps({"skill_calls": [{"skill": "flock", "args": {}}], "memory": {"richer_side": side}})

    return answer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--models", type=int, default=16, help="robots controlled by the model")
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--half", type=float, default=15.0)
    ap.add_argument("--size", type=int, default=48, help="image side [pixels]")
    ap.add_argument("--server", default=None, help="OpenAI-compatible VLM server (default: a stand-in)")
    ap.add_argument("--model", default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--figure", default="vlm_camera.png")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    scene = pillars(args.half, 0.06, size=2.0, seed=args.seed)
    type_id = (np.arange(args.n) < args.models).astype(int)  # type 1: model-controlled
    world = World(WorldConfig(half_size=args.half, device=args.device, seed=args.seed),
                  AgentSpec(pos=scene.sample_free(args.n, rng), radius=0.2, sense_radius=3.0, k_nearest=7, type_id=type_id),
                  scene.env)
    world.set_skill(slice(None), Skill.FLOCK, skillkit.get("flock").row())
    g = FieldGrid.arena(args.half, 0.5)
    yy, xx = np.mgrid[0:g.shape[0], 0:g.shape[1]] * g.cell - args.half
    food = np.exp(-((xx - 6) ** 2 + (yy - 4) ** 2) / 30.0) + 0.6 * np.exp(-((xx + 7) ** 2 + (yy + 6) ** 2) / 15.0)
    world.add_field("food", g, init=food.astype(np.float32))
    world.use(Regions([Region("nest", center=(0.0, 0.0), radius=2.0)]))
    world.add_objects(scene.sample_free(12, rng), shape="disc", radius=0.3, type_id=0)

    models = np.arange(args.models)
    cam = world.add_sensor(ImageCamera(size=(args.size, args.size), extent=4.0, field="food", field_range=(0.0, 1.0)),
                           agents=models)
    smell = world.add_sensor(FieldSensor("food", patch=3, spacing=1.0), agents=models)

    received: list = []
    if args.server:
        backend = RemoteGateway(args.server, model=args.model, latency=FixedLatency(1.0))
    else:
        backend = FunctionBackend(stand_in_vlm(received), latency=FixedLatency(1.0))
    fmt = ChatFormatter(JsonFormatter(), system=SYSTEM + "\n" + cam.legend(), images=cam.images)
    ctrl = ModelController(backend, fmt, max_tokens=128)
    cog = Cognition(world, [(models, ctrl)], CognitionConfig(heartbeat=3.0, cooldown=1.0), gateway=backend,
                    sensors={"food": smell.describe, "camera": cam.describe})
    world.step(int(args.seconds * world.cfg.physics_hz))

    print(f"{cog.stats['decisions']} decisions, {cam.renders} images rendered for {args.models} model robots "
          f"({args.n} robots in all)")
    print("field reading of robot 0:", json.dumps(smell.describe(0)))
    if received and args.figure:
        import matplotlib.pyplot as plt

        shots = [(a, im) for a, im in received if im is not None][:8]
        fig, axes = plt.subplots(1, len(shots), figsize=(2 * len(shots), 2.2))
        for ax, (a, im) in zip(np.atleast_1d(axes), shots):
            ax.imshow(im, interpolation="nearest")
            ax.set_title(f"robot {a}", fontsize=8)
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(args.figure, dpi=120)
        print("saved", args.figure)


if __name__ == "__main__":
    main()
