"""Export a recording to OpenUSD.

The swarm becomes one `UsdGeom.PointInstancer`: one prototype per agent type, per-agent scale
from the recorded radius, and time-sampled positions and orientations. Units are meters, Z up,
one time code per recorded frame. Agents that are dead in a frame (the "alive" field) are hidden
in it (time-sampled invisibleIds). The arena floor and walls are added as plain geometry. Objects
(murmind.objects), if recorded, are a second PointInstancer with a cylinder and a box prototype,
time-sampled sizes, positions and orientations, and removed objects hidden. Regions
(murmind.regions), if recorded, are flat discs and boxes on the floor under /World/Regions.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from murmind.recording import Recording

# Default look per type_id; unknown types fall back to the last entry.
DEFAULT_PROTOTYPES = [
    {"shape": "cylinder", "height": 1.0, "color": (0.16, 0.47, 0.71)},
    {"shape": "cylinder", "height": 1.0, "color": (0.89, 0.47, 0.13)},
    {"shape": "cylinder", "height": 1.0, "color": (0.30, 0.62, 0.32)},
    {"shape": "cylinder", "height": 1.0, "color": (0.55, 0.55, 0.55)},
]


def _prototype(stage, path: str, shape: str, height: float):
    """Unit-radius body standing on z=0; scaled per instance by the agent radius."""
    from pxr import Gf, UsdGeom

    xf = UsdGeom.Xform.Define(stage, path)
    if shape == "sphere":
        g = UsdGeom.Sphere.Define(stage, f"{path}/body")
        g.CreateRadiusAttr(1.0)
        UsdGeom.XformCommonAPI(g).SetTranslate(Gf.Vec3d(0, 0, 1.0))
    elif shape == "box":
        g = UsdGeom.Cube.Define(stage, f"{path}/body")
        g.CreateSizeAttr(2.0)
        UsdGeom.XformCommonAPI(g).SetScale(Gf.Vec3f(1.0, 1.0, height / 2))
        UsdGeom.XformCommonAPI(g).SetTranslate(Gf.Vec3d(0, 0, height / 2))
    else:
        g = UsdGeom.Cylinder.Define(stage, f"{path}/body")
        g.CreateRadiusAttr(1.0)
        g.CreateHeightAttr(height)
        g.CreateAxisAttr("Z")
        UsdGeom.XformCommonAPI(g).SetTranslate(Gf.Vec3d(0, 0, height / 2))
    # Nose marker so heading is visible.
    nose = UsdGeom.Cube.Define(stage, f"{path}/nose")
    nose.CreateSizeAttr(1.0)
    UsdGeom.XformCommonAPI(nose).SetScale(Gf.Vec3f(0.6, 0.25, 0.25))
    UsdGeom.XformCommonAPI(nose).SetTranslate(Gf.Vec3d(0.8, 0, height if shape != "sphere" else 1.6))
    return xf, [g, nose]


def _objects(stage, rec: Recording, frames: np.ndarray, height: float) -> None:
    from pxr import Gf, UsdGeom, Vt

    inst = UsdGeom.PointInstancer.Define(stage, "/World/Objects")
    disc = UsdGeom.Cylinder.Define(stage, "/World/Objects/Prototypes/disc")
    disc.CreateRadiusAttr(1.0)
    disc.CreateHeightAttr(1.0)
    disc.CreateAxisAttr("Z")
    UsdGeom.XformCommonAPI(disc).SetTranslate(Gf.Vec3d(0, 0, 0.5))
    box = UsdGeom.Cube.Define(stage, "/World/Objects/Prototypes/box")
    box.CreateSizeAttr(2.0)
    UsdGeom.XformCommonAPI(box).SetScale(Gf.Vec3f(1.0, 1.0, 0.5))
    UsdGeom.XformCommonAPI(box).SetTranslate(Gf.Vec3d(0, 0, 0.5))
    for g in (disc, box):
        g.CreateDisplayColorAttr([Gf.Vec3f(0.80, 0.62, 0.20)])
    inst.CreatePrototypesRel().SetTargets([disc.GetPath(), box.GetPath()])
    m = rec.n_objects
    inst.CreateIdsAttr(Vt.Int64Array.FromNumpy(np.arange(m, dtype=np.int64)))
    attrs = [inst.CreateProtoIndicesAttr(), inst.CreateScalesAttr(), inst.CreatePositionsAttr(),
             inst.CreateOrientationsAttr(), inst.CreateInvisibleIdsAttr()]
    p3 = np.zeros((m, 3), np.float32)
    s3 = np.full((m, 3), height, np.float32)
    q = np.zeros((m, 4), np.float16)
    for code, i in enumerate(frames):
        f = rec.frame(int(i))
        p3[:, :2] = f["obj_pos"]
        s3[:, :2] = f["obj_size"]
        half = 0.5 * f["obj_angle"].astype(np.float32)
        q[:, 2], q[:, 3] = np.sin(half), np.cos(half)
        vals = [Vt.IntArray(f["obj_shape"].astype(int).tolist()), Vt.Vec3fArray.FromNumpy(s3), Vt.Vec3fArray.FromNumpy(p3),
                Vt.QuathArray.FromNumpy(q), Vt.Int64Array.FromNumpy(np.flatnonzero(f["obj_alive"] == 0).astype(np.int64))]
        for a, v in zip(attrs, vals):
            a.Set(v, code)


def _regions(stage, regions: list[dict], height: float = 0.01) -> None:
    from pxr import Gf, UsdGeom

    UsdGeom.Xform.Define(stage, "/World/Regions")
    for k, r in enumerate(regions):
        path = f"/World/Regions/region_{k:02d}"
        if r["shape"] == "polygon":  # outline: one closed linear curve per ring
            g = UsdGeom.BasisCurves.Define(stage, path)
            rings = [[*ring, ring[0]] for ring in r["rings"]]
            g.CreateTypeAttr("linear")
            g.CreateCurveVertexCountsAttr([len(x) for x in rings])
            g.CreatePointsAttr([Gf.Vec3f(float(x), float(y), height) for ring in rings for x, y in ring])
            g.CreateWidthsAttr([0.05])
        elif r["shape"] == "box":
            x0, y0, x1, y1 = (float(v) for v in r["box"])
            g = UsdGeom.Cube.Define(stage, path)
            g.CreateSizeAttr(2.0)
            UsdGeom.XformCommonAPI(g).SetTranslate(Gf.Vec3d((x0 + x1) / 2, (y0 + y1) / 2, height / 2))
            UsdGeom.XformCommonAPI(g).SetScale(Gf.Vec3f((x1 - x0) / 2, (y1 - y0) / 2, height / 2))
        else:
            g = UsdGeom.Cylinder.Define(stage, path)
            g.CreateRadiusAttr(float(r["radius"]))
            g.CreateHeightAttr(height)
            g.CreateAxisAttr("Z")
            UsdGeom.XformCommonAPI(g).SetTranslate(Gf.Vec3d(float(r["center"][0]), float(r["center"][1]), height / 2))
        g.CreateDisplayColorAttr([Gf.Vec3f(0.63, 0.53, 0.38)])
        g.CreateDisplayOpacityAttr([0.5])
        g.GetPrim().SetCustomDataByKey("murmind:region", r["name"])


def to_usd(recording: str | Path | Recording, out: str | Path, stride: int = 1,
           prototypes: list[dict] | None = None, height_ratio: float = 1.0,
           start: float | None = None, end: float | None = None, obstacle_height: float = 2.0,
           object_height: float = 0.3) -> Path:
    """Write `out` (.usd/.usdc binary or .usda text).

    stride: keep every k-th frame. start, end: simulated time window to export.
    prototypes: one dict per type_id. Either a primitive look
        {"shape": "cylinder" | "box" | "sphere", "height": h, "color": (r, g, b)}, scaled per agent
    by its radius, or a robot model {"asset": "path/to/robot.usd"} referenced at its true size
    (meters, +X forward, standing on z = 0).
    """
    from murmind._optional import need

    need("pxr.Usd", "usd", "the OpenUSD export")
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, Vt

    rec = recording if isinstance(recording, Recording) else Recording(recording)
    protos = prototypes or DEFAULT_PROTOTYPES
    out = Path(out)
    stage = Usd.Stage.CreateNew(str(out))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    times = rec.times()
    sel = np.nonzero((times >= (start if start is not None else -np.inf)) & (times <= (end if end is not None else np.inf)))[0]
    frames = sel[::stride]
    fps = rec.fps / stride
    stage.SetTimeCodesPerSecond(fps)
    stage.SetFramesPerSecond(fps)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(max(0, len(frames) - 1))
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())

    # Arena.
    h = rec.half_size
    floor = UsdGeom.Mesh.Define(stage, "/World/Arena/floor")
    floor.CreatePointsAttr([(-h, -h, 0), (h, -h, 0), (h, h, 0), (-h, h, 0)])
    floor.CreateFaceVertexCountsAttr([4])
    floor.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    floor.CreateDisplayColorAttr([(0.82, 0.82, 0.80)])
    t = max(0.05, 0.002 * h)
    for name, c, s in [("wall_n", (0, h + t, 0.25), (h + 2 * t, t, 0.25)), ("wall_s", (0, -h - t, 0.25), (h + 2 * t, t, 0.25)),
                       ("wall_e", (h + t, 0, 0.25), (t, h + 2 * t, 0.25)), ("wall_w", (-h - t, 0, 0.25), (t, h + 2 * t, 0.25))]:
        w = UsdGeom.Cube.Define(stage, f"/World/Arena/{name}")
        w.CreateSizeAttr(2.0)
        w.CreateDisplayColorAttr([(0.35, 0.35, 0.38)])
        UsdGeom.XformCommonAPI(w).SetTranslate(Gf.Vec3d(*c))
        UsdGeom.XformCommonAPI(w).SetScale(Gf.Vec3f(*s))
    t_first = float(times[frames[0]]) if len(frames) else 0.0
    for b, (x0, y0, x1, y1) in enumerate(rec.boxes.astype(float).tolist()):
        cube = UsdGeom.Cube.Define(stage, f"/World/Arena/obstacle_{b:04d}")
        cube.CreateSizeAttr(2.0)
        cube.CreateDisplayColorAttr([(0.62, 0.52, 0.38)])
        hz = obstacle_height / 2
        UsdGeom.XformCommonAPI(cube).SetTranslate(Gf.Vec3d((x0 + x1) / 2, (y0 + y1) / 2, hz))
        UsdGeom.XformCommonAPI(cube).SetScale(Gf.Vec3f((x1 - x0) / 2, (y1 - y0) / 2, hz))
        vis = cube.CreateVisibilityAttr()
        times = [0.0] + [e["time"] for e in rec.events if e["type"] == "box_active" and e["index"] == b]
        for t in times:
            on = rec.box_active_at(t)[b]
            vis.Set(UsdGeom.Tokens.inherited if on else UsdGeom.Tokens.invisible, max(0.0, (t - t_first) * fps))
        cube.GetPrim().SetCustomDataByKey("murmind:obstacle", b)
    UsdLux.DistantLight.Define(stage, "/World/Sun").CreateIntensityAttr(3000)
    UsdLux.DomeLight.Define(stage, "/World/Sky").CreateIntensityAttr(500)

    # Swarm.
    type_id = rec.static["type_id"].astype(np.int64)
    types = sorted(set(type_id.tolist()))
    remap = {t: i for i, t in enumerate(types)}
    inst = UsdGeom.PointInstancer.Define(stage, "/World/Swarm")
    targets = []
    true_size = np.zeros(len(types), bool)
    for ti, t in enumerate(types):
        p = protos[min(t, len(protos) - 1)]
        path = f"/World/Swarm/Prototypes/type_{t}"
        if "asset" in p:
            xf = UsdGeom.Xform.Define(stage, path)
            xf.GetPrim().GetReferences().AddReference(str(p["asset"]))
            true_size[ti] = True
        else:
            xf, geoms = _prototype(stage, path, p.get("shape", "cylinder"), p.get("height", 1.0) * height_ratio)
            for g in geoms:
                g.CreateDisplayColorAttr([Gf.Vec3f(*p["color"])])
        targets.append(xf.GetPath())
    inst.CreatePrototypesRel().SetTargets(targets)
    inst.CreateProtoIndicesAttr(Vt.IntArray([remap[t] for t in type_id.tolist()]))
    r = rec.static["radius"].astype(np.float32).copy()
    r[true_size[[remap[t] for t in type_id.tolist()]]] = 1.0
    inst.CreateScalesAttr(Vt.Vec3fArray.FromNumpy(np.stack([r, r, r], 1)))
    inst.CreateIdsAttr(Vt.Int64Array.FromNumpy(np.arange(rec.n_agents, dtype=np.int64)))

    pos_attr = inst.CreatePositionsAttr()
    ori_attr = inst.CreateOrientationsAttr()
    vel_attr = inst.CreateVelocitiesAttr() if "vel" in rec.fields else None
    hide_attr = inst.CreateInvisibleIdsAttr() if "alive" in rec.fields else None
    hidden = None
    n = rec.n_agents
    p3 = np.zeros((n, 3), np.float32)
    v3 = np.zeros((n, 3), np.float32)
    q = np.zeros((n, 4), np.float16)  # GfQuath memory layout is (i, j, k, real); rotation about z by yaw
    code = 0
    for i in frames:
        f = rec.frame(int(i))
        p3[:, :2] = f["pos"]
        pos_attr.Set(Vt.Vec3fArray.FromNumpy(p3), code)
        if "yaw" in f:
            half = 0.5 * f["yaw"].astype(np.float32)
            q[:, 2] = np.sin(half)
            q[:, 3] = np.cos(half)
            ori_attr.Set(Vt.QuathArray.FromNumpy(q), code)
        if vel_attr is not None:
            v3[:, :2] = f["vel"]
            vel_attr.Set(Vt.Vec3fArray.FromNumpy(v3), code)
        if hide_attr is not None:
            dead = np.flatnonzero(f["alive"] == 0).astype(np.int64)
            if hidden is None or not np.array_equal(dead, hidden):
                hide_attr.Set(Vt.Int64Array.FromNumpy(dead), code)
                hidden = dead
        code += 1

    if rec.n_objects:
        _objects(stage, rec, frames, object_height)
    if rec.regions:
        _regions(stage, rec.regions)

    world.GetPrim().SetCustomDataByKey("murmind", {"n_agents": n, "fps": rec.fps, "half_size": h})
    stage.GetRootLayer().documentation = f"Murmind swarm recording: {n} agents, {code} frames at {fps:g} fps"
    stage.GetRootLayer().Save()
    return out
