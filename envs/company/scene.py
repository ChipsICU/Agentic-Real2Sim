"""Compose AgentSim top01 in the static survey's right-handed, Z-up map."""
import json
import os
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics
from .finishes import finishes
from .fixtures import fixtures
from .entrance import entrance, walkthrough
from .details import cables, chair_details, corridor

ROOT = Path(__file__).resolve().parents[2]
ASSET = ROOT / 'assets/environments/company'
MODEL = ASSET / 'model'
META = ASSET / 'metadata'
ANGLE = 37.75
FLOOR = json.loads((META / 'build.json').read_text())['floor_z']
RIG = json.loads((META / 'rig.json').read_text())


def new_stage(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(path))
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, '/World').GetPrim())
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    return stage


def building(stage, parent='/World', task=False):
    path = parent + '/Building'
    frame = UsdGeom.Xform.Define(stage, path)
    source = os.path.relpath(MODEL / 'interior.usdc', Path(stage.GetRootLayer().realPath).parent)
    frame.GetPrim().GetReferences().AddReference(source, '/Interior')
    if not stage.GetPrimAtPath(path + '/Workbench'):
        raise ValueError('Missing company interior')
    frame.ClearXformOpOrder()
    if task:
        # Task +Y points towards the sofa (+X in Blender), +X towards the windows.
        bench = UsdGeom.Xformable(stage.GetPrimAtPath(path + '/Workbench'))
        x, y, _ = bench.GetLocalTransformation().ExtractTranslation()
        frame.AddTranslateOp().Set((y, -x, 0))
        frame.AddRotateZOp().Set(90.)
        bench.GetPrim().SetActive(False)
    else:
        frame.AddTranslateOp().Set((0., 0., FLOOR))
        frame.AddRotateZOp().Set(ANGLE)
    align_reception(stage, path)
    finishes(stage, path)
    fixtures(stage, path)
    corridor(stage, path)
    entrance(stage, path)
    cables(stage, path)
    for prim in Usd.PrimRange(frame.GetPrim()):
        if prim.IsA(UsdLux.RectLight):
            light = UsdLux.RectLight(prim)
            # Balance the darker hall and the back of the counter against the lab.
            n = int(prim.GetParent().GetName().split('_')[-1] or 0) if '_' in prim.GetParent().GetName() else 0
            light.CreateExposureAttr().Set(5.4 if n >= 45 else 4.9 if n >= 10 else 3.65)
            light.CreateColorAttr().Set((1., .99, .98))


def align_reception(stage, path):
    # Replace the regular three-chair spacing with all five measured centres.
    catalogue = json.loads((META / 'catalog.json').read_text())
    centers = {row['id']: row['display_bbox']['center'] for row in catalogue}
    rotation = Gf.Rotation(Gf.Vec3d.ZAxis(), -ANGLE)
    for i, label in enumerate([36, 34, 33, 35, 32]):
        src = min(i, 2)
        x, y, _ = rotation.TransformDir(Gf.Vec3d(*centers[label]))
        shift = Gf.Vec3d(x - (-.68 + 1.49 * src), y - 3.783, 0.)
        parts = [('Seat', src), ('Seat_column', src), ('Backrest', src)]
        parts.extend(('Foot', 5 * src + j) for j in range(5))
        pieces = []
        for name, j in parts:
            part = name + (f'_{j:03}' if j else '')
            origin = path + '/' + part
            prim = stage.GetPrimAtPath(origin)
            if i != src:
                prim = stage.DefinePrim(f'{path}/INS_{label:03}_{part}', 'Xform')
                source = os.path.relpath(MODEL / 'interior.usdc', Path(stage.GetRootLayer().realPath).parent)
                prim.GetReferences().AddReference(source, '/Interior/' + part)
            attr = prim.GetAttribute('xformOp:translate')
            attr.Set(attr.Get() + shift)
            pieces.append((name, prim))
        chair_details(stage, path, label, (x, y), pieces)


def collisions(stage):
    with np.load(META / 'world.npz') as world:
        xy = np.vstack([world['xyz'][:, :2], world['start'][:2]])
        low, high = xy.min(0), xy.max(0)
        boxes = world['boxes']
        ids = world['box_ids']
    ground = [*((low + high) / 2), FLOOR - .05, *(high - low + 6), .1, 0.]
    group = UsdGeom.Xform.Define(stage, '/World/Collision')
    group.MakeInvisible()
    for i, (box, label) in enumerate(zip([ground, *boxes], [-1, *ids])):
        cube = UsdGeom.Cube.Define(stage, f'/World/Collision/Box_{i}')
        cube.CreateSizeAttr(1.)
        cube.AddTranslateOp().Set(tuple(map(float, box[:3])))
        cube.AddRotateZOp().Set(float(np.degrees(box[6])))
        cube.AddScaleOp().Set(tuple(map(float, box[3:6])))
        cube.GetPrim().CreateAttribute('company:object_id', Sdf.ValueTypeNames.Int).Set(int(label))
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())


def camera(stage, path, spec):
    cam = UsdGeom.Camera.Define(stage, path)
    k = np.asarray(spec['K'])
    w, h = spec['width'], spec['height']
    unit = 20 / k[0, 0]
    cam.CreateHorizontalApertureAttr(w * unit)
    cam.CreateVerticalApertureAttr(h * unit)
    cam.CreateHorizontalApertureOffsetAttr((w / 2 - k[0, 2]) * unit)
    cam.CreateVerticalApertureOffsetAttr((k[1, 2] - h / 2) * unit)
    cam.CreateFocalLengthAttr(20.)
    cam.CreateClippingRangeAttr((.025, 120.))
    pose = np.linalg.inv(spec['T_camera_from_lidar']) @ np.diag([1., -1., -1., 1.])
    cam.AddTransformOp().Set(Gf.Matrix4d(pose.T.tolist()))


def replay(path):
    stage = new_stage(path)
    stage.GetRootLayer().subLayerPaths = [os.path.relpath(MODEL / 'scene.usda', path.parent)]
    rig = UsdGeom.Xform.Define(stage, '/World/Lidar')
    translate = rig.AddTranslateOp()
    orient = rig.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
    for key, spec in RIG.items():
        camera(stage, f'/World/Lidar/{key}', spec)
    rows = np.loadtxt(META / 'trajectory_optimized.tum')
    rate = 10.
    stage.SetTimeCodesPerSecond(rate)
    stage.SetFramesPerSecond(rate)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode((rows[-1, 0] - rows[0, 0]) * rate)
    for stamp, x, y, z, qx, qy, qz, qw in rows:
        time = (stamp - rows[0, 0]) * rate
        translate.Set(Gf.Vec3d(x, y, z), time)
        orient.Set(Gf.Quatd(qw, qx, qy, qz).GetNormalized(), time)
    stage.GetRootLayer().Save()


def build():
    stage = new_stage(MODEL / 'scene.usda')
    building(stage)
    collisions(stage)
    stage.GetRootLayer().Save()
    replay(MODEL / 'replay.usdc')
    walkthrough(MODEL / 'scene.usda')
