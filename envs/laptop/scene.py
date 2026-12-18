"""Compose the laptop with the shared robot, workbench and laboratory."""
import json
import os
from pathlib import Path

import numpy as np
from pxr import UsdGeom, UsdShade, Gf
from scipy.spatial.transform import Rotation

from envs.common.scene import build_base, transform
from envs.common.playback import disable_physics

LAPTOP = "/World/Objects/Laptop"


def build(destination, cfg, dynamic=False):
    angle = float(cfg['lid']['initial_deg'])
    if not np.isfinite(angle) or not 0 <= angle <= 135:
        raise ValueError('Laptop lid angle must be between 0 and 135 degrees')
    destination = Path(destination).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = build_base(destination, Path(cfg['table']), cfg['overview'], cfg['layout'])
    laptop = UsdGeom.Xform.Define(stage, LAPTOP)
    asset = Path(cfg['task']) / 'model/scene.usda'
    laptop.GetPrim().GetReferences().AddReference(
        Path(os.path.relpath(asset, destination.parent)).as_posix())
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler(
        'z', cfg['layout']['laptop_yaw_deg'], degrees=True).as_matrix()
    pose[:3, 3] = cfg['layout']['laptop_translation_m']
    transform(stage, LAPTOP, pose)
    appearance = cfg.get('appearance', {})
    if 'bezel_color_linear' in appearance:
        surface = UsdShade.Shader.Get(stage, LAPTOP + '/Materials/lid_screen/Surface')
        color = surface.GetInput('diffuseColor')
        color.DisconnectSource()
        color.Set(Gf.Vec3f(*appearance['bezel_color_linear']))
        surface.GetInput('metallic').Set(0.)
        surface.GetInput('roughness').Set(appearance.get('bezel_roughness', .45))
    stage.GetPrimAtPath(LAPTOP + '/lid_hinge').GetAttribute('xformOp:rotateX').Set(-angle)
    # Keep the source joint/mass definitions available in the asset, but static
    # preparation must not move the robot or drop the lid under native gravity.
    if dynamic:
        from pxr import UsdPhysics
        stage.GetPrimAtPath(LAPTOP + '/Physics').SetActive(False)
        anchor = UsdPhysics.FixedJoint.Get(stage, LAPTOP + '/FixedBase')
        anchor.CreateLocalPos0Attr(Gf.Vec3f(*pose[:3, 3]))
        quat = Rotation.from_matrix(pose[:3, :3]).as_quat()
        anchor.CreateLocalRot0Attr(Gf.Quatf(float(quat[3]), Gf.Vec3f(*quat[:3])))
    else:
        disable_physics(stage)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(0)
    stage.GetRootLayer().customLayerData = dict(stage.GetRootLayer().customLayerData) | {
        'taskName': 'laptop', 'sceneMode': 'static_preview',
        'taskConfig': json.dumps({k: v for k, v in cfg.items() if not k.startswith('_')})}
    stage.GetRootLayer().Save()
    return stage


def validate(stage, cfg):
    """Check composed geometry, support and asset resolution without dynamics."""
    from pxr import Usd, UsdShade, UsdUtils

    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    def bounds(path):
        box = cache.ComputeWorldBound(stage.GetPrimAtPath(path)).ComputeAlignedRange()
        return np.array(box.GetMin()), np.array(box.GetMax())
    base_min, base_max = bounds(LAPTOP + '/base')
    table_min, table_max = bounds('/World/Objects/Table/GreenSurface')
    clearance = float(base_min[2] - table_max[2])
    support = bool(np.all(base_min[:2] >= table_min[:2]) and np.all(base_max[:2] <= table_max[:2]))
    asset = str(Path(cfg['task']) / 'model/scene.usda')
    layers, textures, unresolved = UsdUtils.ComputeAllDependencies(asset)
    surface = UsdShade.Shader.Get(stage, LAPTOP + '/Materials/lid_display/Surface')
    angle = -float(stage.GetPrimAtPath(LAPTOP + '/lid_hinge').GetAttribute('xformOp:rotateX').Get())
    checks = {
        'asset_dependencies_resolved': not unresolved,
        'base_supported_by_table': support and abs(clearance) < .001,
        'lid_angle_matches_config': abs(angle - cfg['lid']['initial_deg']) < 1e-5,
        'black_screen_material_present': bool(surface) and surface.GetInput('roughness').Get() < .1,
        'static_rigid_bodies': all(not p.GetAttribute('physics:rigidBodyEnabled').Get()
                                   for p in stage.Traverse() if p.HasAttribute('physics:rigidBodyEnabled')),
    }
    report = {'mode': 'static_preview', 'checks': checks, 'passed': all(checks.values()),
              'lid_angle_deg': angle, 'table_clearance_m': clearance,
              'base_bounds_m': [base_min.tolist(), base_max.tolist()],
              'table_bounds_m': [table_min.tolist(), table_max.tolist()],
              'asset_layers': len(layers), 'asset_textures': len(textures),
              'unresolved_assets': list(unresolved),
              'limitations': 'No robot demonstration, contact or force dynamics validated.'}
    if not report['passed']:
        raise ValueError(json.dumps(report, indent=2))
    return report
