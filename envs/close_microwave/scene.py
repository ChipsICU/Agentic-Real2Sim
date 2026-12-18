"""Task-local 105 degree hinge, 90 degree reset and collision approximations."""
import json
import os
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, PhysxSchema
from envs.common.scene import build_base, transform, matrix
from .config import asset_dir

MICROWAVE = '/World/Task/Microwave'
DOOR = MICROWAVE + '/door_hinge'
JOINT = MICROWAVE + '/door_hinge_joint'


def _box(stage, path, center, size):
    box = UsdGeom.Cube.Define(stage, path)
    box.CreateSizeAttr(1.)
    box.AddTranslateOp().Set(Gf.Vec3d(*center))
    box.AddScaleOp().Set(Gf.Vec3f(*size))
    box.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    UsdPhysics.CollisionAPI.Apply(box.GetPrim())
    PhysxSchema.PhysxCollisionAPI.Apply(box.GetPrim()).CreateContactOffsetAttr(.001)


def build(destination, cfg):
    stage = build_base(destination, Path(cfg['table']), cfg['overview'], cfg['layout'])
    # Static reconstruction correction to the imported arm mounting height.
    # Keep the chassis on the floor and move reset-stack descendants with the lift.
    height_offset = cfg['layout'].get('robot_lift_height_offset_m', 0.)
    if height_offset:
        lift_path = '/World/Robot/Lift'
        lift = stage.GetPrimAtPath(lift_path)
        from pxr import Usd
        descendants = [(str(p.GetPath()), matrix(stage, str(p.GetPath())))
                       for p in Usd.PrimRange(lift) if p != lift
                       and p.IsA(UsdGeom.Xformable)
                       and UsdGeom.Xformable(p).GetResetXformStack()]
        xf = UsdGeom.Xformable(lift)
        local = np.asarray(xf.GetLocalTransformation()).T.copy()
        local[2, 3] += height_offset
        transform(stage, lift_path, local, reset=xf.GetResetXformStack())
        for path, pose in descendants:
            pose[2, 3] += height_offset
            transform(stage, path, pose, reset=True)
        anchor = stage.GetPrimAtPath('/World/Robot/Joints/lifting_joint').GetAttribute('physics:localPos0')
        position = list(anchor.Get())
        position[2] += height_offset
        anchor.Set(Gf.Vec3f(*position))
    # Override automatic look-at in this task only. Keep the original optical
    # centre, intrinsics and RGB/depth relative calibration.
    from robots.split_aloha.cameras import rig_paths
    mount = rig_paths(stage)['camera_f'] + '/Adjust'
    local = np.array(UsdGeom.Xformable(stage.GetPrimAtPath(mount)).GetLocalTransformation()).T
    local[:3, :3] = Rotation.from_euler('xyz', cfg['front_camera']['rpy_deg'], degrees=True).as_matrix()
    transform(stage, mount, local)
    from envs.common.recorded_motion import world_poses, author_frame
    paths, poses = world_poses(stage, np.asarray([cfg['initial_qpos']]))
    author_frame(stage, paths, poses[0])
    payload = asset_dir(cfg)
    info = json.loads((payload / 'metadata/model_info.json').read_text())
    profile = json.loads((payload / 'metadata/mechanism_profile.json').read_text())
    asset = payload / 'model/scene.usda'
    relative = os.path.relpath(asset, Path(destination).resolve().parent)
    stage.DefinePrim(MICROWAVE, 'Xform').GetReferences().AddReference(relative, '/Microwave')
    # Only the environment physics scene should run in the composition.
    stage.GetPrimAtPath(MICROWAVE + '/Physics').SetActive(False)
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler('z', cfg['layout']['microwave_yaw_deg'], degrees=True).as_matrix()
    pose[:3, 3] = cfg['layout']['microwave_translation_m']
    transform(stage, MICROWAVE, pose)
    # A fixed-to-world joint's parent frame is world, even under a transformed Xform.
    anchor = UsdPhysics.FixedJoint.Get(stage, MICROWAVE + '/FixedBase')
    anchor.CreateLocalPos0Attr(Gf.Vec3f(*pose[:3, 3]))
    q = Rotation.from_matrix(pose[:3, :3]).as_quat()
    anchor.CreateLocalRot0Attr(Gf.Quatf(float(q[3]), Gf.Vec3f(*q[:3])))
    joint = UsdPhysics.RevoluteJoint.Get(stage, JOINT)
    # A small optional elastic travel lets the existing latch spring absorb
    # closure instead of stopping it in one rigid-limit solver impulse.
    # The unloaded closed pose and success tolerance remain at zero.
    joint.CreateLowerLimitAttr(float(cfg['door']['lower_deg'] -
                                    cfg['door'].get('closed_stop_compression_deg', 0.)))
    joint.CreateUpperLimitAttr(float(cfg['door']['upper_deg']))
    stage.GetPrimAtPath(DOOR).GetAttribute('xformOp:rotateZ').Set(-float(cfg['door']['initial_deg']))
    # No position drive: closing resistance belongs to the runtime mechanism.
    # Box proxies keep the cavity empty and avoid a convex hull over the opening.
    width, depth, height = info['config']['dimensions_m']
    front = info['front_surround']['back_y_m']
    rear = depth / 2
    center_y, body_depth = (front + rear) / 2, rear - front
    for name, center, size in [
        ('back', [0, rear - .005, .136], [width, .01, .248]),
        ('left', [-width / 2 + .005, center_y, .136], [.01, body_depth, .248]),
        ('right', [width / 2 - .005, center_y, .136], [.01, body_depth, .248]),
        ('top', [0, center_y, height - .005], [width, body_depth, .01]),
        ('bottom', [0, center_y, .017], [width, body_depth, .01]),
    ]:
        _box(stage, MICROWAVE + '/body/Collision_' + name, center, size)
    slab = info['door_slab']
    _box(stage, DOOR + '/Collision_panel', profile['links']['door']['com_m'],
         [slab['width_m'], slab['thickness_m'], .236])
    latch_geometry = json.loads((Path(cfg['task']) / 'metadata/latch_geometry.json').read_text())
    for hook in latch_geometry['hooks']:
        bounds = np.asarray(hook['extent_local_m'])
        _box(stage, DOOR + '/Collision_' + hook['prim'], bounds.mean(axis=0), bounds[1] - bounds[0])
    root = stage.GetPrimAtPath(MICROWAVE)
    root.GetAttribute('runtime:required').Set('envs.common.expert.runtime with envs.common.physics hinge and latch models')
    root.CreateAttribute('task:initialDoorAngleDeg', Sdf.ValueTypeNames.Float).Set(float(cfg['door']['initial_deg']))
    appearance = cfg['appearance']
    glass = UsdShade.Shader.Get(stage, MICROWAVE + '/Materials/door_glass/GlassMDL')
    glass.GetInput('frosting_roughness').Set(appearance['glass_roughness'])
    glass.GetInput('glass_ior').Set(appearance['glass_ior'])
    glass.CreateInput('reflection_color', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(appearance['glass_reflection_scale']))
    preview = UsdShade.Shader.Get(stage, MICROWAVE + '/Materials/door_glass/Preview')
    preview.GetInput('roughness').Set(appearance['glass_roughness'])
    # Effective dark front coating over the glass/metal screen. This visual
    # approximation keeps a modest, scene-traced highlight instead of making
    # the absorbing double-sided glass disappear into black in the renderer.
    coating = UsdShade.Material.Define(stage, MICROWAVE + '/Materials/TaskWindowCoating')
    shader = UsdShade.Shader.Define(stage, str(coating.GetPath()) + '/Surface')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.001))
    shader.CreateInput('useSpecularWorkflow', Sdf.ValueTypeNames.Int).Set(1)
    shader.CreateInput('specularColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(appearance['window_specular']))
    shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(appearance['window_roughness'])
    coating.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
    UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath(DOOR + '/door_window_glass')).Bind(coating)
    front = UsdShade.Shader.Get(stage, MICROWAVE + '/Materials/front_gloss/Preview')
    front.GetInput('roughness').Set(appearance['front_roughness'])
    front.CreateInput('clearcoat', Sdf.ValueTypeNames.Float).Set(appearance['front_clearcoat'])
    front.CreateInput('clearcoatRoughness', Sdf.ValueTypeNames.Float).Set(appearance['front_clearcoat_roughness'])
    # Model gloss faces sit 0.3 mm behind the opaque frame front. Move only the
    # decorative planes out by 0.4 mm so the dielectric coating is visible.
    for name in ('top', 'bottom', 'left', 'right'):
        UsdGeom.Xformable(stage.GetPrimAtPath(DOOR + '/door_gloss_' + name)).AddTranslateOp(
            opSuffix='surfaceCoating').Set(Gf.Vec3d(0, -.0004, 0))
    stage.GetRootLayer().customLayerData = {
        **stage.GetRootLayer().customLayerData,
        'taskName': 'close_microwave',
        'modelName': cfg['model_name'],
        'frontCamera': json.dumps(cfg['front_camera']),
        'doorConfiguration': json.dumps(cfg['door']),
        'latchConfiguration': json.dumps(cfg['latch']),
        'doorAppearance': json.dumps(appearance),
        'collisionScope': 'Fixed base, approximate box shell and door; robot contact not validated',
    }
    stage.GetRootLayer().Save()
    return stage
