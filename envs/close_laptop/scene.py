"""Recorded closing scene; only task layers alter geometry and placement."""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd, UsdGeom, Gf, UsdShade, Sdf
from envs.common.scene import matrix, transform
from envs.laptop.scene import build as build_laptop, LAPTOP

LID = LAPTOP + '/lid_hinge'


def build(destination, cfg, dynamic=False, initialize_recording=True):
    stage = build_laptop(destination, cfg, dynamic=dynamic)
    offset = cfg['layout'].get('robot_lift_height_offset_m', 0.)
    if offset:
        root = stage.GetPrimAtPath('/World/Robot/Lift')
        descendants = [(str(p.GetPath()), matrix(stage, str(p.GetPath())))
                       for p in Usd.PrimRange(root) if p != root and p.IsA(UsdGeom.Xformable)
                       and UsdGeom.Xformable(p).GetResetXformStack()]
        pose = matrix(stage, str(root.GetPath())); pose[2, 3] += offset
        local = np.linalg.inv(matrix(stage, str(root.GetParent().GetPath()))) @ pose
        transform(stage, str(root.GetPath()), local)
        for path, pose in descendants:
            pose[2, 3] += offset
            transform(stage, path, pose, reset=True)
        if dynamic:
            anchor = stage.GetPrimAtPath('/World/Robot/Joints/lifting_joint').GetAttribute('physics:localPos0')
            position = list(anchor.Get()); position[2] += offset
            anchor.Set(Gf.Vec3f(*position))
    # Source exterior photo is rotated 180 degrees relative to its keyboard.
    # Correct UVs in the task layer; keep source mesh and asset hashes intact.
    mesh = stage.GetPrimAtPath(LID + '/lid_photo')
    st = UsdGeom.PrimvarsAPI(mesh).GetPrimvar('st')
    st.Set([Gf.Vec2f(1-float(u), 1-float(v)) for u, v in st.Get()])
    for name in ('base_photo', 'base_keyboard', 'lid_photo', 'lid_screen'):
        shader = UsdShade.Shader.Get(stage, LAPTOP + '/Materials/' + name + '/Texture')
        value = cfg.get('appearance', {}).get('photo_albedo_scale', .55)
        shader.CreateInput('scale', Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(value, value, value, 1))
    surface = UsdShade.Shader.Get(stage, LAPTOP + '/Materials/lid_photo/Surface')
    surface.GetInput('roughness').Set(.3)
    if 'front_camera_in_robot' in cfg:
        from robots.split_aloha.cameras import camera_path
        # The placement frame excludes the imported CAD root's native offset.
        robot = np.eye(4)
        robot[:3, :3] = Rotation.from_euler('z', cfg['layout']['robot_yaw_deg'], degrees=True).as_matrix()
        robot[:3, 3] = cfg['layout']['robot_translation_m']
        transform(stage, camera_path(stage, 'camera_f'),
                  robot @ np.asarray(cfg['front_camera_in_robot']), reset=True)
    if initialize_recording:
        from envs.common.recorded_motion import world_poses, author_frame
        from envs.common.recording import load_recording
        source = (Path(cfg['_source_config']).parent / cfg['source']).resolve()
        recording, _ = load_recording(source)
        paths, poses = world_poses(stage, recording['qpos'][:1])
        author_frame(stage, paths, poses[0])
    stage.GetRootLayer().customLayerData = dict(stage.GetRootLayer().customLayerData) | {
        'taskName': 'close_laptop', 'episode': cfg['episode'],
        'textureCorrection': 'lid exterior UV rotation 180 degrees, confirmed against keyboard and wrist references'}
    stage.GetRootLayer().Save()
    return stage
