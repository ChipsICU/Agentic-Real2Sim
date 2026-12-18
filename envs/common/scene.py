"""Task composition in a new USD layer. Supplied layers are never saved."""

from pathlib import Path
import copy
import json
import os
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics, Gf, PhysxSchema
from scipy.spatial.transform import Rotation
from robots.split_aloha.paths import USD as ROBOT_USD

ROOT = "/World/Robot"
LINK = ROOT + "/Lift/LeftArm/Piper/base_link/link1/link2/link3/link4/link5/link6"


def matrix(stage, path):
    return np.array(
        UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(path))
    ).T


def transform(stage, path, T, reset=False):
    xf = UsdGeom.Xformable(stage.GetPrimAtPath(path))
    xf.ClearXformOpOrder()
    xf.SetResetXformStack(reset)
    xf.AddTransformOp(opSuffix="taskPlacement").Set(Gf.Matrix4d(T.T.tolist()))


def capture_camera_settings(stage):
    """Keep saved local extrinsics consistent with the task's camera mount."""
    from robots.split_aloha.cameras import CAMERA_SETTINGS, rig_paths

    settings = copy.deepcopy(CAMERA_SETTINGS)
    for name, path in rig_paths(stage).items():
        pose = np.array(
            UsdGeom.Xformable(
                stage.GetPrimAtPath(path + "/Adjust")
            ).GetLocalTransformation()
        ).T
        settings[name]["offset_m"] = pose[:3, 3].tolist()
        settings[name]["rpy_deg"] = (
            Rotation.from_matrix(pose[:3, :3]).as_euler("xyz", degrees=True).tolist()
        )
        from robots.split_aloha.cameras import camera_path

        for stream in ("color", "depth"):
            camera = UsdGeom.Camera.Get(stage, camera_path(stage, name, stream))
            settings[name][stream]["clipping_range_m"] = list(
                camera.GetClippingRangeAttr().Get()
            )
    return settings


def build_base(destination, table, view_settings=None, layout=None):
    layout = layout or {}
    destination = Path(destination).resolve()
    relative = lambda path: Path(os.path.relpath(path, destination.parent)).as_posix()
    stage = Usd.Stage.CreateNew(str(destination))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.GetRootLayer().subLayerPaths = [
        relative(ROBOT_USD),
        relative(table / "model/scene.usda"),
    ]
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    stage.SetTimeCodesPerSecond(30)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(30000)
    stage.GetPrimAtPath("/World/Physics").SetActive(False)
    if "table_translation_m" in layout or "table_yaw_deg" in layout:
        table_pose = np.eye(4)
        table_pose[:3, :3] = Rotation.from_euler("z", layout.get("table_yaw_deg", 0), degrees=True).as_matrix()
        table_pose[:3, 3] = layout.get("table_translation_m", [0, 0, 0])
        transform(stage, "/World/Objects/Table", table_pose)
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler(
        "z", layout.get("robot_yaw_deg", 90), degrees=True
    ).as_matrix()
    T[:3, 3] = layout.get("robot_translation_m", [0.0, -0.80, 0])
    initial = {
        str(p.GetPath()): matrix(stage, str(p.GetPath()))
        for p in stage.Traverse()
        if p.HasAPI(UsdPhysics.RigidBodyAPI) and str(p.GetPath()).startswith(ROOT)
    }
    transform(stage, ROOT, T @ matrix(stage, ROOT))
    for path, pose in initial.items():
        if UsdGeom.Xformable(stage.GetPrimAtPath(path)).GetResetXformStack():
            transform(stage, path, T @ pose, reset=True)
    # Fix the existing lift at its supplied startup height, with no policy DOF.
    path = ROOT + "/Joints/lifting_joint"
    old = UsdPhysics.Joint(stage.GetPrimAtPath(path))
    body0, body1 = old.GetBody0Rel().GetTargets(), old.GetBody1Rel().GetTargets()
    lift = UsdPhysics.FixedJoint.Define(stage, path)
    lift.CreateBody0Rel().SetTargets(body0)
    lift.CreateBody1Rel().SetTargets(body1)
    lift.CreateLocalPos0Attr(Gf.Vec3f(0, 0, -0.6))
    lift.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
    anchor = UsdPhysics.Joint(stage.GetPrimAtPath(ROOT + "/Joints/WorldAnchor"))
    base = matrix(stage, ROOT + "/Base")
    anchor.CreateLocalPos0Attr(Gf.Vec3f(*base[:3, 3]))
    q = Rotation.from_matrix(base[:3, :3]).as_quat()
    anchor.CreateLocalRot0Attr(Gf.Quatf(float(q[3]), Gf.Vec3f(*q[:3])))
    # Re-aim the shared RGB/depth mount in this task layer only. Preserve the
    # optical center, the factory intrinsics and the physical camera parent.
    mount = ROOT + "/Lift/CAD/Part_137/SensorRig/Adjust"
    pose = matrix(stage, mount)
    target = layout.get("top_camera_target_m", [0.0, -0.08, 0.77])
    aimed = np.array(
        Gf.Matrix4d()
        .SetLookAt(Gf.Vec3d(*pose[:3, 3]), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1))
        .GetInverse()
    ).T
    parent = str(stage.GetPrimAtPath(mount).GetParent().GetPath())
    transform(stage, mount, np.linalg.inv(matrix(stage, parent)) @ aimed)
    physics = PhysxSchema.PhysxSceneAPI.Apply(
        stage.GetPrimAtPath("/World/PhysicsScene")
    )
    physics.CreateTimeStepsPerSecondAttr(240)
    from .view import create_overview

    create_overview(stage, view_settings)
    from robots.split_aloha.attachments import declare_bindings

    declare_bindings(stage)
    if layout.get("reference_room", True):
        from envs.common.lab_room import apply

        apply(stage, layout.get('lighting'), company=layout.get('company', False))
        # The sensor's original 5 m clipping plane cuts through the far room.
        # Extend RGB visibility only; depth range and calibration stay intact.
        from robots.split_aloha.cameras import NAMES, camera_path

        for name in NAMES:
            camera = UsdGeom.Camera.Get(stage, camera_path(stage, name, "color"))
            near, far = camera.GetClippingRangeAttr().Get()
            camera.GetClippingRangeAttr().Set(Gf.Vec2f(near, max(far, 20.0)))
    stage.GetRootLayer().Save()
    return stage
