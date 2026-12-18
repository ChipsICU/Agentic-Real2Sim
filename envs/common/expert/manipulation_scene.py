"""Dynamic imported assets, composed without changing their source layers."""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


def build(destination, cfg):
    from pxr import Usd, UsdGeom, UsdPhysics, PhysxSchema, Gf
    from envs.common.object_scene import build as compose
    from envs.common.scene import matrix, transform
    from envs.common.physics.geometry import use_visible_finger_hulls
    stage = compose(destination, cfg, dynamic=True)
    root = cfg['object']['prim']; parameters = cfg['physics']['parameters']
    if cfg['task_name'] == 'toolbox':
        fixed = root+'/Joints/FixedBase'; body = root+'/Links/drawer'
        pose = matrix(stage, root+'/Links/shell')
        anchor = UsdPhysics.FixedJoint.Get(stage, fixed)
        anchor.CreateLocalPos0Attr(Gf.Vec3f(*pose[:3, 3]))
        q = Rotation.from_matrix(pose[:3, :3]).as_quat()
        anchor.CreateLocalRot0Attr(Gf.Quatf(float(q[3]), Gf.Vec3f(*q[:3])))
        frame = matrix(stage, root)
    else:
        body = root+'/Connector/Links/female_connector'; fixed = None
        frame = matrix(stage, root+'/Connector')
        # The computer, inlet, far plug and illustrated cable are static.
        # Only the connector is free; no mating joint or scripted attachment.
        for prim in Usd.PrimRange(stage.GetPrimAtPath(root)):
            path = str(prim.GetPath())
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(path == body)
            if prim.IsA(UsdPhysics.Joint):
                UsdPhysics.Joint(prim).CreateJointEnabledAttr(False)
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                enabled = path.startswith(body+'/') or '/Links/inlet_frame/' in path
                UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(enabled)
        pose = frame.copy()
        pose[:3, 3] = (frame @ np.r_[cfg['object']['start_connector_m'], 1])[:3]
        transform(stage, body, np.linalg.inv(frame) @ pose)
        phys = PhysxSchema.PhysxRigidBodyAPI.Apply(stage.GetPrimAtPath(body))
        phys.CreateAngularDampingAttr(.5); phys.CreateLinearDampingAttr(.1)
    UsdPhysics.MassAPI.Apply(stage.GetPrimAtPath(body)).CreateMassAttr(parameters['mass_kg'])
    use_visible_finger_hulls(stage, parameters['gripper_friction'])
    for side in ('LeftArm', 'RightArm'):
        for index in range(1, 9):
            kind = 'angular' if index <= 6 else 'linear'
            drive = UsdPhysics.DriveAPI.Get(stage.GetPrimAtPath(f'/World/Robot/Joints/{side}_joint{index}'), kind)
            if drive:
                drive.GetStiffnessAttr().Set(cfg['expert']['joint_kp'] if index <= 6 else 800.)
                drive.GetDampingAttr().Set(cfg['expert']['joint_kd'] if index <= 6 else 25.)
                drive.GetMaxForceAttr().Set(cfg['expert']['max_joint_effort_nm'] if index <= 6 else 12.)
    PhysxSchema.PhysxSceneAPI.Apply(stage.GetPrimAtPath('/World/PhysicsScene')).CreateTimeStepsPerSecondAttr(cfg['physics_hz'])
    stage.SetStartTimeCode(0); stage.SetEndTimeCode(3000)
    stage.GetRootLayer().Save()
    return stage, body, fixed, frame
