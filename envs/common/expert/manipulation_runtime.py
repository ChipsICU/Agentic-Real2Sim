"""PhysX execution for drawer and computer-connector experts.

No object targets, pose writes, grasp welds or recorded trajectories occur
inside the integration loop. A drawer receives passive Coulomb resistance.
"""
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation
from envs.common.expert.runtime import write_json
from envs.common.physics.profiles import resolved_model, calibration_status


def run_episode(app, cfg, out, *, mode='expert', source=None, max_steps=None, seed=0):
    if mode != 'expert' or source is not None or max_steps is not None:
        raise ValueError('These policies require a complete autonomous expert episode')
    from envs.common.config import REPO
    out = Path(out).resolve()
    if not out.is_relative_to(REPO/'data') or out.is_relative_to(REPO/'data/runs'):
        raise ValueError('Choose a new output under data/validation or data/datasets')
    out.mkdir(parents=True, exist_ok=True)
    if any(p.name != 'process.log' for p in out.iterdir()):
        raise ValueError('Existing episode output is protected')
    import omni.usd
    import omni.timeline
    from pxr import Usd, UsdGeom, Gf
    from isaacsim.core.experimental.prims import Articulation, RigidPrim
    from isaacsim.core.experimental.utils.backend import use_backend
    from isaacsim.core.simulation_manager import SimulationManager as SM
    import isaacsim.core.experimental.utils.app as app_utils
    from envs.common.scene import matrix
    from envs.common.kinematics import ArmIK
    from robots.split_aloha.paths import PIPER_XML
    from .manipulation_scene import build
    from .manipulation import ManipulationExpert
    from envs.common.physics.runtime import contact_wrench
    stage, body, fixed, frame = build(out/'scene.usda', cfg)
    omni.usd.get_context().open_stage(str(out/'scene.usda'))
    stage = omni.usd.get_context().get_stage()
    robot = Articulation('/World/Robot')
    task = Articulation(fixed) if fixed else None
    from pxr import UsdPhysics
    filters = [str(p.GetPath()) for p in stage.Traverse()
               if p.HasAPI(UsdPhysics.RigidBodyAPI) and str(p.GetPath()).startswith('/World/Robot/')]
    observed = RigidPrim(body, contact_filter_paths=filters, max_contact_count=8192)
    observed.set_enabled_contact_tracking(True)
    hz, fps = cfg['physics_hz'], cfg['control_hz']; dt = 1/hz; stride = hz//fps
    SM.enable_fabric(True); SM.set_physics_dt(dt); app_utils.play(commit=True)
    for _ in range(4): app.update()
    names = list(robot.dof_names)
    if len(names) != 16 or any('lifting' in name for name in names):
        raise RuntimeError('Expert requires the unchanged 16-DOF robot with fixed lift')
    ids = {side: [names.index(f'{side}_joint{i}') for i in range(1,9)] for side in ('LeftArm','RightArm')}
    ik = {side: ArmIK(PIPER_XML, matrix(stage, f'/World/Robot/Lift/{side}/Piper/base_link')) for side in ids}
    initial = np.zeros(16); rng = np.random.default_rng(seed)
    for side, indices in ids.items():
        initial[indices[:6]] = np.array([0.,1.57,-1.3485,0.,0.,0.]) + rng.uniform(-cfg['expert']['seed_joint_jitter_rad'],cfg['expert']['seed_joint_jitter_rad'],6)
    initial[ids[cfg['expert_arm']][6:]] = [.032,-.032]
    policy = ManipulationExpert(cfg,ik[cfg['expert_arm']],names,initial,frame)
    robot_view = SM.get_physics_simulation_view().create_articulation_view(robot.paths)
    task_view = SM.get_physics_simulation_view().create_articulation_view(task.paths) if task else None
    paths = list(robot_view.link_paths[0]) + (list(task_view.link_paths[0]) if task else [body])
    finger_indices = [next(i for i,p in enumerate(filters) if p.endswith('/'+f'link{j}') and f'/{cfg["expert_arm"]}/' in p) for j in (7,8)]
    report = dict(task=cfg['task_name'],mode='dynamic_expert',config=cfg,simulation_driven=True,
        recording_consumed=False,source=None,policy_kind='scene_state',state_resets_after_initialization=0,
        physical_parameters=resolved_model(cfg),physics_model=calibration_status(cfg),
        physics_hz=hz,fps=fps,robot_joint_names=names,contact_filter_paths=filters,
        actuation='Robot joint drives; drawer passive friction only; no grasp attachment',
        limitations=['Rigid visual cable has no simulated cable tension.',
                     'Toolbox shell is fixed as in the source model; a real fixture or second-hand support is required.',
                     'Mass, friction and grasp assumptions require independent real-world calibration.'])
    write_json(out/'report.json',report)
    rows=[]; worlds=[]; error=None; success_hold=0.; max_open=0.; max_coordinate=-1e9
    try:
        with use_backend('tensor',raise_on_fallback=True):
            robot.set_dof_positions(initial[None]); robot.set_dof_velocities(np.zeros((1,16)))
            robot.set_dof_position_targets(initial[None])
            if task:
                task.set_dof_positions(np.zeros((1,task.num_dofs)))
                task.set_dof_velocities(np.zeros((1,task.num_dofs)))
            SM.get_physics_simulation_view().update_articulations_kinematic()
            for step in range(hz*100):
                q=robot.get_dof_positions().numpy()[0].copy();dq=robot.get_dof_velocities().numpy()[0].copy()
                p,quat=observed.get_world_poses();v,w=observed.get_velocities()
                position=p.numpy()[0].copy();quaternion=quat.numpy()[0].copy()
                rotation=Rotation.from_quat(quaternion[[1,2,3,0]]).as_matrix()
                velocity=v.numpy()[0].copy()
                local=frame[:3,:3].T@(position-frame[:3,3])
                coordinate=float(task.get_dof_positions().numpy()[0,0]) if task else float(local[2])
                speed=float(task.get_dof_velocities().numpy()[0,0]) if task else float(velocity@frame[:3,2])
                normal=[a.numpy().copy() for a in observed.get_contact_force_data(dt=dt)]
                friction=[a.numpy().copy() for a in observed.get_friction_data(dt=dt)]
                force,moment=contact_wrench(*normal[:3],normal[4],normal[5],position,friction)
                fm=observed.get_contact_force_matrix(dt=dt).numpy()[0]
                fingers=np.linalg.norm(fm[finger_indices],axis=1)
                target=policy.command(q,position,rotation,coordinate,speed,fingers,dt)
                robot.set_dof_position_targets(target[None])
                gravity=np.zeros(16)
                for side,indices in ids.items(): gravity[indices[:6]]=ik[side].gravity(q[indices])[:6]
                robot.set_dof_efforts(gravity[None])
                passive=0.
                if task:
                    param=cfg['physics']['parameters']; external=force@frame[:3,1]
                    f=param['slide_friction_n']
                    passive=(-np.clip(external,-f,f) if abs(speed)<.0005 else -np.sign(speed)*f)-param['slide_damping_n_s_m']*speed
                    task.set_dof_efforts(np.array([[passive]]))
                max_open=max(max_open,-coordinate) if task else max_open
                max_coordinate=max(max_coordinate,coordinate)
                aligned=np.linalg.norm(local[:2])<.002 if not task else True
                angular_error=Rotation.from_matrix(frame[:3,:3].T@rotation).magnitude()
                achieved=(abs(coordinate-(0 if task else .014))<.002 and abs(speed)<.01 and aligned
                          and (task is not None or angular_error<.08))
                success_hold=success_hold+dt if achieved and policy.phase in ('retreat','settle') else 0.
                rows.append(dict(time_s=step*dt,q=q,dq=dq,target_q=target,object_position_m=position,
                    object_quaternion_wxyz=quaternion,object_coordinate_m=coordinate,object_speed_m_s=speed,
                    object_local_position_m=local,object_orientation_error_rad=angular_error,
                    contact_force_world_n=force,finger_contact_force_n=fingers,passive_force_n=passive,
                    phase=policy.phase,reference_frame=-1,joint_tracking_error_rad=np.max(np.abs(q-target))))
                if step%stride==0:
                    raw=robot_view.get_link_transforms().numpy()[0]
                    raw=np.concatenate([raw,task_view.get_link_transforms().numpy()[0] if task_view else np.r_[position,quaternion[[1,2,3,0]]][None]])
                    poses=np.tile(np.eye(4),(len(raw),1,1));poses[:,:3,3]=raw[:,:3]
                    poses[:,:3,:3]=Rotation.from_quat(raw[:,3:7]).as_matrix();worlds.append(poses)
                if not np.isfinite(np.r_[q,dq,position,force]).all(): raise RuntimeError('Nonfinite simulation state')
                if np.linalg.norm(force)>cfg['expert']['max_contact_force_n']: raise RuntimeError('Robot contact force limit exceeded')
                if step%hz==0:
                    print('EXPERT',cfg['task_name'],step//hz,policy.phase,'coordinate',round(coordinate,5),'fingers',fingers.round(2),'tcp',ik[cfg['expert_arm']].fk(q[ids[cfg['expert_arm']][:6]],policy.offset)[:3,3].round(3),flush=True)
                if policy.done: break
                SM.step(update_fabric=True)
    except Exception as exc:
        error=f'{type(exc).__name__}: {exc}'
    finally:
        omni.timeline.get_timeline_interface().stop()
    checks=dict(no_runtime_error=error is None,autonomous_policy=True,no_object_state_overwrite=True,
        bilateral_grasp_contact=policy.grasp_contacts,completed_policy=policy.done and policy.failed_reason is None,
        final_pose_held=success_hold>=cfg['expert']['success_hold_s'],
        full_travel=max_open>=.07 if task else max_coordinate>=.012,
        robot_tracking=bool(rows) and max(r['joint_tracking_error_rad'] for r in rows)<=cfg['expert']['max_joint_error_rad'])
    report.update(status='SUCCESS' if all(checks.values()) else 'FAILED',checks=checks,error=error or policy.failed_reason,
        events=policy.events,maximum_open_m=max_open,maximum_coordinate_m=max_coordinate,
        final_hold_s=success_hold,completed_physics_steps=len(rows),frames=len(worlds),duration_s=len(rows)*dt)
    write_json(out/'report.json',report);write_json(out/'dynamics_report.json',report)
    if rows:
        np.savez_compressed(out/'trajectory.npz',**{k:np.asarray([r[k] for r in rows]) for k in rows[0]})
        world=np.asarray(worlds)
        np.savez_compressed(out/'visual_states.npz',link_paths=paths,link_world=world,time_s=np.arange(len(world))/fps)
        stage.GetRootLayer().Export(str(out/'replay.usda'))
        replay=Usd.Stage.Open(str(out/'replay.usda'))
        from envs.common.playback import disable_physics
        disable_physics(replay)
        for j,path in enumerate(paths):
            xf=UsdGeom.Xformable(replay.GetPrimAtPath(path));xf.ClearXformOpOrder();xf.SetResetXformStack(True)
            op=xf.AddTransformOp(opSuffix='simulated');op.Set(Gf.Matrix4d(world[0,j].T.tolist()))
            for i,pose in enumerate(world[:,j]):op.Set(Gf.Matrix4d(pose.T.tolist()),i)
        if not task:
            from envs.computer_plug.scene import update_cable
            body_index = paths.index(body)
            for i, pose in enumerate(world[:,body_index]):
                update_cable(replay, cfg, np.linalg.inv(frame) @ pose, i)
        replay.SetTimeCodesPerSecond(fps);replay.SetFramesPerSecond(fps);replay.SetStartTimeCode(0);replay.SetEndTimeCode(len(world)-1)
        replay.GetRootLayer().Save()
    if error: raise RuntimeError(error)
    return report
