"""Shared PhysX robot/contact rollout for real replay and hinge experts.

Only initial states are set. During integration, object motion comes from
contact and the common passive model. A rendered animation is exported from
the integrated states, not from separately fitted object keyframes.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

from envs.common.physics.profiles import calibration_status, resolved_model
from envs.common.physics.runtime import HingeMechanism, contact_wrench
from envs.common.recording import load_recording
from .policy import joint_targets, RecordedPolicy


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False,
        default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x.item())+'\n')


def run_episode(app, cfg, out, *, mode='expert', source=None, max_steps=None, seed=0, prepare_only=False):
    import omni.usd
    import omni.timeline
    from pxr import Usd, UsdGeom, UsdPhysics, Gf, PhysxSchema
    from isaacsim.core.experimental.prims import Articulation, RigidPrim
    from isaacsim.core.experimental.utils.backend import use_backend
    from isaacsim.core.simulation_manager import SimulationManager as SM
    import isaacsim.core.experimental.utils.app as app_utils
    from envs.common.scene import matrix
    from envs.common.kinematics import ArmIK
    from robots.split_aloha.paths import PIPER_XML

    is_insertion = cfg['task_name'] == 'peg_insertion'
    out = Path(out).resolve()
    from envs.common.config import REPO
    if out.is_relative_to(REPO/'data/runs'):
        raise ValueError('Existing runs are protected; use data/validation')
    out.mkdir(parents=True, exist_ok=True)
    if any(p.name!='process.log' for p in out.iterdir()):
        raise ValueError('Rollout output must be new or empty; existing artifacts are preserved')
    if mode not in ('replay', 'expert'):
        raise ValueError('Unknown rollout mode')
    if mode == 'expert' and source is not None:
        raise ValueError('Autonomous expert cannot consume a recording')
    if mode == 'expert' and is_insertion:
        raise ValueError('Use the configured insertion expert interface')
    rec, images = None, {}
    if mode == 'replay':
        source = Path(source or Path(cfg['_source_config']).parent /
                      (cfg['source'] if cfg['task_name']=='close_laptop' else cfg['replay']['source'])).resolve()
        rec, images = load_recording(source)
        if cfg['task_name']=='close_laptop':
            cfg['source'] = str(source)
        else:
            cfg['replay']['source'] = str(source)
    fps = cfg['control_hz']; hz = cfg['physics_hz']; dt = 1 / hz
    if rec is not None:
        from envs.common.recording import recording_times
        recording_times(rec, fps)
    if hz % fps:
        raise ValueError('physics_hz must be an integer multiple of control_hz')
    stride = hz // fps
    peg_estimate=None
    prepared = mode == 'replay' and cfg.get('replay', {}).get('prepared_observations')
    if mode=='replay' and not prepared:
        from envs.common.replay.observations import estimate_layout
        cfg,peg_estimate=estimate_layout(cfg,rec,out)
    if cfg['task_name'] == 'close_laptop':
        from envs.close_laptop.scene import build, LID as body
        stage = build(out/'scene.usda', cfg, dynamic=True, initialize_recording=False)
        root = '/World/Objects/Laptop'; joint_name = 'lid_hinge_joint'
        axis = Rotation.from_euler('z', cfg['layout']['laptop_yaw_deg'], degrees=True).apply([-1.,0,0])
        origin = (matrix(stage, root) @ np.array([0,.1125,.0103,1]))[:3]
        initial_angle = cfg['lid']['initial_deg']
    elif not is_insertion:
        from envs.close_microwave.scene import build, DOOR as body, MICROWAVE as root
        stage = build(out/'scene.usda', cfg)
        joint_name = 'door_hinge_joint'; axis = np.array([0.,0.,-1.])
        joint = UsdPhysics.Joint(stage.GetPrimAtPath(root+'/'+joint_name))
        origin = (matrix(stage, root+'/body') @ np.r_[joint.GetLocalPos0Attr().Get(),1])[:3]
        initial_angle = cfg['door']['initial_deg']
    else:
        from envs.peg_insertion.scene import build, PLUG as body
        stage = build(out/'scene.usda',Path(cfg['table']),Path(cfg['task']),cfg['overview'],cfg['layout'])
        root = '/World/Task'; axis = np.array([0.,0.,1.]); initial_angle = 0.
        origin = matrix(stage, root+'/Socket/Outlet1')[:3,3]
        physical = cfg['physics']['parameters']
        UsdPhysics.MassAPI.Apply(stage.GetPrimAtPath(body)).CreateMassAttr(physical['mass_kg'])
    from envs.common.replay.cameras import apply_cameras
    apply_cameras(stage,cfg)
    from envs.common.physics.geometry import use_visible_finger_hulls
    use_visible_finger_hulls(stage,cfg['physics']['parameters'].get('gripper_friction'),
                            cfg['physics'].get('finger_collision_approximation','convexHull'))
    reconstructed_q=None
    if mode=='replay':
        if prepared:
            from envs.common.replay.preparation import load_preparation
            reconstructed_q=load_preparation(cfg,source,out)
        else:
            from envs.common.replay.observations import prepare
            reconstructed_q=prepare(stage,cfg,rec,source,out,peg_estimate)
        if prepare_only:
            from envs.common.replay.preparation import save_preparation
            return save_preparation(cfg,source,out)
    ctl = cfg['expert']
    if not is_insertion:
        from envs.common.physics.runtime import apply_body_properties
        model_parameters = resolved_model(cfg)['parameters']
        bodies = {'base':'base','lid':'lid_hinge'} if cfg['task_name']=='close_laptop' else {
            'body':'body','door':'door_hinge','button':'button','turntable':'turntable'}
        # Some visual-only source parts have no body; only apply to rigid links.
        bodies = {k:v for k,v in bodies.items() if stage.GetPrimAtPath(root+'/'+v)
                  and stage.GetPrimAtPath(root+'/'+v).HasAPI(UsdPhysics.RigidBodyAPI)}
        apply_body_properties(stage,root,model_parameters,bodies)
    for side in ('LeftArm', 'RightArm'):
        for j in range(1,7):
            drive = UsdPhysics.DriveAPI.Get(stage.GetPrimAtPath(f'/World/Robot/Joints/{side}_joint{j}'), 'angular')
            drive.GetStiffnessAttr().Set(ctl['joint_kp'])
            drive.GetDampingAttr().Set(ctl['joint_kd'])
            drive.GetMaxForceAttr().Set(ctl.get(f'max_joint{j}_effort_nm', ctl['max_joint_effort_nm']))
    PhysxSchema.PhysxSceneAPI.Apply(stage.GetPrimAtPath('/World/PhysicsScene')).CreateTimeStepsPerSecondAttr(hz)
    stage.SetStartTimeCode(0); stage.SetEndTimeCode(1)
    stage.GetRootLayer().Save()
    omni.usd.get_context().open_stage(str(out/'scene.usda'))
    stage = omni.usd.get_context().get_stage()
    robot = Articulation('/World/Robot'); task = None if is_insertion else Articulation(root+'/FixedBase')
    filters = [str(p.GetPath()) for p in stage.Traverse()
               if p.HasAPI(UsdPhysics.RigidBodyAPI) and str(p.GetPath()).startswith('/World/Robot/')]
    robot_filter_count = len(filters)
    if is_insertion: filters += [root+'/Socket', root+'/Holder']
    observed = RigidPrim(body, contact_filter_paths=filters, max_contact_count=8192)
    observed.set_enabled_contact_tracking(True)
    SM.enable_fabric(True); SM.set_physics_dt(dt); app_utils.play(commit=True)
    for _ in range(4): app.update()
    names = list(robot.dof_names); task_names = list(task.dof_names) if task else []
    hinge = task_names.index(joint_name) if task else None
    targets = joint_targets(reconstructed_q, names) if rec is not None else None
    if is_insertion:
        from envs.common.physics.insertion import InsertionResistance
        mechanism = InsertionResistance(origin,physical['resistance_n'],physical['mass_kg'],physical['entry_gap_m'],hz,
                                        physical.get('implicit_static_friction',False),
                                        physical.get('resistance_gap_profile_m'))
    else:
        mechanism = HingeMechanism(cfg)
    sim_view = SM.get_physics_simulation_view().create_articulation_view(robot.paths)
    paths = list(sim_view.link_paths[0])
    task_view = SM.get_physics_simulation_view().create_articulation_view(task.paths) if task else None
    task_paths = list(task_view.link_paths[0]) if task_view else [body]
    paths += task_paths
    ik = {side: ArmIK(PIPER_XML, matrix(stage, f'/World/Robot/Lift/{side}/Piper/base_link'))
          for side in ('LeftArm','RightArm')}
    arm_ids = {side: [names.index(f'{side}_joint{j}') for j in range(1,9)] for side in ik}
    if mode == 'expert':
        from .hinge import HingeExpert
        from envs.common.physics.geometry import closed_finger_vertices
        initial = np.zeros(len(names))
        for ids in arm_ids.values(): initial[ids[:6]] = [0., 1.57, -1.3485, 0., 0., 0.]
        policy = HingeExpert(cfg, ik[cfg.get('expert_arm','LeftArm')], names, initial,
                             origin, axis, matrix(stage,root)[:3,:3],
                             closed_finger_vertices(stage,cfg['expert_arm'],ik[cfg['expert_arm']]))
        steps = round(40*hz)+1
    else:
        policy = RecordedPolicy(targets, fps, ctl['max_joint_error_rad'])
        initial = targets[0].copy()
        steps = (len(targets)-1)*stride+1
    if max_steps is not None: steps = min(steps, max_steps)
    rows=[]; worlds=[]; frames=[]; frame_q=[]; angles=[]; contact_samples=0; held=0.; max_hold=0.
    from envs.common.replay.preparation import file_hash
    report = dict(task=cfg['task_name'], mode='dynamic_'+mode, config=cfg,
                  simulation_driven=True, source=str(source) if source else None, image_shapes=images,
                  source_sha256=file_hash(source) if source else None,
                  recording_consumed=rec is not None, policy_kind='scene_state' if mode=='expert' else 'recorded',
                  physics_model=calibration_status(cfg), physical_parameters=resolved_model(cfg),
                  physics_hz=hz, fps=fps, state_resets_after_initialization=0,
                  robot_joint_names=names,
                  planned_physics_steps=steps, contact_filter_paths=filters,
                  actuation='robot joint drives and gravity support; object receives passive mechanism only')
    write_json(out/'report.json', report)
    rollout_error = None
    try:
        with use_backend('tensor', raise_on_fallback=True):
            if mode == 'expert':
                rng = np.random.default_rng(seed)
                for ids in arm_ids.values(): initial[ids[:6]] += rng.uniform(-ctl['seed_joint_jitter_rad'],ctl['seed_joint_jitter_rad'],6)
            robot.set_dof_positions(initial[None]); robot.set_dof_velocities(np.zeros((1,len(names))))
            robot.set_dof_position_targets(initial[None])
            if task:
                tq = np.zeros((1,len(task_names))); tq[0,hinge] = np.deg2rad(initial_angle)
                task.set_dof_positions(tq); task.set_dof_velocities(np.zeros_like(tq))
            SM.get_physics_simulation_view().update_articulations_kinematic()
            for step in range(steps):
                q=robot.get_dof_positions().numpy()[0].copy()
                dq=robot.get_dof_velocities().numpy()[0].copy()
                if task:
                    angle=float(task.get_dof_positions().numpy()[0,hinge]); speed=float(task.get_dof_velocities().numpy()[0,hinge])
                else:
                    p,quat = observed.get_world_poses(); v,w = observed.get_velocities()
                    position=p.numpy()[0]; velocity=v.numpy()[0]
                    angle=float(position[2]-origin[2]); speed=float(velocity[2])
                data=[x.numpy().copy() for x in observed.get_contact_force_data(dt=dt)]
                friction=[x.numpy().copy() for x in observed.get_friction_data(dt=dt)]
                force,moment=contact_wrench(*data[:3],data[4],data[5],origin,friction)
                robot_force,robot_moment=contact_wrench(
                    *data[:3],data[4][...,:robot_filter_count],data[5][...,:robot_filter_count],origin,
                    (friction[0],friction[1],friction[2][...,:robot_filter_count],friction[3][...,:robot_filter_count]))
                external=float(moment@axis)
                if task:
                    passive=mechanism.effort(angle,speed,external,dt)
                else:
                    vertical_cosine=Rotation.from_quat(quat.numpy()[0][[1,2,3,0]]).as_matrix()[2,2]
                    upright=vertical_cosine>.995
                    resistance_upright=vertical_cosine>np.cos(np.deg2rad(
                        physical.get('resistance_tilt_tolerance_deg',np.rad2deg(np.arccos(.995)))))
                    # The implicit axial balance must include tangential
                    # friction as well as contact normals. ``force`` is the
                    # already reconstructed total contact wrench above.
                    applied=mechanism.apply(observed,position,velocity,force[None],resistance_upright)
                    passive=float(applied[2])
                reference_frame=policy.frame if mode=='replay' else -1.
                target=(policy.command(q,dt) if mode=='replay' else
                        policy.command(q,angle,speed,robot_force,bool(mechanism.state and mechanism.state.latched),dt))
                robot.set_dof_position_targets(target[None])
                gravity=np.zeros(len(names))
                for side, ids in arm_ids.items():
                    gravity[ids[:6]]=ik[side].gravity(q[ids])[:6]*ctl.get('gravity_compensation_scale',1.)
                robot.set_dof_efforts(gravity[None])
                effort=np.zeros((1,len(task_names)))
                if task: effort[0,hinge]=passive
                if 'button_joint' in task_names:
                    button=task_names.index('button_joint')
                    bq=float(task.get_dof_positions().numpy()[0,button]); bv=float(task.get_dof_velocities().numpy()[0,button])
                    from envs.common.physics.hinge import spring_damper_hold
                    b=mechanism.profile['button']; effort[0,button]=spring_damper_hold(bq,bv,b['return_spring_n_m'],b['damping_n_s_m'])
                if task: task.set_dof_efforts(effort)
                contact_samples += int(np.linalg.norm(robot_force)>.15)
                tolerance=np.deg2rad(cfg.get('door',{}).get('success_angle_deg',2.))
                closed=abs(angle)<tolerance and abs(speed)<np.deg2rad(5.)
                if task and mechanism.state:
                    closed = closed and mechanism.state.latched
                if is_insertion:
                    closed=(abs(angle)<cfg['position_tolerance_m'] and np.linalg.norm(position[:2]-origin[:2])<cfg['position_tolerance_m']
                            and np.linalg.norm(velocity)<cfg['speed_tolerance_m_s'] and upright)
                held=held+dt if closed else 0.; max_hold=max(max_hold,held)
                body_pose=observed.get_world_poses()
                body_position=body_pose[0].numpy()[0].copy()
                body_quaternion=body_pose[1].numpy()[0].copy()
                rows.append(dict(time_s=step*dt,q=q,dq=dq,target_q=target,object_position_m=body_position,
                    object_quaternion_wxyz=body_quaternion,
                    object_angle_rad=angle,object_velocity_rad_s=speed,
                    contact_force_world_n=force,contact_torque_nm=external,passive_torque_nm=passive,
                    robot_contact_force_world_n=robot_force,robot_contact_torque_world_nm=robot_moment,
                    object_latched=bool(task and mechanism.state and mechanism.state.latched),
                    phase=policy.phase if mode=='expert' else 'replay',
                    reference_frame=reference_frame,robot_gravity_effort=gravity,
                    joint_tracking_error_rad=float(np.max(np.abs(q-target)))))
                if step % stride == 0:
                    task_raw=task_view.get_link_transforms().numpy()[0] if task_view else np.r_[position,quat.numpy()[0][[1,2,3,0]]][None]
                    raw=np.concatenate([sim_view.get_link_transforms().numpy()[0],task_raw])
                    poses=np.tile(np.eye(4),(len(raw),1,1)); poses[:,:3,3]=raw[:,:3]
                    poses[:,:3,:3]=Rotation.from_quat(raw[:,3:7]).as_matrix()
                    worlds.append(poses); frames.append(reference_frame); frame_q.append(q); angles.append(np.rad2deg(angle))
                if not np.isfinite(np.r_[q,dq,angle,speed,force]).all():
                    raise RuntimeError('Nonfinite physical state')
                if np.linalg.norm(force)>ctl['max_contact_force_n']:
                    matrix_forces=observed.get_contact_force_matrix(dt=dt).numpy()[0]
                    report['force_limit_contacts']=[dict(path=path,force_world_n=matrix_forces[i].tolist())
                        for i,path in enumerate(filters) if np.linalg.norm(matrix_forces[i])>.01]
                    raise RuntimeError('Contact force limit exceeded')
                if mode=='expert' and policy.done: break
                if step+1<steps: SM.step(update_fabric=True)
                if step % hz == 0: print('DYNAMICS', cfg['task_name'], step, '/', steps, 'angle',round(np.rad2deg(angle),2),flush=True)
    except BaseException as error:
        rollout_error = error
        report.update(status='FAILED',error=f'{type(error).__name__}: {error}')
        write_json(out/'report.json',report)
    finally:
        omni.timeline.get_timeline_interface().stop()
        if rows:
            np.savez_compressed(out/'trajectory.npz',**{k:np.asarray([r[k] for r in rows]) for k in rows[0]})
    world=np.asarray(worlds); frames=np.asarray(frames)
    final_closed=closed
    checks=dict(finite=bool(np.isfinite(world).all()), robot_contact=contact_samples>0,
                no_runtime_error=rollout_error is None,
                closed_and_held=final_closed and held>=ctl['success_hold_s'],
                **({'full_reference':policy.frame>=len(targets)-1} if mode=='replay' else
                   {'autonomous_policy':rec is None, 'completed_policy':policy.done}),
                no_object_state_overwrite=True,
                robot_tracking=max(r['joint_tracking_error_rad'] for r in rows)<=ctl['max_joint_error_rad'])
    report.update(status='SUCCESS' if all(checks.values()) else 'FAILED', checks=checks,
        frames=len(world),duration_s=len(world)/fps,contact_samples=contact_samples,
        maximum_closed_hold_s=max_hold,model_name=cfg['model_name'],time_warped=False,
        completed_physics_steps=len(rows),final_reference_frame=policy.frame if mode=='replay' else None,
        task_config_sha256=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest(),
        asset_provenance_sha256=hashlib.sha256((Path(cfg['task'])/'metadata/provenance.json').read_bytes()).hexdigest(),
        limitations=['Replay follows recorded robot motion; expert observes scene state and generates IK commands.',
                     'Physical and visual agreement must pass independent calibration before dataset release.'])
    write_json(out/'report.json',report)
    if rec is not None: np.savez_compressed(out/'recording.npz',**dict(rec,time_s=recording_times(rec,fps)))
    angle_key='lid_angle_deg' if cfg['task_name']=='close_laptop' else 'door_angle_deg'
    np.savez_compressed(out/'visual_states.npz',link_paths=paths,link_world=world,
        source_frame=frames,playback_qpos=np.asarray(frame_q),time_s=np.arange(len(world))/fps,
        **{angle_key:angles})
    # Offline playback is a cache of physical states, never a substitute for the rollout.
    stage.GetRootLayer().Export(str(out/'replay.usda'))
    replay=Usd.Stage.Open(str(out/'replay.usda'))
    from envs.common.playback import disable_physics
    disable_physics(replay)
    for j,path in enumerate(paths):
        xf=UsdGeom.Xformable(replay.GetPrimAtPath(path)); xf.ClearXformOpOrder(); xf.SetResetXformStack(True)
        op=xf.AddTransformOp(opSuffix='simulated')
        op.Set(Gf.Matrix4d(world[0,j].T.tolist()))
        for frame,pose in enumerate(world[:,j]): op.Set(Gf.Matrix4d(pose.T.tolist()),frame)
    if cfg['task_name']=='close_microwave':
        from robots.split_aloha.cameras import camera_path
        original=UsdGeom.Camera.Get(replay,camera_path(replay,'camera_f'))
        from envs.common.scene import transform
        cam=UsdGeom.Camera.Define(replay,'/World/RecordedCamera')
        transform(replay,str(cam.GetPath()),matrix(replay,str(original.GetPath())),reset=True)
        for key in ('focalLength','horizontalAperture','verticalAperture','clippingRange'):
            cam.GetPrim().GetAttribute(key).Set(original.GetPrim().GetAttribute(key).Get())
    replay.SetTimeCodesPerSecond(fps); replay.SetFramesPerSecond(fps)
    replay.SetStartTimeCode(0); replay.SetEndTimeCode(len(world)-1)
    replay.GetRootLayer().Save()
    if mode=='replay':
        from envs.common.replay.observations import compare
        agreement=compare(out,report)
        report['replay_validation']=agreement
        report['checks']['recorded_replay_agreement']=agreement['status']=='PASS'
        report['status']='SUCCESS' if all(report['checks'].values()) else 'FAILED'
        write_json(out/'report.json',report)
    write_json(out/'dynamics_report.json',report)
    if rollout_error is not None:
        raise rollout_error
    return report
