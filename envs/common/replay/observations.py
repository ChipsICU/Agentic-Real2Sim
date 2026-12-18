"""Reproducible visual observations, separate from simulated object states.

Task adapters reuse the repository's explicit video annotations and finite
geometry estimates. They never author an object's pose during integration.
"""
import copy
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def write_json(path, data):
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False,
        default=lambda x:np.asarray(x).tolist())+'\n')


def estimate_layout(cfg, rec, out):
    cfg=copy.deepcopy(cfg)
    if cfg['task_name']!='peg_insertion': return cfg,None
    from envs.peg_insertion.real_replay.reconstruct import estimate_layout as peg_layout, fit_camera
    from envs.common.physics.recording import kinematics, free_effort_fit, fit_contact
    fps=cfg['control_hz']; kin=kinematics(rec['qpos'],fps)
    index=np.arange(len(rec['qpos']))
    if len(index)!=1500:
        raise ValueError('Peg video annotations belong to the 1500-frame episode_0 recording')
    free=(index<280)|((index>430)&(index<565))|((index>780)&(index<825))|(index>1090)
    baseline,_,_=free_effort_fit(kin,rec['effort'],free)
    calibration=cfg.get('replay',{}).get('force_calibration',{})
    peak=float(calibration.get('peak_n',41.7))
    press=calibration.get('window_frames',[835,1058])
    force,_,contact=fit_contact(kin['tip'],kin['jac'],rec['effort'],baseline,fps,press,peak)
    layout=peg_layout(kin,force,fps); camera=fit_camera(kin,layout)
    refinement = cfg.get('replay', {}).get('initial_layout_refinement', {})
    if refinement:
        for name in ('holder', 'socket'):
            delta = np.asarray(refinement.get(name+'_translation_delta_m', [0., 0., 0.]))
            if delta.shape != (3,) or not np.isfinite(delta).all() or np.linalg.norm(delta)>.03:
                raise ValueError('Initial contact registration must be a bounded 3D translation')
            layout[name+'_translation_m'] += delta
        layout['pickup_top_m'] = layout['holder_translation_m']+[0., -.04, .06]
        yaw=refinement.get('socket_yaw_deg',cfg['layout']['task'].get('socket_yaw_deg',0.))
        cfg['layout']['task']['socket_yaw_deg']=yaw
        layout['goal_translation_m'] = layout['socket_translation_m']+Rotation.from_euler('z',yaw,degrees=True).apply([-.065, -.007, 0.])
        layout['contact_registration'] = refinement

    cfg.setdefault('replay', {}).setdefault('camera_registration', {})['camera_f'] = {
        'world_from_opencv_camera': np.asarray(camera['world_from_opencv_camera']).tolist()}
    cfg['layout']['robot_translation_m']=[0,-.8,float(layout['left_base'][2,3]-.9816293209791184)]
    cfg['layout']['task'].update(holder_translation_m=layout['holder_translation_m'].tolist(),
        socket_translation_m=layout['socket_translation_m'].tolist(),
        plug_translation_m=(layout['pickup_top_m']-[0,0,.04]).tolist())
    data=dict(layout={k:v for k,v in layout.items() if k!='world_tip'},camera=camera,
        contact=contact,events_frames=dict(grasp=398,release=655),fps=fps,
        force_scale_source=calibration.get('source','user_provided_peak'),
        target_peak_force_n=peak)
    write_json(out/'layout_estimate.json',data)
    return cfg,dict(report=data,force=force)


def prepare(stage,cfg,rec,source,out,peg=None):
    from envs.common.recorded_motion import world_poses
    from envs.common.expert.interface import task_interface
    canonical=task_interface(cfg['task_name']).config_path
    defaults=json.loads(canonical.read_text())
    if cfg['task_name']=='close_laptop':
        original=canonical.parent/defaults['episodes'][cfg['episode']]['source']
    else: original=canonical.parent/defaults['replay']['source']
    from .preparation import file_hash
    expected=file_hash(original.resolve())
    actual=file_hash(source)
    if actual!=expected:
        raise ValueError('Video annotations do not belong to this recording; provide new observations before fitting')
    from envs.common.recording import recording_times
    n=len(rec['qpos']); times=recording_times(rec,cfg['control_hz'])
    q=rec['qpos'].copy(); info={}
    q[:, [6, 13]] = rec['action'][:, [6, 13]]
    paths,raw=world_poses(stage,q)
    if cfg['task_name']=='close_laptop':
        from envs.close_laptop.replay import angles
        from envs.close_laptop.contact import extract,reconstruct
        observed=np.deg2rad(angles(cfg,n))
        from .cameras import fit_laptop_wrist
        fit_laptop_wrist(stage,cfg,paths,raw,observed,out)
        if cfg.get('replay', {}).get('reconstruct_contact', False):
            q,derived,diagnostics=reconstruct(q,raw,extract(stage,paths),cfg,observed_angles=np.rad2deg(observed))
        else:
            derived=np.rad2deg(observed)
            diagnostics=dict(joint_correction_rad=np.zeros_like(q),contact_reconstruction_enabled=False)
        np.savez_compressed(out/'contact_reconstruction.npz',**diagnostics,
            derived_angle_rad=np.deg2rad(derived),image_angle_rad=observed)
        info=dict(provenance='Manual video angle/corner annotations plus finite-mesh robot contact reconstruction',
            camera=cfg['front_alignment'],geometry_constraints_used=True)
        values=dict(angle_rad=observed)
    elif cfg['task_name']=='close_microwave':
        from .cameras import fit_microwave_wrist
        fit_microwave_wrist(stage,cfg,paths,raw,out)
        from envs.close_microwave.replay import door_angles
        values=dict(angle_rad=np.deg2rad(door_angles(cfg,n)))
        info=dict(provenance=cfg['replay']['angle_provenance'],
            registration=cfg['replay']['robot_alignment_provenance'],geometry_constraints_used=True)
    else:
        from envs.peg_insertion.real_replay.refine import constrain_contact
        data=peg['report']; layout=data['layout']; hand=raw[:,paths.index(
            '/World/Robot/Lift/LeftArm/Piper/base_link/link1/link2/link3/link4/link5/link6')]
        plug0=np.eye(4);plug0[:3,:3]=Rotation.from_euler('z',180,degrees=True).as_matrix()
        plug0[:3,3]=np.asarray(layout['pickup_top_m'])-[0,0,.04]
        grasp,release=398,655
        attach=np.linalg.inv(hand[grasp])@plug0
        plug=np.repeat(plug0[None],n,axis=0);plug[grasp:release+1]=hand[grasp:release+1]@attach
        goal=np.asarray(layout['goal_translation_m']);shallow=goal+[0,0,layout['shallow_depth_above_seated_m']]
        release_pose=plug[release].copy()
        seated_rotation=Rotation.from_euler('z',
            180.+cfg['layout']['task'].get('socket_yaw_deg',0.),degrees=True).as_matrix()
        rotations=Slerp([0,1],Rotation.from_matrix([release_pose[:3,:3],seated_rotation]))
        for i in range(release+1,n):
            s=np.clip((i-release)/55,0,1);s=s*s*(3-2*s)
            plug[i,:3,:3]=rotations(s).as_matrix()
            plug[i,:3,3]=(1-s)*release_pose[:3,3]+s*shallow
            if i>=835:
                fraction=np.clip(peg['force'][i]/data['target_peak_force_n'],0,1)
                plug[i,2,3]=min(plug[i-1,2,3],shallow[2]-fraction*layout['shallow_depth_above_seated_m'])
        constrain_contact(stage,out,data,{'qpos':q},paths,raw,plug,
                          cfg.get('replay',{}).get('contact_reconstruction'))
        q=np.load(out/'contact_correction.npz')['qpos_visual']
        values=dict(position_m=plug[:,:3,3],rotation_matrix=plug[:,:3,:3])
        info=dict(provenance='Image landmarks + robot FK during grasp; estimated release/press interpolation',
            camera=data['camera'],geometry_constraints_used=True,
            limitations=['Post-release trajectory is sparse and model-assisted; not a dense measured object track.'])
    # Measured jaw opening under load is not a position command: commanding it
    # removes the squeeze that supported the real object. Preserve arm pose
    # reconstruction, but drive the jaws with the recorded actuator requests.
    q[:, [6, 13]] = rec['action'][:, [6, 13]]
    command_source=cfg.get('replay',{}).get('robot_command_source','reconstructed_position')
    if command_source=='recorded_action':
        q=rec['action'].copy()
    elif command_source!='reconstructed_position':
        raise ValueError('Unknown replay robot_command_source')
    info.update(gripper_commands='Recorded action columns 6 and 13; measured openings retained in qpos_recorded',
        robot_command_source=command_source,
        source=str(source),source_sha256=actual,
        observation_source='video_annotations_and_robot',
        time_sync='HDF5 timestamps' if 'time_s' in rec else 'HDF5 frame index / configured control_hz (no timestamps in source)',
        external_video_role='Initial layout reference only; never a replay clock or acceptance target',
        validation_protocol=cfg.get('replay',{}).get('validation_protocol','recorded_timing'),
        maximum_joint_correction_rad=float(np.abs(q-rec['qpos']).max()),
        raw_recording_preserved=True,independent_force_measurement=False)
    np.savez_compressed(out/'observations.npz',time_s=times,qpos_recorded=rec['qpos'],
                        action_recorded=rec['action'],qpos_reconstructed=q,**values)
    write_json(out/'observation_report.json',info)
    return q


def compare(out, report):
    """Reject a replay that runs successfully but differs from the observed task."""
    out=Path(out); obs=np.load(out/'observations.npz');sim=np.load(out/'trajectory.npz')
    t=sim['time_s']; source_t=obs['time_s']
    full=bool(abs(t[0]-source_t[0])<1e-8 and abs(t[-1]-source_t[-1])<1/report['physics_hz'])
    protocol=report['config'].get('replay',{}).get('validation_protocol','recorded_timing')
    if protocol not in ('recorded_timing','measured_visual_track'):
        raise ValueError('Unknown replay validation protocol')
    from envs.common.expert.policy import joint_targets
    reference=joint_targets(obs['qpos_recorded'],report['robot_joint_names'])
    arm_ids=[i for i,name in enumerate(report['robot_joint_names']) if name.endswith(tuple('joint'+str(j) for j in range(1,7)))]
    expected=np.column_stack([np.interp(t,source_t,reference[:,i]) for i in arm_ids])
    joint_error=sim['q'][:,arm_ids]-expected
    joint_max=float(np.abs(joint_error).max())
    joint_rmse=float(np.sqrt(np.mean(joint_error**2)))
    tolerance=report['config'].get('replay',{}).get('max_recorded_joint_error_rad',.35)
    clock_ok=bool(len(t)==round(source_t[-1]*report['physics_hz'])+1 and
                  np.allclose(np.diff(t),1/report['physics_hz'],atol=1e-8,rtol=0) and
                  'reference_frame' in sim and np.allclose(sim['reference_frame'],
                      np.minimum(np.arange(len(t))/report['physics_hz']*report['fps'],len(source_t)-1),atol=1e-6,rtol=0))
    if 'angle_rad' in obs:
        target=np.interp(t,source_t,obs['angle_rad'])
        error=sim['object_angle_rad']-target
        metrics=dict(angle_rmse_deg=float(np.rad2deg(np.sqrt(np.mean(error**2)))),
            angle_max_error_deg=float(np.rad2deg(np.abs(error).max())))
        matched=metrics['angle_rmse_deg']<=3 and metrics['angle_max_error_deg']<=8
        thresholds=dict(angle_rmse_deg=3.,angle_max_error_deg=8.)
    else:
        target=np.column_stack([np.interp(t,source_t,obs['position_m'][:,j]) for j in range(3)])
        error=np.linalg.norm(sim['object_position_m']-target,axis=1)
        metrics=dict(position_rmse_m=float(np.sqrt(np.mean(error**2))),position_max_error_m=float(error.max()))
        matched=metrics['position_rmse_m']<=.005 and metrics['position_max_error_m']<=.015
        thresholds=dict(position_rmse_m=.005,position_max_error_m=.015)
        if 'object_quaternion_wxyz' in sim:
            rotation=Slerp(source_t,Rotation.from_matrix(obs['rotation_matrix']))(np.clip(t,source_t[0],source_t[-1]))
            measured=Rotation.from_quat(sim['object_quaternion_wxyz'][:,[1,2,3,0]])
            angular_error=np.rad2deg((measured*rotation.inv()).magnitude())
            metrics.update(rotation_rmse_deg=float(np.sqrt(np.mean(angular_error**2))),
                           rotation_max_error_deg=float(angular_error.max()))
            thresholds.update(rotation_rmse_deg=3.,rotation_max_error_deg=8.)
            matched=matched and metrics['rotation_rmse_deg']<=3 and metrics['rotation_max_error_deg']<=8
        else:
            metrics['rotation_validation']='Missing simulated orientation'
            matched=False
    from .projection import compare_images
    image_validation=compare_images(out,report)
    image_agreement=image_validation['status']=='PASS'
    from .force import peak_constraint
    force_validation=peak_constraint(report['config'],t,sim['robot_contact_force_world_n'],
                                    sim['robot_contact_torque_world_nm'] if 'robot_contact_torque_world_nm' in sim else None) if report['config'].get('replay',{}).get('force_calibration') else None
    force_agreement=force_validation is None or force_validation['status']=='PASS'
    metrics.update(recorded_joint_rmse_rad=joint_rmse,recorded_joint_max_error_rad=joint_max)
    thresholds['recorded_joint_max_error_rad']=tolerance
    checks=dict(full_source_duration=full,source_clock=clock_ok,recorded_robot_tracking=joint_max<=tolerance)
    if protocol=='measured_visual_track':
        checks.update(object_motion_agreement=matched,image_alignment=image_agreement)
    result=dict(status='PASS' if all(checks.values()) and force_agreement else 'FAIL',metrics=metrics,thresholds=thresholds,
        protocol=protocol, checks=checks,
        diagnostics=dict(object_motion_agreement=matched,image_alignment=image_agreement,
            visual_targets='Annotation/model estimates; not independent dense measurements'),
        image_validation=image_validation,
        scope='HDF5 clock and recorded arm motion; physical completion is checked by runtime; supplied force peaks remain required')
    if force_validation is not None:
        result['force_validation']=force_validation
        result['checks']['force_peak_agreement']=force_agreement
    write_json(out/'replay_validation.json',result)
    return result
