"""Check complete exported recordings, composed geometry and decoded videos."""
import hashlib
import json
import subprocess
from pathlib import Path
import numpy as np


def validate(output):
    output = Path(output)
    if json.loads((output/'report.json').read_text()).get('simulation_driven'):
        from envs.common.expert.validate import validate as validate_physical
        return validate_physical(output, require_success=True)
    from pxr import Usd, UsdGeom, UsdShade, UsdPhysics
    from scipy.spatial.transform import Rotation
    from envs.common.scene import matrix
    from envs.common.recorded_motion import world_poses
    from envs.common.recording import load_recording
    from robots.split_aloha.cameras import camera_path, read_intrinsics
    from .scene import LAPTOP, LID
    from .third_view import probe
    output = Path(output)
    report = json.loads((output/'report.json').read_text()); cfg = report['config']
    original, _ = load_recording(report['source'])
    recorded = np.load(output/'recording.npz'); visual = np.load(output/'visual_states.npz')
    n = len(original['qpos']); stage = Usd.Stage.Open(str(output/'replay.usda'))
    sha = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
    provenance = json.loads((Path(cfg['task'])/'metadata/provenance.json').read_text())
    checks = {
        'source_preserved': sha(report['source']) == report['source_sha256'],
        'configuration_current': sha(cfg['_source_config']) == report['task_config_sha256'],
        'asset_integrity': all(sha(Path(cfg['task'])/p) == h for p,h in provenance['files_sha256'].items()),
        'recorded_arrays_unchanged': all(np.array_equal(recorded[k], v) and recorded[k].dtype == v.dtype for k,v in original.items()),
        'original_timing': n == report['frames'] == 500 and report['fps'] == 30 and report['duration_s'] == n/30,
        'source_frame_mapping': np.array_equal(visual['source_frame'], np.arange(n)),
        'bounded_derived_joint_playback': np.max(abs(visual['playback_qpos']-original['qpos'])) <= cfg['contact_reconstruction']['max_joint_correction_rad'],
        'original_gripper_playback': np.array_equal(visual['playback_qpos'][:, [6,13]], original['qpos'][:, [6,13]]),
        'time_samples': np.array_equal(visual['time_s'], np.arange(n)/30),
        'composition_valid': not stage.GetCompositionErrors(),
        'replay_physics_disabled': all(not UsdPhysics.RigidBodyAPI(p).GetRigidBodyEnabledAttr().Get()
                                     for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)),
    }
    lid = stage.GetPrimAtPath(LID).GetAttribute('xformOp:rotateX')
    q = -np.array([lid.Get(i) for i in range(n)])
    checks['lid_curve_and_limits'] = (np.allclose(q, visual['lid_angle_deg']) and np.all((q >= -1e-9)&(q <= 135))
                                     and np.all(np.diff(q) <= 1e-8) and abs(q[-1]) < 1e-8)
    bezel = UsdShade.Shader.Get(stage, LAPTOP+'/Materials/lid_screen/Surface')
    checks['black_bezel'] = (not bezel.GetInput('diffuseColor').HasConnectedSource() and np.allclose(
        bezel.GetInput('diffuseColor').Get(), cfg['appearance']['bezel_color_linear']))
    rel = np.linalg.inv(matrix(stage, '/World/Objects/Table')) @ matrix(stage, LAPTOP)
    corners = np.array([[x,y,0,1] for x in (-.164,.164) for y in (-.1125,.1125)]) @ rel.T
    margin = float(np.min([.5,.3]-np.abs(corners[:,:2])))
    checks['supported_on_table'] = margin >= 0 and abs(rel[2,3]-.77) < .001
    robot = np.eye(4)
    robot[:3,:3] = Rotation.from_euler('z',cfg['layout']['robot_yaw_deg'],degrees=True).as_matrix()
    robot[:3,3] = cfg['layout']['robot_translation_m']
    expected_table = np.eye(4); t = cfg['environment']['table_pose_in_robot']
    expected_table[:3,:3] = Rotation.from_euler('z',t['yaw_deg'],degrees=True).as_matrix()
    expected_table[:3,3] = t['translation_m']
    checks['relative_table_placement'] = np.allclose(matrix(stage,'/World/Objects/Table'), robot@expected_table)
    checks['front_camera_placement'] = np.allclose(matrix(stage,camera_path(stage,'camera_f')),robot@cfg['front_camera_in_robot'])
    paths, expected = world_poses(stage,visual['playback_qpos'])
    checks['playback_forward_kinematics'] = paths == visual['link_paths'].tolist() and np.allclose(expected,visual['link_world'],atol=1e-10)
    max_error=0.
    for j,path in enumerate(paths):
        xf=UsdGeom.Xformable(stage.GetPrimAtPath(path))
        for frame in (0,200,300,380,499):
            max_error=max(max_error,float(np.max(np.abs(np.asarray(xf.ComputeLocalToWorldTransform(frame)).T-expected[frame,j]))))
    checks['authored_timeline_matches_playback'] = max_error < 1e-9
    from .contact import audit, load_geometry
    contact_check = audit(load_geometry(output), visual['link_world'], visual['lid_angle_deg'], cfg)
    (output/'contact_validation.json').write_text(json.dumps(contact_check, indent=2)+'\n')
    checks['finite_mesh_contact_and_nonpenetration'] = contact_check['status']=='PASS'
    checks['contact_at_six_seconds'] = abs(contact_check['gap_at_6s_m']) <= .001
    residuals=[]; source_residuals=[]
    reconstruction=np.load(output/'contact_reconstruction.npz')
    from .contact import lid_frame
    for match in cfg['wrist_alignment']['observations']:
        frame=match['frame']; points=np.asarray(match['local_points']); surface=match['surface']
        camera=camera_path(stage, 'camera_l' if match['camera']=='cam_left_wrist' else 'camera_r')
        cache=UsdGeom.XformCache(frame)
        object_pose=np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(LID if surface=='lid_photo' else LAPTOP+'/base'))).T
        camera_pose=np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(camera))).T
        world=points@object_pose[:3,:3].T+object_pose[:3,3]
        local=(world-camera_pose[:3,3])@camera_pose[:3,:3]*[1,-1,-1]
        fx,fy,cx,cy=read_intrinsics(UsdGeom.Camera.Get(stage,camera))
        pixels=local[:,:2]/local[:,2,None]*[fx,fy]+[cx,cy]
        residuals.extend((pixels-match['image_points']).ravel())
        # Keep the source calibration check separate from the new contact
        # trajectory. Reusing its old pixel threshold would reject a physical
        # correction just because the previous independent lid fit was closer.
        j=6 if match['camera']=='cam_left_wrist' else 15
        mount=np.linalg.inv(visual['link_world'][frame,j])@camera_pose
        source_camera=reconstruction['original_link_world'][frame,j]@mount
        if surface=='lid_photo':
            r,o=lid_frame(cfg,reconstruction['image_prior_lid_angle_deg'][frame])
            source_world=points@r.T+o
        else:
            source_world=world
        source_local=(source_world-source_camera[:3,3])@source_camera[:3,:3]*[1,-1,-1]
        source_pixels=source_local[:,:2]/source_local[:,2,None]*[fx,fy]+[cx,cy]
        source_residuals.extend((source_pixels-match['image_points']).ravel())
    rms=float(np.sqrt(np.mean(np.square(residuals))))
    source_rms=float(np.sqrt(np.mean(np.square(source_residuals))))
    checks['source_wrist_registration'] = source_rms < 10
    checks['derived_wrist_projection_finite'] = np.isfinite(rms)
    force=np.load(output/'forces/model_force.npz')
    force_report=json.loads((output/'forces/report.json').read_text())
    checks['force_timebase'] = np.array_equal(force['time_s'],visual['time_s'])
    checks['force_components'] = np.allclose(np.linalg.norm(force['equivalent_edge_force_world_n'],axis=1),np.abs(force['equivalent_edge_force_n']))
    checks['force_provenance_explicit'] = 'not measured' in force_report['force_kind']
    rendered=json.loads((output/'render_report.json').read_text())
    from .config import render_signature
    checks['render_configuration_current'] = rendered['render_inputs_sha256'] == render_signature(cfg)
    checks['no_video_text_overlay'] = rendered['text_overlay'] is False
    videos={}
    sizes={k:(640,480) for k in ('front','left_wrist','right_wrist')}
    sizes.update(third_person=(1280,720),front_comparison=(1280,480),left_comparison=(1280,480),right_comparison=(1280,480),third_comparison=(2560,720))
    for name,size in sizes.items():
        path=output/(name+'.mp4');stream=probe(path);videos[name]=stream
        checks[name+'_timing_and_size']=(int(stream['nb_frames'])==n and stream['avg_frame_rate']=='30/1'
            and abs(float(stream['duration'])-n/30)<.001 and (stream['width'],stream['height'])==size)
        decoded=subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(path),'-f','null','-'],capture_output=True)
        checks[name+'_fully_decodes']=decoded.returncode==0
        if name in rendered['videos']: checks[name+'_checksum']=sha(path)==rendered['videos'][name]
    mapping=np.load(output/'third_view_mapping.npz')
    third=json.loads((output/'third_comparison_report.json').read_text())
    checks['third_source_mapping']=np.array_equal(mapping['reference_frame'],np.arange(n)+cfg['third_alignment']['offset_frames'])
    checks['third_available_frames']=int(mapping['reference_available'].sum())==third['reference_valid_frames']
    physics=json.loads((output.parent/'physics/validation.json').read_text())
    checks['independent_physx_fixture']=physics['status']=='PASS'
    result={'status':'PASS' if all(checks.values()) else 'FAIL','checks':{k:bool(v) for k,v in checks.items()},
            'videos':videos,'table_support_margin_m':margin,'wrist_full_residual_rms_px':rms,
            'source_wrist_full_residual_rms_px':source_rms,
            'max_authored_pose_error':max_error,
            'contact':contact_check,
            'scope':'Contact-constrained kinematic reconstruction with finite mesh and interframe checks; independent hinge fixture. Robot contact forces are not dynamically validated.'}
    (output/'validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print('VALIDATION',cfg['episode'],result['status'],[k for k,v in checks.items() if not v],flush=True)
    if not all(checks.values()): raise ValueError('Laptop validation failed')
    return result
