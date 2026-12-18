"""Numerical and provenance checks for simulated replay/expert outputs."""
import json
from pathlib import Path
import numpy as np


def validate(output, require_success=False):
    output=Path(output); report=json.loads((output/'report.json').read_text())
    trajectory=np.load(output/'trajectory.npz'); visual=np.load(output/'visual_states.npz')
    ratio=report['physics_hz']//report['fps']
    sampled=trajectory['time_s'][::ratio]
    checks=dict(simulation_driven=report.get('simulation_driven') is True,
        no_state_overwrite=report.get('state_resets_after_initialization')==0,
        finite=all(np.isfinite(trajectory[k]).all() for k in trajectory.files if trajectory[k].dtype.kind in 'fi'),
        physical_timebase=len(sampled)==len(visual['time_s']) and np.allclose(sampled,visual['time_s']),
        poses_finite=bool(np.isfinite(visual['link_world']).all()),
        parameters_recorded=bool(report.get('physical_parameters') and report.get('physics_model',{}).get('fingerprint')))
    if report.get('mode')=='dynamic_expert':
        checks['autonomous_policy']=report.get('recording_consumed') is False and report.get('policy_kind')=='scene_state'
        checks['no_source_frames']=bool((trajectory['reference_frame']==-1).all())
    if report.get('mode')=='dynamic_replay':
        checks['observations_preserved']=(output/'observations.npz').is_file()
        if require_success:
            checks['replay_agreement']=report.get('replay_validation',{}).get('status')=='PASS'
    if report.get('task') in ('toolbox', 'computer_plug'):
        coordinate = trajectory['object_coordinate_m']
        speed = trajectory['object_speed_m_s']
        checks['bounded_robot_tracking'] = bool(np.max(trajectory['joint_tracking_error_rad']) <=
                                               report['config']['expert']['max_joint_error_rad'])
        if require_success:
            hz = report['physics_hz']
            count = max(1, round(hz * report['config']['expert']['success_hold_s']))
            tail = coordinate[-count:]
            checks['bilateral_contact_measured'] = bool(np.any(np.all(
                trajectory['finger_contact_force_n'] > .08, axis=1)))
            checks['released_and_retired'] = bool(len(coordinate) >= count and
                np.all(trajectory['phase'][-count:] == 'settle'))
            if report['task'] == 'toolbox':
                checks['measured_full_drawer_cycle'] = bool(abs(coordinate[0]) < .002 and
                    np.min(coordinate) <= -.07 and np.all(np.abs(tail) < .002))
            else:
                checks['measured_insertion'] = bool(coordinate[0] < -.03 and
                    np.all(np.abs(tail - .014) < .002) and
                    np.all(np.linalg.norm(trajectory['object_local_position_m'][-count:,:2], axis=1) < .002) and
                    np.all(trajectory['object_orientation_error_rad'][-count:] < .08))
            checks['settled_after_release'] = bool(np.all(np.abs(speed[-count:]) < .01))
    if require_success:
        checks['task_success']=report['status']=='SUCCESS' and all(report['checks'].values())
    if report.get('cameras'):
        from envs.peg_insertion.expert.videos import VIEWS, probe_video
        import zipfile
        frames=json.loads((output/'frames.json').read_text())
        manifest=json.loads((output/'videos/manifest.json').read_text())
        checks['complete_render']=report.get('render_complete') is True
        checks['video_timebase']=(len(frames)==len(sampled)==manifest['frame_count'])
        checks['camera_state_alignment']=len(frames)==len(sampled) and all(
            row['physics_row']==i*ratio and abs(row['time_s']-sampled[i])<1e-9
            for i,row in enumerate(frames))
        calibration=[json.loads(line) for line in (output/'calibration.jsonl').read_text().splitlines()]
        checks['camera_calibration']=len(calibration)==len(frames) and all(
            row['index']==i and abs(row['time_s']-frames[i]['time_s'])<1e-9
            and set(row['world_from_usd_camera'])=={'camera_l','camera_f','camera_r'}
            for i,row in enumerate(calibration))
        with zipfile.ZipFile(output/'depth.npz') as archive:
            expected={f'{name}_{i:06d}.npy' for name in ('camera_l','camera_f','camera_r') for i in range(len(frames))}
            checks['depth_complete']=set(archive.namelist())==expected and archive.testzip() is None
        for name,size in VIEWS.items():
            info=probe_video(output/'videos'/f'{name}.mp4')
            checks[name+'_video']=(int(info['nb_read_frames'])==len(sampled)
                and info['r_frame_rate']==f"{report['fps']}/1" and (info['width'],info['height'])==size)
    result=dict(status='PASS' if all(checks.values()) else 'FAIL',checks=checks,
                scope='Simulated trajectory integrity; independent real-world calibration is a separate requirement',
                real_world_validated=report.get('physics_model',{}).get('ready',False))
    (output/'validation.json').write_text(json.dumps(result,indent=2)+'\n')
    if not all(checks.values()): raise ValueError(f'Physical output validation failed: {checks}')
    return result
