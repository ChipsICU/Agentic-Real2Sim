"""Validate exported scene, original recording fidelity and completed videos."""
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
    from pxr import Usd, UsdPhysics
    from .replay import load_recording, door_angles, playback_schedule
    from .mechanism import load_profile, entry_angle
    from .scene import MICROWAVE, DOOR, JOINT
    output = Path(output)
    report = json.loads((output / 'report.json').read_text())
    data = np.load(output / 'recording.npz')
    visual = np.load(output / 'visual_states.npz')
    original, _ = load_recording(report['source'])
    stage = Usd.Stage.Open(str(output / 'replay.usda'))
    from .config import asset_dir
    cfg = report['config']
    payload = asset_dir(cfg)
    provenance_path = Path(cfg['task']) / 'metadata/provenance.json'
    provenance = json.loads(provenance_path.read_text())
    geometry = json.loads((payload / 'metadata/model_info.json').read_text())
    joint = UsdPhysics.RevoluteJoint.Get(stage, JOINT)
    door = stage.GetPrimAtPath(DOOR).GetAttribute('xformOp:rotateZ')
    angles = np.asarray([door.Get(i) for i in range(report['frames'])])
    checks = {
        'model_name_matches': report['model_name'] == cfg['model_name'] == provenance['asset_id']
            == stage.GetRootLayer().customLayerData['modelName'],
        'asset_provenance_preserved': hashlib.sha256(provenance_path.read_bytes()).hexdigest() == report['asset_provenance_sha256'],
        'asset_integrity': all(hashlib.sha256((payload / name).read_bytes()).hexdigest() == digest
                                         for name, digest in provenance['files_sha256'].items()),
        'scene_references_selected_model': str(payload / 'model/scene.usda') in
            [layer.realPath for layer in stage.GetUsedLayers()],
        'source_sha256_preserved': hashlib.sha256(Path(report['source']).read_bytes()).hexdigest() == report['source_sha256'],
        'recorded_arrays_preserved': all(np.array_equal(data[k], v) and data[k].dtype == v.dtype for k, v in original.items()),
        'source_composition_valid': not stage.GetCompositionErrors(),
        'no_peg_task': not bool(stage.GetPrimAtPath('/World/Task/Plug')),
        'only_task_physics_scene_disabled': not stage.GetPrimAtPath(MICROWAVE + '/Physics').IsActive(),
        'limit_105_deg': joint.GetLowerLimitAttr().Get() == 0 and joint.GetUpperLimitAttr().Get() == 105,
        'initial_90_deg': door.Get(0) == -90,
        'final_closed': abs(door.Get(report['frames'] - 1)) < 1e-6,
        'door_samples_match_export': bool(np.allclose(-angles, visual['door_angle_deg'], atol=1e-5)),
        'door_samples_within_limit': bool(np.all((angles >= -105) & (angles <= 0))),
        'replay_physics_disabled': all(not UsdPhysics.RigidBodyAPI(p).GetRigidBodyEnabledAttr().Get()
                                      for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)),
    }
    for name in ('scene.usda', 'physics/physics.usda'):
        path = output / name
        if path.exists():
            saved_stage = Usd.Stage.Open(str(path))
            key = name.replace('/', '_').replace('.', '_')
            checks[key + '_model_resolves'] = bool(saved_stage) and (
                not saved_stage.GetCompositionErrors()
                and str(payload / 'model/scene.usda') in
                [layer.realPath for layer in saved_stage.GetUsedLayers()])
    source_angles = door_angles(cfg, len(original['qpos']))
    source_frame, playback_angles = playback_schedule(cfg, source_angles, report['fps'])
    checks['source_angle_estimates_preserved'] = bool(np.allclose(data['door_angle_deg'], source_angles))
    checks['playback_time_map_preserved'] = bool(np.allclose(source_frame, visual['source_frame']))
    checks['playback_angles_preserved'] = bool(np.allclose(playback_angles, visual['door_angle_deg']))
    playback_qpos = np.column_stack([np.interp(source_frame, np.arange(len(original['qpos'])), column)
                                    for column in original['qpos'].T])
    checks['retimed_joints_match_source_interpolation'] = bool(np.allclose(playback_qpos, visual['playback_qpos']))
    profile = load_profile(cfg)
    entry_deg = np.degrees(entry_angle(profile))
    insertion = (playback_angles[:-1] <= entry_deg) & (playback_angles[:-1] > .1)
    edge_speed = np.abs(np.diff(np.radians(playback_angles))) * report['fps'] * profile['door']['lever_arm_m']
    if cfg['replay'].get('slow_close', False):
        checks['slow_insertion_edge_speed'] = bool(insertion.any() and
            np.max(edge_speed[insertion]) <= cfg['latch']['closing_edge_speed_m_s'] * 1.02)
    else:
        checks['source_timing_preserved'] = (
            report['frames'] == len(original['qpos']) and report['fps'] == 30
            and report['duration_s'] == len(original['qpos']) / 30
            and np.array_equal(visual['source_frame'], np.arange(len(original['qpos'])))
            and np.array_equal(visual['time_s'], np.arange(len(original['qpos'])) / 30)
            and np.array_equal(visual['playback_qpos'], original['qpos']))
    from envs.common.recorded_motion import world_poses
    paths, expected = world_poses(stage, playback_qpos)
    checks['retimed_forward_kinematics_preserved'] = (
        paths == visual['link_paths'].tolist() and bool(np.allclose(expected, visual['link_world'], atol=1e-10)))
    # Check authored timeline matrices as well as the intermediate NPZ.
    from pxr import UsdGeom
    from scipy.spatial.transform import Rotation
    from robots.split_aloha.cameras import rig_paths, camera_path
    from envs.common.scene import matrix
    mount = rig_paths(stage)['camera_f'] + '/Adjust'
    local_camera = np.asarray(UsdGeom.Xformable(stage.GetPrimAtPath(mount)).GetLocalTransformation()).T
    expected_rotation = Rotation.from_euler('xyz', cfg['front_camera']['rpy_deg'], degrees=True).as_matrix()
    checks['front_camera_rotation_matches_config'] = bool(np.allclose(local_camera[:3, :3], expected_rotation, atol=1e-9))
    checks['comparison_camera_matches_front_sensor'] = bool(np.allclose(
        matrix(stage, '/World/RecordedCamera'), matrix(stage, camera_path(stage, 'camera_f')), atol=1e-9))
    if 'world_from_usd_camera' in cfg['overview']:
        checks['overview_matches_reference_view'] = bool(np.allclose(
            matrix(stage, '/World/Overview'), np.asarray(cfg['overview']['world_from_usd_camera']).T,
            atol=1e-9))
    if 'third_view_comparison' in cfg:
        ref = cfg['third_view_comparison']
        reference_times = (visual['source_frame'] + ref['offset_frames']) / ref['fps']
        start, end = ref['focus_real_interval_s']
        focus = (reference_times >= start) & (reference_times < end)
        checks['reference_interval_retains_visible_door_gap'] = bool(
            focus.any() and np.all(visual['door_angle_deg'][focus] > 0)
            # The reference strip is narrow; the previous 4-5 degree hold was too wide.
            and np.all(visual['door_angle_deg'][focus] <= 2.5))
    maximum_error = 0.
    for j, path in enumerate(paths):
        xf = UsdGeom.Xformable(stage.GetPrimAtPath(path))
        for frame in (0, 160, 180, 210, report['frames'] - 1):
            authored = np.asarray(xf.ComputeLocalToWorldTransform(frame)).T
            maximum_error = max(maximum_error, float(np.max(np.abs(authored - expected[frame, j]))))
    checks['usd_timeline_preserves_recorded_poses'] = maximum_error < 1e-9
    reference = json.loads((Path(cfg['task']) / 'metadata/camera_alignment.json').read_text())
    wrist_fit = reference.get('wrist_alignment')
    if wrist_fit:
        from robots.split_aloha.cameras import read_intrinsics
        wrist_path = camera_path(stage, 'camera_l')
        fx, fy, cx, cy = read_intrinsics(UsdGeom.Camera.Get(stage, wrist_path))
        residuals = []
        for frame, points in wrist_fit['correspondences'].items():
            world = np.asarray(points['world_points'])
            pose = np.asarray(UsdGeom.XformCache(int(frame)).GetLocalToWorldTransform(
                stage.GetPrimAtPath(wrist_path))).T
            camera = (world - pose[:3, 3]) @ pose[:3, :3] * [1, -1, -1]
            pixels = camera[:, :2] / camera[:, 2, None] * [fx, fy] + [cx, cy]
            residuals.extend((pixels - points['image_points']).ravel())
        wrist_rms = float(np.sqrt(np.mean(np.square(residuals))))
        checks['left_reference_panel_alignment'] = wrist_rms < 6.
        checks['left_camera_intrinsics_preserved'] = bool(np.allclose(
            [fx, fy, cx, cy], [486.9743, 486.9743, 321.1683, 217.022], atol=1e-4))
        checks['left_mount_rotation_preserved'] = bool(np.allclose(
            np.asarray(UsdGeom.Xformable(stage.GetPrimAtPath(rig_paths(stage)['camera_l'] + '/Adjust'))
                       .GetLocalTransformation())[:3, :3], np.eye(3), atol=1e-8))
    panel = stage.GetPrimAtPath(DOOR + '/Collision_panel')
    scale = panel.GetAttribute('xformOp:scale').Get()
    checks['door_collision_matches_model_dimensions'] = bool(np.allclose(
        [scale[0], scale[1]], [geometry['door_slab']['width_m'], geometry['door_slab']['thickness_m']], atol=1e-8))
    checks['hook_collision_proxies_present'] = all(stage.GetPrimAtPath(DOOR + '/Collision_door_latch_' + str(i))
                                                  for i in (0, 1))
    material = stage.GetPrimAtPath(MICROWAVE + '/Materials/TaskWindowCoating/Surface')
    checks['window_reflection_material_present'] = bool(material) and np.allclose(
        material.GetAttribute('inputs:specularColor').Get(), [cfg['appearance']['window_specular']] * 3)
    checks['front_coating_not_buried'] = all(
        stage.GetPrimAtPath(DOOR + '/door_gloss_' + side).GetAttribute('xformOp:translate:surfaceCoating').Get()[1] < -.0003
        for side in ('top', 'bottom', 'left', 'right'))
    # Check the closed appliance footprint in table coordinates. The opened
    # door may extend over an edge; the fixed appliance body must be supported.
    from envs.common.scene import matrix
    table_from_appliance = np.linalg.inv(matrix(stage, '/World/Objects/Table')) @ matrix(stage, MICROWAVE)
    corners = np.asarray([[x, y, 0, 1] for x in (-.215, .215) for y in (-.1475, .1475)])
    supported = (table_from_appliance @ corners.T).T
    support_margin = float(np.min(np.asarray([.5, .3]) - np.abs(supported[:, :2])))
    checks['appliance_footprint_supported_by_table'] = support_margin >= 0
    videos = {}
    for name in ('comparison', 'third_person', 'left_comparison'):
        path = output / (name + '.mp4')
        if not path.exists():
            continue
        stream = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
            '-show_entries', 'stream=nb_frames,duration,width,height,avg_frame_rate', '-of', 'json', str(path)], text=True))['streams'][0]
        rendered = json.loads((output / 'render_report.json').read_text())
        checks[name + '_uses_selected_model'] = (rendered.get('model_name') == report['model_name']
            and rendered.get('asset_provenance_sha256') == report['asset_provenance_sha256']
            and rendered.get('task_config_sha256') == report['task_config_sha256'])
        quality = cfg['export_quality']
        expected_sizes = [[round(v * quality['supersample']) for v in size]
                          for size in ((640, 480), (1280, 720), (640, 480))]
        checks[name + '_render_quality_matches_config'] = (
            rendered.get('supersample') == quality['supersample']
            and rendered.get('render_sizes') == expected_sizes
            and rendered.get('crf') == quality['crf']
            and rendered.get('subframes') == cfg['rendering']['subframes']
            and rendered.get('front_camera') == cfg['front_camera'])
        checks[name + '_frames'] = int(stream['nb_frames']) == len(rendered['frames'])
        if name == 'third_person':
            checks['third_person_without_caption_bar'] = (
                stream['width'] == 1280 and stream['height'] == 720
                and rendered.get('third_person_caption') is False)
        checks[name + '_duration'] = abs(float(stream['duration']) - len(rendered['frames']) / rendered['fps']) < .04
        if not cfg['replay'].get('slow_close', False):
            checks[name + '_source_timing'] = (
                rendered['frames'] == list(range(len(original['qpos'])))
                and rendered['fps'] == 30 and stream['avg_frame_rate'] == '30/1'
                and int(stream['nb_frames']) == len(original['qpos'])
                and abs(float(stream['duration']) - len(original['qpos']) / 30) < .001)
        decoded = subprocess.run(['ffmpeg', '-v', 'error', '-xerror', '-i', str(path), '-f', 'null', '-'],
                                 capture_output=True, text=True)
        checks[name + '_fully_decodes'] = decoded.returncode == 0
        videos[name] = stream
    result = dict(status='PASS' if all(checks.values()) else 'FAIL', checks=checks, videos=videos,
                  model_name=cfg['model_name'],
                  source_frames=len(original['qpos']), playback_frames=report['frames'],
                  maximum_usd_pose_error=maximum_error,
                  left_panel_reprojection_rms_px=wrist_rms if wrist_fit else None,
                  table_support_margin_m=support_margin,
                  scope='Exported kinematic replay and source fidelity; physics fixture has a separate report')
    (output / 'validation.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)
    if result['status'] != 'PASS':
        raise RuntimeError('Replay validation failed')
