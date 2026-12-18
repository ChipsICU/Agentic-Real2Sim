"""Measured joint motion plus explicitly estimated microwave door animation."""
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator


from envs.common.recording import load_recording


def door_angles(cfg, count):
    knots = np.asarray(cfg['replay']['angle_keyframes'], dtype=float)
    if (knots.ndim != 2 or knots.shape[1] != 2 or len(knots) < 2
            or not np.isfinite(knots).all() or np.any(np.diff(knots[:, 0]) <= 0)
            or knots[0, 0] != 0 or knots[-1, 0] != count - 1
            or knots[0, 1] != cfg['door']['initial_deg']
            or np.any(knots[:, 1] < 0) or np.any(knots[:, 1] > cfg['door']['upper_deg'])
            or np.any(np.diff(knots[:, 1]) > 0)):
        raise ValueError('Door keyframes must cover the recording with monotonically closing, valid angles')
    return PchipInterpolator(knots[:, 0], knots[:, 1])(np.arange(count))


def playback_schedule(cfg, angles, fps):
    """Time-warp the measured motion and door together near hook engagement.

    Default playback preserves source samples and duration exactly. Optional
    slow_close presentation takes longer to show low-speed latch insertion.
    """
    if not cfg['replay'].get('slow_close', False):
        return np.arange(len(angles), dtype=float), np.asarray(angles).copy()
    from .mechanism import closing_speed, load_profile, entry_angle
    profile = load_profile(cfg)
    approach = math.degrees(entry_angle(profile)) + cfg['latch']['approach_blend_deg']
    times = np.zeros(len(angles))
    for i in range(1, len(angles)):
        dt = 1. / fps
        if (cfg['replay'].get('slow_close', False) and angles[i] < angles[i - 1]
                and angles[i] <= approach):
            speed = closing_speed(math.radians(min(angles[i], angles[i - 1])), profile)
            dt = max(dt, math.radians(angles[i - 1] - angles[i]) / speed)
        times[i] = times[i - 1] + dt
    frames = int(np.ceil(times[-1] * fps - 1e-8)) + 1
    source_frame = np.interp(np.arange(frames) / fps, times, np.arange(len(angles)))
    return source_frame, np.interp(source_frame, np.arange(len(angles)), angles)


def export(output, cfg, source=None):
    from pxr import Usd, UsdGeom, Gf
    from envs.common.recorded_motion import world_poses, author_frame
    from envs.common.scene import matrix, transform
    from envs.common.playback import disable_physics
    from robots.split_aloha.attachments import CableBindings
    from .scene import build, DOOR

    source = Path(source or Path(cfg['_source_config']).parent / cfg['replay']['source']).resolve()
    recorded, image_shapes = load_recording(source)
    source_count = len(recorded['qpos'])
    fps = float(cfg['replay']['fps'])
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError('Recording fps must be positive')
    source_angles = door_angles(cfg, source_count)
    source_frame, angles = playback_schedule(cfg, source_angles, fps)
    count = len(angles)
    playback_qpos = np.column_stack([np.interp(source_frame, np.arange(source_count), column)
                                     for column in recorded['qpos'].T])
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    stage = build(output / 'replay.usda', cfg)
    paths, poses = world_poses(stage, playback_qpos)
    author_frame(stage, paths, poses[0])
    for j, path in enumerate(paths):
        op = UsdGeom.Xformable(stage.GetPrimAtPath(path)).GetOrderedXformOps()[0]
        for i, pose in enumerate(poses[:, j]):
            op.Set(Gf.Matrix4d(pose.T.tolist()), i)
    door = stage.GetPrimAtPath(DOOR).GetAttribute('xformOp:rotateZ')
    for i, angle in enumerate(angles):
        door.Set(-float(angle), i)
    stage.SetTimeCodesPerSecond(fps)
    stage.SetFramesPerSecond(fps)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(count - 1)
    disable_physics(stage)
    # Same optical model as the shared front sensor; comparison camera remains
    # a separate prim so later visual alignment cannot change robot calibration.
    from robots.split_aloha.cameras import camera_path
    original = UsdGeom.Camera.Get(stage, camera_path(stage, 'camera_f'))
    camera = UsdGeom.Camera.Define(stage, '/World/RecordedCamera')
    transform(stage, str(camera.GetPath()), matrix(stage, str(original.GetPath())), reset=True)
    for name in ('focalLength', 'horizontalAperture', 'verticalAperture',
                 'horizontalApertureOffset', 'verticalApertureOffset', 'clippingRange'):
        camera.GetPrim().GetAttribute(name).Set(original.GetPrim().GetAttribute(name).Get())
    # Curves are sampled at 5-frame intervals for interactive timeline playback.
    bindings = CableBindings(stage)
    stage.SetInterpolationType(Usd.InterpolationTypeLinear)
    for frame in sorted(set(range(0, count, 5)) | {count - 1}):
        for path, pose in zip(paths, poses[frame]):
            UsdGeom.Xformable(stage.GetPrimAtPath(path)).GetOrderedXformOps()[0].Set(Gf.Matrix4d(pose.T.tolist()))
        bindings.update()
        for arm in bindings.arms:
            for curve in arm.arm.curves.values():
                for attr in (curve.GetPointsAttr(), curve.GetExtentAttr()):
                    attr.Set(attr.Get(), frame)
    # Default transforms must describe the initial frame as well as time sample 0.
    for path, pose in zip(paths, poses[0]):
        UsdGeom.Xformable(stage.GetPrimAtPath(path)).GetOrderedXformOps()[0].Set(Gf.Matrix4d(pose.T.tolist()))
    bindings.update()
    mode = ('time-warped recorded-arm replay; image-estimated door with slow latch insertion'
            if cfg['replay'].get('slow_close', False)
            else 'source-timed recorded-arm replay; image-estimated door')
    report = dict(task='close_microwave', mode=mode,
                  model_name=cfg['model_name'],
                  task_config_sha256=hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest(),
                  asset_provenance_sha256=hashlib.sha256((Path(cfg['task']) / 'metadata/provenance.json').read_bytes()).hexdigest(),
                  source=str(source), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  frames=count, source_frames=source_count, fps=fps, duration_s=count / fps, image_shapes=image_shapes,
                  time_warped=bool(cfg['replay'].get('slow_close', False)),
                  original_arrays_preserved=True, door_limits_deg=[0, cfg['door']['upper_deg']],
                  initial_door_angle_deg=float(angles[0]), final_door_angle_deg=float(angles[-1]),
                  angle_keyframes=cfg['replay']['angle_keyframes'],
                  door_provenance=cfg['replay']['angle_provenance'],
                  camera_provenance='Shared robot camera; not independently calibrated against this recording',
                  physics_enabled=False, config=cfg,
                  limitations=['Door angle is not in the HDF5.', 'No measured door force is inferred from effort.',
                               'Robot contact and closed-loop task success are not validated.',
                               'Third-view video has independent timing; no assumed synchronization.'])
    stage.GetRootLayer().customLayerData = {
        **stage.GetRootLayer().customLayerData, 'replayMode': report['mode'],
        'sourceSha256': report['source_sha256'], 'doorProvenance': report['door_provenance'],
    }
    stage.GetRootLayer().Save()
    np.savez_compressed(output / 'recording.npz', **recorded, time_s=np.arange(source_count) / fps,
                        door_angle_deg=source_angles)
    np.savez_compressed(output / 'visual_states.npz', link_paths=paths, link_world=poses,
                        source_frame=source_frame, playback_qpos=playback_qpos,
                        door_angle_deg=angles, time_s=np.arange(count) / fps)
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print('REPLAY_OK', output, count, 'frames', flush=True)
    return report
