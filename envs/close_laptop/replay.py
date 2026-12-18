"""Preserve source samples and export a separate contact-constrained replay."""
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator
from envs.common.recording import load_recording


def angles(cfg, count):
    knots = np.asarray(cfg['angle_keyframes'], float)
    if (knots.shape[1] != 2 or knots[0, 0] != 0 or knots[-1, 0] != count-1
            or np.any(np.diff(knots[:, 0]) <= 0) or np.any(np.diff(knots[:, 1]) > 0)
            or knots[:, 1].min() < 0 or knots[:, 1].max() > 135):
        raise ValueError('Invalid monotonically closing lid keyframes')
    return PchipInterpolator(knots[:, 0], knots[:, 1])(np.arange(count))


def export(output, cfg):
    from pxr import Usd, UsdGeom, Gf
    from .scene import build, LID
    from envs.common.recorded_motion import world_poses, author_frame
    from robots.split_aloha.attachments import CableBindings
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    source = (Path(cfg['_source_config']).parent / cfg['source']).resolve()
    rec, image_shapes = load_recording(source)
    n = len(rec['qpos']); fps = cfg['control_hz']; prior = angles(cfg, n)
    build(output / 'scene.usda', cfg)
    stage = build(output / 'replay.usda', cfg)
    paths, raw_poses = world_poses(stage, rec['qpos']); author_frame(stage, paths, raw_poses[0])
    from .contact import extract, reconstruct, save_geometry, audit
    components = extract(stage, paths)
    playback, lid, diagnostics = reconstruct(rec['qpos'], raw_poses, components, cfg)
    paths, poses = world_poses(stage, playback)
    contact_check = audit(components, poses, lid, cfg)
    (output/'contact_validation.json').write_text(json.dumps(contact_check, indent=2)+'\n')
    if contact_check['status'] != 'PASS':
        raise ValueError('Contact reconstruction failed finite-mesh validation')
    save_geometry(output, components)
    np.savez_compressed(output/'contact_reconstruction.npz', **diagnostics,
                        image_prior_lid_angle_deg=prior, original_link_world=raw_poses)
    for j, path in enumerate(paths):
        op = UsdGeom.Xformable(stage.GetPrimAtPath(path)).GetOrderedXformOps()[0]
        for i, pose in enumerate(poses[:, j]): op.Set(Gf.Matrix4d(pose.T.tolist()), i)
    attr = stage.GetPrimAtPath(LID).GetAttribute('xformOp:rotateX')
    for i, a in enumerate(lid): attr.Set(-float(a), i)
    stage.SetTimeCodesPerSecond(fps); stage.SetFramesPerSecond(fps)
    stage.SetStartTimeCode(0); stage.SetEndTimeCode(n-1)
    stage.SetInterpolationType(Usd.InterpolationTypeLinear)
    bindings = CableBindings(stage)
    for frame in sorted(set(range(0, n, 5)) | {n-1}):
        for path, pose in zip(paths, poses[frame]):
            UsdGeom.Xformable(stage.GetPrimAtPath(path)).GetOrderedXformOps()[0].Set(Gf.Matrix4d(pose.T.tolist()))
        bindings.update()
        for arm in bindings.arms:
            for curve in arm.arm.curves.values():
                for a in (curve.GetPointsAttr(), curve.GetExtentAttr()): a.Set(a.Get(), frame)
    for path, pose in zip(paths, poses[0]):
        UsdGeom.Xformable(stage.GetPrimAtPath(path)).GetOrderedXformOps()[0].Set(Gf.Matrix4d(pose.T.tolist()))
    bindings.update(); stage.GetRootLayer().Save()
    np.savez_compressed(output/'recording.npz', **rec, time_s=np.arange(n)/fps)
    np.savez_compressed(output/'visual_states.npz', link_paths=paths, link_world=poses,
                        source_frame=np.arange(n), playback_qpos=playback,
                        lid_angle_deg=lid, time_s=np.arange(n)/fps)
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    report = dict(task='close_laptop', episode=cfg['episode'], source=str(source), source_sha256=sha(source),
                  task_config_sha256=sha(cfg['_source_config']),
                  frames=n, fps=fps, duration_s=n/fps, image_shapes=image_shapes, config=cfg,
                  asset_provenance_sha256=sha(Path(cfg['task'])/'metadata/provenance.json'),
                  mode='Contact-constrained kinematic reconstruction; original arrays and timing retained separately',
                  max_joint_correction_rad=float(abs(playback-rec['qpos']).max()),
                  limitations=['No measured lid encoder or end-effector wrench.',
                               'Geometric contact constraints do not constitute dynamic force validation.'])
    (output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print('REPLAY_OK',cfg['episode'],n,flush=True)
    return report
