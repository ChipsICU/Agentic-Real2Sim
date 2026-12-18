"""Render the demonstration with task-configured timing and supersampling."""
import json
import subprocess
from pathlib import Path
import numpy as np


def render(output, app, frames=None, stride=1, subframes=None):
    import h5py
    import cv2
    import omni.usd
    import omni.replicator.core as rep
    from pxr import UsdGeom, Gf
    from envs.common.rendering import configure_rendering, capture_state, rendering_info
    from envs.common.playback import disable_physics
    from robots.split_aloha.attachments import CableBindings
    from robots.split_aloha.cameras import camera_path
    from .scene import DOOR

    output = Path(output).resolve()
    report = json.loads((output / 'report.json').read_text())
    visual = np.load(output / 'visual_states.npz')
    quality = report['config']['export_quality']
    supersample = quality['supersample']
    indices = frames if frames is not None else list(range(0, report['frames'], stride))
    if not indices or min(indices) < 0 or max(indices) >= report['frames']:
        raise ValueError('Frame indices outside recording')
    omni.usd.get_context().open_stage(str(output / 'replay.usda'))
    stage = omni.usd.get_context().get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    disable_physics(stage)
    rendering_settings = configure_rendering(report['config']['rendering'], subframes=subframes)
    subframes = rendering_info()['subframes']
    paths = visual['link_paths'].tolist()
    ops = []
    for path in paths:
        xf = UsdGeom.Xformable(stage.GetPrimAtPath(path))
        xf.ClearXformOpOrder()
        xf.SetResetXformStack(True)
        ops.append(xf.AddTransformOp(opSuffix='render'))
    door = stage.GetPrimAtPath(DOOR).GetAttribute('xformOp:rotateZ')
    bindings = CableBindings(stage)
    captures = []
    render_sizes = []
    output_sizes = [(640, 480), (1280, 720), (640, 480)]
    camera_paths = ['/World/RecordedCamera', '/World/Overview', camera_path(stage, 'camera_l')]
    for path, size in zip(camera_paths, output_sizes):
        render_size = tuple(round(v * supersample) for v in size)
        render_sizes.append(render_size)
        product = rep.create.render_product(path, render_size)
        rgb = rep.AnnotatorRegistry.get_annotator('rgb')
        rgb.attach(product)
        captures.append((rgb, product))
    for _ in range(8):
        app.update()
    writers = []
    completed = False
    (output / 'preview').mkdir(exist_ok=True)
    try:
        if frames is None:
            for name, size in [('comparison', '1280x520'), ('third_person', '1280x720'),
                               ('left_comparison', '1280x520')]:
                writers.append(subprocess.Popen(['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo',
                    '-pix_fmt', 'rgb24', '-s', size, '-r', str(report['fps'] / stride), '-i', '-',
                    '-an', '-c:v', 'libx264', '-preset', 'fast', '-crf', str(quality['crf']), '-pix_fmt', 'yuv420p',
                    str(output / (name + '.partial.mp4'))], stdin=subprocess.PIPE))
        with h5py.File(report['source'], 'r') as source:
            for j, frame in enumerate(indices):
                # Clear source time samples in this session before setting defaults.
                for op, pose in zip(ops, visual['link_world'][frame]):
                    op.Set(Gf.Matrix4d(pose.T.tolist()))
                angle = float(visual['door_angle_deg'][frame])
                if not report.get('simulation_driven'):
                    door.Set(-angle, 0)
                    door.Set(-angle)
                bindings.update()
                capture_state()
                images = []
                for (rgb, _), render_size, size in zip(captures, render_sizes, output_sizes):
                    raw = np.asarray(rgb.get_data())
                    if raw.shape[:2] != (render_size[1], render_size[0]):
                        raise RuntimeError('Missing full-resolution RGB')
                    images.append(cv2.resize(raw[..., :3], size, interpolation=cv2.INTER_AREA))
                if images[0].shape != (480, 640, 3) or images[1].shape != (720, 1280, 3):
                    raise RuntimeError('Missing RGB output')
                source_index = int(round(visual['source_frame'][frame]))
                real = source['observations/images/cam_high'][source_index]
                panel = np.full((40, 1280, 3), 24, dtype=np.uint8)
                timing = ('retimed demo; slow latch insertion' if report['time_warped']
                          else f"source timing; {report['fps']:g} Hz")
                label = (f"t={frame / report['fps']:.2f}s | door={angle:.1f} deg "
                         f"| {timing}; {'dynamic replay' if report.get('simulation_driven') else 'kinematic reference'}")
                cv2.putText(panel, label, (12, 26), 0, .53, (240, 240, 240), 1, cv2.LINE_AA)
                comparison = np.concatenate([np.concatenate([real, images[0]], axis=1), panel])
                third = images[1]
                left_panel = panel.copy()
                left_panel[:] = 24
                cv2.putText(left_panel, 'LEFT wrist: REAL | SIM  ' + label, (12, 26),
                            0, .48, (240, 240, 240), 1, cv2.LINE_AA)
                left = np.concatenate([np.concatenate([
                    source['observations/images/cam_left_wrist'][source_index], images[2]], axis=1), left_panel])
                if writers:
                    writers[0].stdin.write(comparison.tobytes())
                    writers[1].stdin.write(third.tobytes())
                    writers[2].stdin.write(left.tobytes())
                if frames is not None or frame in (0, 160, 180, 240, 350, 410, 599, 797):
                    cv2.imwrite(str(output / f'preview/comparison_{frame:04d}.jpg'), cv2.cvtColor(comparison, cv2.COLOR_RGB2BGR))
                    cv2.imwrite(str(output / f'preview/third_{frame:04d}.jpg'), cv2.cvtColor(third, cv2.COLOR_RGB2BGR))
                    cv2.imwrite(str(output / f'preview/left_{frame:04d}.jpg'), cv2.cvtColor(left, cv2.COLOR_RGB2BGR))
                if j % 50 == 0:
                    print(f'RENDER {j}/{len(indices)}', flush=True)
        completed = True
    finally:
        codes = []
        for writer in writers:
            writer.stdin.close()
            codes.append(writer.wait())
        for rgb, product in captures:
            rgb.detach(product)
            product.destroy()
    if any(codes):
        raise RuntimeError('Video encoding failed')
    if completed and writers:
        for name in ('comparison', 'third_person', 'left_comparison'):
            (output / (name + '.partial.mp4')).replace(output / (name + '.mp4'))
    (output / ('preview_report.json' if frames is not None else 'render_report.json')).write_text(
        json.dumps(dict(frames=indices, fps=report['fps'] / stride, subframes=subframes,
                        supersample=supersample, render_sizes=render_sizes, crf=quality['crf'],
                        camera_paths=camera_paths,
                        third_person_caption=False,
                        rendering_settings=rendering_settings,
                        front_camera=report['config']['front_camera'],
                        model_name=report['model_name'],
                        asset_provenance_sha256=report['asset_provenance_sha256'],
                        task_config_sha256=report['task_config_sha256'],
                        mode=report['mode']), indent=2) + '\n')
