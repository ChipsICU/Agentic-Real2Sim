"""Compare repeated RGB captures of one fixed integrated pose, without physics."""
import argparse
import json
from pathlib import Path


def measure(app, episode, output, frame, repeats):
    import numpy as np
    from PIL import Image, ImageDraw
    from pxr import Gf, UsdGeom
    import omni.usd
    import omni.replicator.core as rep
    from envs.common.playback import disable_physics
    from envs.common.rendering import configure_rendering, capture_state, rendering_info
    from envs.common.scene import matrix
    from robots.split_aloha.attachments import CableBindings

    report = json.loads((episode / 'report.json').read_text())
    states = np.load(episode / 'visual_states.npz')
    if not 0 <= frame < len(states['time_s']):
        raise ValueError('Frame outside recorded states')
    omni.usd.get_context().open_stage(str(episode / 'replay.usda'))
    stage = omni.usd.get_context().get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    disable_physics(stage)
    configure_rendering(report['config'].get('rendering', {}))
    paths = states['link_paths'].tolist()
    for path, pose in zip(paths, states['link_world'][frame]):
        xf = UsdGeom.Xformable(stage.GetPrimAtPath(path))
        xf.ClearXformOpOrder()
        xf.SetResetXformStack(True)
        xf.AddTransformOp(opSuffix='qualityCheck').Set(Gf.Matrix4d(pose.T.tolist()))
    CableBindings(stage).update()
    if report['task'] == 'peg_insertion':
        from envs.peg_insertion.power_cable import update
        update(stage)
    product = rep.create.render_product('/World/Overview', (960, 540))
    rgb = rep.AnnotatorRegistry.get_annotator('rgb')
    rgb.attach(product)
    output.mkdir(parents=True, exist_ok=True)
    captures = {}
    try:
        capture_state()  # Finish material loading before either measurement.
        for label, samples in [('low', 2), ('clear', rendering_info()['subframes'])]:
            frames = []
            for _ in range(repeats):
                capture_state(subframes=samples)
                frames.append(np.asarray(rgb.get_data())[..., :3].copy())
            captures[label] = np.stack(frames)
            Image.fromarray(frames[0]).save(output / (label + '.png'))
        capture_state(subframes=128)
        reference = np.asarray(rgb.get_data())[..., :3].copy()
        Image.fromarray(reference).save(output / 'reference.png')
        error = max(float(np.max(np.abs(matrix(stage, path) - pose)))
                    for path, pose in zip(paths, states['link_world'][frame]))
        if error > 1e-6:
            raise RuntimeError('Capture changed an integrated pose')
        metrics = {}
        for label, images in captures.items():
            values = images.astype(float)
            metrics[label] = dict(
                repeated_rgb_std=float(np.sqrt(np.var(values, axis=0, ddof=1).mean())),
                reference_rmse=float(np.sqrt(np.mean((values-reference.astype(float))**2))))
        metrics['noise_reduction_fraction'] = 1-metrics['clear']['repeated_rgb_std']/max(metrics['low']['repeated_rgb_std'], 1e-9)
        result = dict(episode=str(episode), frame=frame, repeats=repeats,
                      subframes=[2, rendering_info()['subframes']], metrics=metrics,
                      maximum_pose_error=error, rendering=rendering_info(),
                      method='Repeated fixed-pose RGB standard deviation; same lighting, exposure and samples per pixel; 128-subframe reference.')
        (output / 'report.json').write_text(json.dumps(result, indent=2)+'\n')
        sheet = Image.new('RGB', (1920, 580), '#222222')
        draw = ImageDraw.Draw(sheet)
        for x, label, caption in [(0, 'low', '2 subframes'), (960, 'clear', '32 subframes')]:
            sheet.paste(Image.fromarray(captures[label][0]), (x, 40))
            draw.text((x+15, 12), caption, fill='white')
        sheet.save(output / 'comparison.png')
        print(json.dumps(result), flush=True)
    finally:
        rgb.detach(product)
        product.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('episode', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--frame', required=True, type=int)
    parser.add_argument('--repeats', type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error('At least two repeats are required')
    from isaacsim import SimulationApp
    app = SimulationApp(dict(headless=True, multi_gpu=False, renderer='RayTracedLighting',
                             width=960, height=540, limit_cpu_threads=4,
                             extra_args=['--/app/asyncRendering=false']))
    try:
        measure(app, args.episode.resolve(), args.output.resolve(), args.frame, args.repeats)
    finally:
        app.close(exit_code=1 if __import__('sys').exc_info()[0] else 0)


if __name__ == '__main__':
    main()
