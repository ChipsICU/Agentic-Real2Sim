"""Build, inspect and replay the static company environment under Isaac Sim."""
import argparse
from pathlib import Path
import sys


def render(app, args):
    import numpy as np
    from PIL import Image
    import omni.usd
    import omni.replicator.core as rep
    from pxr import UsdGeom
    from envs.company.scene import RIG, META, MODEL

    args.output.mkdir(parents=True, exist_ok=True)
    context = omni.usd.get_context()
    if not context.open_stage(str(MODEL / 'replay.usdc')):
        raise RuntimeError('Cannot open company replay')
    stage = context.get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    times = np.loadtxt(META / 'trajectory_optimized.tum')[:, 0]
    rig = UsdGeom.Xformable(stage.GetPrimAtPath('/World/Lidar'))
    ops = rig.GetOrderedXformOps()
    frames = [(times[i] - times[0]) * stage.GetTimeCodesPerSecond()
              for i in range(len(times))]
    # Sample the authored timeline before setting session-only overrides.
    samples = [[op.Get(t) for op in ops] for t in frames]
    captures = {}
    for key, spec in RIG.items():
        product = rep.create.render_product('/World/Lidar/' + key, (spec['width'], spec['height']))
        rgb = rep.AnnotatorRegistry.get_annotator('rgb')
        rgb.attach(product)
        captures[key] = (product, rgb)
        (args.output / key).mkdir(exist_ok=True)
    for _ in range(10):
        app.update()
    for n, i in enumerate(args.indices or range(0, len(times), args.stride)):
        for op, value in zip(ops, samples[i]):
            op.Set(value)
        rep.orchestrator.step(rt_subframes=12 if n == 0 else args.subframes, delta_time=0.)
        for key, (_, ann) in captures.items():
            frame = np.asarray(ann.get_data())[:, :, :3]
            Image.fromarray(frame).save(args.output / key / f'{i:05}.jpg', quality=95)
        if n % 100 == 0 or args.indices:
            print('RENDER', i, round(float(frame.mean()), 2), flush=True)
    for product, ann in captures.values():
        ann.detach(product)
        product.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['build', 'render', 'check'])
    parser.add_argument('--output', type=Path, default=Path('data/validation/company/sim'))
    parser.add_argument('--indices', nargs='+', type=int)
    parser.add_argument('--stride', type=int, default=1)
    parser.add_argument('--subframes', type=int, default=2)
    args = parser.parse_args()
    from isaacsim import SimulationApp
    app = SimulationApp({'headless': True, 'multi_gpu': False, 'renderer': 'RayTracedLighting',
                         'extra_args': ['--/app/asyncRendering=false']})
    try:
        if args.command == 'build':
            from envs.company.scene import build
            build()
        elif args.command == 'render':
            render(app, args)
        else:
            from envs.company.check import check
            check()
        print('COMPANY_OK', args.command, flush=True)
    finally:
        app.close(exit_code=int(sys.exc_info()[0] is not None))


if __name__ == '__main__':
    main()
