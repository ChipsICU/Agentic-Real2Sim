"""Inspect the entrance from the phone viewpoints and render the sliding door take."""

import argparse
import sys
from pathlib import Path


def run(app, output, movie):
    import numpy as np
    import omni.replicator.core as rep
    import omni.usd
    from PIL import Image
    from pxr import Gf, UsdGeom

    from envs.company.scene import MODEL

    context = omni.usd.get_context()
    if not context.open_stage(str(MODEL / 'entry.usda')):
        raise RuntimeError('entry.usda')
    stage = context.get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    camera = '/World/Building/Entry/Walk'
    cam = UsdGeom.Camera.Get(stage, camera)
    op = cam.GetOrderedXformOps()[0]
    product = rep.create.render_product(camera, (960, 540))
    ann = rep.AnnotatorRegistry.get_annotator('rgb')
    ann.attach(product)
    output.mkdir(exist_ok=True, parents=True)
    nodes = [
        UsdGeom.Xformable(
            stage.GetPrimAtPath(f'/World/Building/Entry/Portal/Leaf{i}')
        ).GetOrderedXformOps()[0]
        for i in [1, 2]
    ]
    data = [(op.Get(t), cam.GetFocalLengthAttr().Get(t), [n.Get(t) for n in nodes]) for t in range(361)]
    for i in range(12):
        app.update()
    for name, eye, target, f in [
        ('1_228', (1.246, 9.93, 1.487), (1.235, 4.0, 1.025), 24.6),
        ('1_574', (1.131, 9.144, 1.387), (1.134, 4.0, 0.104), 24.0),
        ('1_920', (1.867, 7.24, 1.465), (1.985, 3.12, 1.457), 23.5),
        ('1_1148', (0.707, 6.09, 1.548), (0.33, 3.12, 1.57), 23.8),
        ('0_306', (1.202, 5.785, 1.354), (-0.211, 8.613, 0.896), 24.0),
        ('0_184', (1.75, 5.948, 1.35), (0.363, 8.08, 1.12), 23.5),
        ('1_0', (1.68, 8.51, 1.62), (2.68, 7.89, 1.747), 24.0),
        ('1_456', (0.58, 8.54, 1.86), (-0.39, 7.98, 1.76), 23.0),
        ('both_walls', (1.121, 9.66, 1.62), (1.16, 7.607, 1.48), 11.6),
    ]:
        op.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d.ZAxis()).GetInverse())
        cam.GetFocalLengthAttr().Set(f)
        rep.orchestrator.step(rt_subframes=14, delta_time=0.0)
        Image.fromarray(np.asarray(ann.get_data())[:, :, :3]).save(output / (name + '.png'))
    if movie:
        for t, (pose, f, positions) in enumerate(data):
            op.Set(pose)
            cam.GetFocalLengthAttr().Set(f)
            for n, p in zip(nodes, positions):
                n.Set(p)
            rep.orchestrator.step(rt_subframes=12 if t == 0 else 4, delta_time=0.0)
            Image.fromarray(np.asarray(ann.get_data())[:, :, :3]).save(
                output / f'walk{t:04}.jpg', quality=96
            )
    ann.detach(product)
    product.destroy()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=Path('data/validation/company/entrance'))
    parser.add_argument('--movie', action='store_true')
    args = parser.parse_args()
    from isaacsim import SimulationApp

    app = SimulationApp(
        {
            'headless': True,
            'multi_gpu': False,
            'renderer': 'RayTracedLighting',
            'extra_args': ['--/app/asyncRendering=false'],
        }
    )
    try:
        run(app, args.output, args.movie)
    finally:
        app.close(exit_code=int(sys.exc_info()[0] is not None))
