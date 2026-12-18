"""Open or render the elevator lobby with Isaac Sim 6.2."""
import argparse
import json
from pathlib import Path
import sys

from envs.elevator_lobby.scene import MODEL, ROOT, VARIANTS, build


def main():
    cameras = tuple(json.loads((MODEL / "placement.json").read_text())["cameras"])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('variant', choices=VARIANTS)
    parser.add_argument('--rebuild', action='store_true', help='Rebuild USD layers from local scene data')
    parser.add_argument('--view', action='store_true', help='Open the interactive viewport')
    parser.add_argument('--all-views', action='store_true', help='Render all camera views')
    parser.add_argument('--camera', choices=cameras, default='wide')
    parser.add_argument('--output', type=Path, default=ROOT / 'data/validation/elevator_lobby')
    args = parser.parse_args()
    from isaacsim import SimulationApp
    app = SimulationApp({'headless': not args.view, 'renderer': 'PathTracing', 'multi_gpu': False,
                         'width': 1280, 'height': 800, 'extra_args': ['--/app/asyncRendering=false']})
    try:
        import omni.usd
        import omni.kit.app
        import carb
        import numpy as np
        from PIL import Image
        from pxr import UsdUtils, UsdPhysics
        import omni.replicator.core as rep

        omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate(
            'omni.usd.schema.usd_particle_field', True)
        scene = MODEL / (args.variant + '.usda')
        if args.rebuild or not scene.exists():
            build(args.variant)
        _, _, missing = UsdUtils.ComputeAllDependencies(str(scene))
        if missing:
            raise RuntimeError(f'Missing USD assets: {missing}')
        if not omni.usd.get_context().open_stage(str(scene)):
            raise RuntimeError(f'Cannot open {scene}')
        stage = omni.usd.get_context().get_stage()
        count = sum(p.HasAPI(UsdPhysics.CollisionAPI) for p in stage.Traverse())
        splats = sum(len(p.GetAttribute('positions').Get()) for p in stage.Traverse()
                     if p.GetTypeName() == 'ParticleField3DGaussianSplat')
        print('LOADED', scene, count, 'colliders,', splats, 'Gaussians', flush=True)
        if count != (1 if args.variant == 'gaussian' else 33) or splats != (1915503 if args.variant == 'gaussian' else 0):
            raise RuntimeError('Unexpected lobby geometry')
        for path in ('/World/white_desk', '/World/factory_rack'):
            if stage.GetPrimAtPath(path):
                raise RuntimeError(f'Unexpected synthetic object {path}')
        if args.variant == 'agent':
            for idx in (1, 2):
                body = stage.GetPrimAtPath(f'/World/Hall/Bin_{idx}/Body')
                if not body or not body.HasAPI(UsdPhysics.CollisionAPI):
                    raise RuntimeError(f'Missing bin {idx}')
        camera = '/World/Cameras/' + args.camera
        if args.view:
            from omni.kit.viewport.utility import get_active_viewport
            get_active_viewport().camera_path = camera
            while app.is_running():
                app.update()
            return
        output = args.output / args.variant
        output.mkdir(parents=True, exist_ok=True)
        for view in (cameras if args.all_views else (args.camera,)):
            product = rep.create.render_product('/World/Cameras/' + view, (1280, 800))
            ann = rep.AnnotatorRegistry.get_annotator('rgb')
            ann.attach(product)
            carb.settings.get_settings().set('/rtx/pathtracing/spp', 8)
            for _ in range(6):
                app.update()
            rep.orchestrator.step(rt_subframes=8, delta_time=0.)
            rgb = np.asarray(ann.get_data())[:, :, :3]
            print("FRAME", rgb.shape, rgb.mean(), rgb.std(), flush=True)
            if rgb.shape != (800, 1280, 3) or rgb.std() < 3:
                raise RuntimeError('Empty camera image')
            target = output / (view + '.png')
            Image.fromarray(rgb).save(target)
            print('SAVED', target, flush=True)
            ann.detach(product)
            product.destroy()
    except BaseException:
        import traceback
        traceback.print_exc()
        raise
    finally:
        app.close(exit_code=int(sys.exc_info()[0] is not None))


if __name__ == '__main__':
    main()
