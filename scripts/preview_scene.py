"""Render the composed room without advancing physics or collecting an episode."""
import argparse
import json
from pathlib import Path
from envs.peg_insertion.paths import ENVIRONMENTS, CONFIG, PACKAGE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=CONFIG)
    parser.add_argument('--company', action='store_true', help='Preview peg insertion in the full company')
    parser.add_argument('--output', type=Path, default=None)
    parser.add_argument('--views', nargs='+', help='Capture only these named views')
    parser.add_argument('--path-tracing', action='store_true', help='Use conveyor-style path traced stills')
    args = parser.parse_args()
    from envs.common.config import load_task_config
    cfg = load_task_config(args.config)
    output = (args.output or PACKAGE / 'data/validation/previews' / cfg.get('task_name', 'peg_insertion')).resolve()
    if not output.is_relative_to(PACKAGE):
        parser.error('Output must be inside the repository')
    output.mkdir(parents=True, exist_ok=True)
    from isaacsim import SimulationApp
    app = SimulationApp({'headless': True, 'renderer': 'PathTracing' if args.path_tracing else cfg.get('rendering', {}).get('renderer', 'RayTracedLighting'), 'multi_gpu': False,
                         'width': 1280, 'height': 720,
                         'extra_args': ['--/app/asyncRendering=false']})
    try:
        import numpy as np
        from PIL import Image
        from pxr import UsdGeom, UsdPhysics, Gf
        import omni.usd
        import omni.replicator.core as rep
        from robots.split_aloha.cameras import camera_path
        from robots.split_aloha.attachments import CableBindings
        from envs.common.rendering import configure_rendering, capture_state
        from envs.common.config import load_task_config
        cfg = load_task_config(args.config)
        layout = dict(cfg['layout'])
        if args.company:
            if args.config.resolve() != CONFIG.resolve():
                parser.error('For other tasks set environment.room in the task config')
            layout.update(company=True, reference_room=True)
        if cfg.get('task_name') in ('toolbox', 'computer', 'computer_plug'):
            from envs.common.object_scene import load_config, build, validate
            cfg = load_config(args.config)
            stage = build(output / 'scene.usda', cfg)
            report = validate(stage, cfg)
            (output / 'validation.json').write_text(json.dumps(report, indent=2) + '\n')
            (output / 'scene_config.json').write_text(args.config.read_text())
        elif cfg.get('task_name') == 'close_microwave':
            from envs.close_microwave.config import load_config
            from envs.close_microwave.scene import build
            cfg = load_config(args.config)
            build(output / 'scene.usda', cfg)
        elif cfg.get('task_name') == 'laptop':
            from envs.laptop.scene import build, validate
            stage = build(output / 'scene.usda', cfg)
            report = validate(stage, cfg)
            (output / 'validation.json').write_text(json.dumps(report, indent=2) + '\n')
            (output / 'scene_config.json').write_text(args.config.read_text())
        else:
            from envs.peg_insertion.scene import build
            build(output / 'scene.usda', CONFIG.parent / cfg['table'], CONFIG.parent / cfg['task'], cfg['overview'], layout)
        omni.usd.get_context().open_stage(str(output / 'scene.usda'))
        stage = omni.usd.get_context().get_stage()
        stage.SetEditTarget(stage.GetSessionLayer())
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Set(False)
        bindings = CableBindings(stage)
        bindings.update()
        cameras = {'overview': '/World/Overview'}
        cameras.update({n: camera_path(stage, n) for n in ['camera_f', 'camera_l', 'camera_r']})
        # Inspection views include the user's two priority surfaces and lights.
        views = {
            'room': ((2.8, -3.1, 2.0), (0, 1.2, 1.2), 22),
            'front_wall': ((0, .25, 1.55), (0, 4.6, 1.55), 19),
            'windows': ((-1.5, -2.5, 1.6), (3.45, 1.3, 1.55), 20),
            'ceiling': ((-2, -1.8, 1.4), (.1, 1.1, 3.0), 19),
        }
        for name, (eye, target, focal) in views.items():
            cam = UsdGeom.Camera.Define(stage, '/World/Preview_' + name)
            cam.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1)).GetInverse())
            cam.CreateFocalLengthAttr(focal)
            cam.CreateHorizontalApertureAttr(36)
            cam.CreateVerticalApertureAttr(20.25)
            cameras[name] = str(cam.GetPath())
        captures = []
        for name, path in cameras.items():
            if args.views and name not in args.views:
                continue
            size = (640, 480) if name.startswith('camera_') else (1280, 720)
            product = rep.create.render_product(path, size)
            annotator = rep.AnnotatorRegistry.get_annotator('rgb')
            annotator.attach(product)
            captures.append((name, product, annotator))
        for _ in range(8):
            app.update()
        rendering = configure_rendering(cfg.get("rendering", {}))
        if cfg.get('task_name') in ('toolbox', 'computer', 'computer_plug'):
            from envs.common.object_scene import configure_optics
            configure_optics(cfg)
        import carb
        settings = carb.settings.get_settings()
        exposure = {key: settings.get(key) for key in [
            '/rtx/post/histogram/enabled', '/rtx/post/tonemap/op',
            '/rtx/post/tonemap/filmIso', '/rtx/post/tonemap/fNumber',
            '/rtx/post/tonemap/cameraShutter',
        ]}
        capture_state()
        for name, product, ann in captures:
            data = np.asarray(ann.get_data())[:, :, :3]
            Image.fromarray(data).save(output / f'{name}.png')
            print('SAVED', name, data.shape, float(data.mean()), flush=True)
            ann.detach(product)
            product.destroy()
        (output / 'render_settings.json').write_text(json.dumps({
            'lighting': json.loads(stage.GetRootLayer().customLayerData.get('referenceRoomLighting', '{}')),
            'rendering': rendering,
            'exposure': exposure,
            'renderer': 'PathTracing' if args.path_tracing else cfg.get('rendering', {}).get('renderer', 'RayTracedLighting'),
            'cameras': {name: path for name, path in cameras.items() if not args.views or name in args.views},
        }, indent=2) + '\n')
        print('PREVIEW_OK', output, flush=True)
    except BaseException:
        import traceback
        traceback.print_exc()
        raise
    finally:
        app.close(exit_code=1 if __import__("sys").exc_info()[0] else 0)


if __name__ == '__main__':
    main()
