"""Check native workcell composition and motion without running a robot policy."""
import argparse
import json
from pathlib import Path

from envs.common.config import REPO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(REPO / 'data/validation') or output.exists():
        parser.error('Select a new directory under data/validation/')
    output.mkdir(parents=True)
    from isaacsim import SimulationApp
    app = SimulationApp({'headless': True, 'multi_gpu': False, 'renderer': 'RayTracedLighting'})
    try:
        from envs.common.object_scene import OBJECT_TASKS, load_config, build, validate, bounds
        from envs.common.asset_package import digest
        from pxr import UsdUtils, Usd, UsdGeom
        from importlib import import_module
        reports = {}
        for task in OBJECT_TASKS:
            folder = output / task;folder.mkdir()
            cfg = load_config(REPO / 'env_cfg' / f'{task}.json')
            stage = build(folder / 'scene.usda', cfg)
            report = validate(stage, cfg)
            layers, textures, unresolved = UsdUtils.ComputeAllDependencies(str(Path(cfg['task']) / 'model/scene.usda'))
            missing = [p for p in unresolved if p != 'OmniGlass.mdl']
            if missing:
                raise ValueError(f'{task}: unresolved dependencies: {missing}')
            report['asset_layers'] = len(layers)
            report['asset_textures'] = len(textures)
            report['runtime_materials'] = list(unresolved)
            report['motion_checks'] = []
            module = import_module(f'envs.{task}.scene')
            root = cfg['object']['prim']
            if task == 'toolbox':
                for t, q in [(0, 0.), (2.5, -.04), (5, -.08), (10, 0.)]:
                    module.apply_state(stage, cfg, t)
                    actual = stage.GetPrimAtPath(root + '/Links/drawer').GetAttribute('xformOp:translate').Get()[1]
                    assert abs(actual - q) < 1e-9
                    report['motion_checks'].append({'time_s': t, 'drawer_coordinate_m': actual})
            elif task == 'computer_plug':
                for t in (0., 2., 4., 6.):
                    module.apply_state(stage, cfg, t)
                    lo, hi = bounds(stage, root)
                    report['motion_checks'].append({'time_s': t, 'bounds_m': [lo.tolist(), hi.tolist()]})
            # Reload from disk to discard unsaved motion checks. This is a
            # same-process serialization check, not independent simulation.
            stage.GetRootLayer().Reload(force=True)
            reopened = Usd.Stage.Open(str(folder / 'scene.usda'))
            report['same_process_disk_reload'] = validate(reopened, cfg)['passed']
            report['asset_sha256'] = digest(Path(cfg['task']) / 'model/scene.usda')
            (folder / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
            reports[task] = report
            print(task, 'PASS', flush=True)
        # Existing laptop composition uses the same shared base and remains valid.
        from envs.laptop.scene import build as laptop_build, validate as laptop_validate
        from envs.common.config import load_task_config
        cfg = load_task_config(REPO / 'env_cfg/laptop.json')
        folder = output / 'laptop';folder.mkdir()
        reports['laptop_regression'] = laptop_validate(laptop_build(folder / 'scene.usda', cfg), cfg)
        (output / 'report.json').write_text(json.dumps({'status': 'PASS', 'scenes': reports,
            'scope': 'Native static workcell, named motion illustration and USD reopen. No robot dynamics.'}, indent=2) + '\n')
        print('LAPTOP_REGRESSION PASS', flush=True)
    except BaseException:
        import traceback
        traceback.print_exc()
        raise
    finally:
        app.close(exit_code=1 if __import__('sys').exc_info()[0] else 0)


if __name__ == '__main__':
    main()
