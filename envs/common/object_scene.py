"""Compose object preparation scenes with the shared robot, room and cameras."""
import argparse
import importlib
import json
import math
import os
from pathlib import Path
import time

from envs.common.config import REPO, load_task_config

OBJECT_TASKS = ('toolbox', 'computer', 'computer_plug')


def load_config(path):
    cfg = load_task_config(path)
    if cfg.get('task_name') not in OBJECT_TASKS:
        raise ValueError('Expected an object preparation task configuration')
    obj = cfg['object']
    translation = cfg['layout']['object_translation_m']
    yaw = cfg['layout'].get('object_yaw_deg', 0.)
    if len(translation) != 3 or not all(math.isfinite(x) for x in [*translation, yaw]):
        raise ValueError('Object placement must contain finite metres and degrees')
    if not obj['prim'].startswith('/World/Objects/'):
        raise ValueError('Object prim must be inside /World/Objects')
    if cfg['task_name'] == 'toolbox' and not -.08 <= obj.get('drawer_coordinate_m', 0.) <= 0.:
        raise ValueError('Toolbox drawer coordinate must be between -0.08 and 0 metres')
    if cfg['task_name'] == 'computer_plug':
        controls = obj['cable_controls_m']
        if len(controls) < 2 or any(len(p) != 3 or not all(math.isfinite(x) for x in p) for p in controls):
            raise ValueError('Cable controls must be finite 3D points')
        if any(a == b for a, b in zip(controls, controls[1:])):
            raise ValueError('Cable controls must not contain consecutive duplicates')
        if 'start_connector_m' in obj and (len(obj['start_connector_m']) != 3 or
                not all(math.isfinite(x) for x in obj['start_connector_m'])):
            raise ValueError('Connector start pose must have three finite coordinates')
    return cfg


def bounds(stage, path):
    import numpy as np
    from pxr import Usd, UsdGeom
    box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render']).ComputeWorldBound(
        stage.GetPrimAtPath(path)).ComputeAlignedBox()
    return np.asarray(box.GetMin()), np.asarray(box.GetMax())


def build(destination, cfg, *, dynamic=False):
    import numpy as np
    from pxr import UsdGeom
    from scipy.spatial.transform import Rotation
    from envs.common.scene import build_base, transform
    from envs.common.playback import disable_physics

    destination = Path(destination).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = build_base(destination, Path(cfg['table']), cfg['overview'], cfg['layout'])
    root = cfg['object']['prim']
    asset = Path(cfg['task']) / 'model/scene.usda'
    UsdGeom.Xform.Define(stage, root).GetPrim().GetReferences().AddReference(
        Path(os.path.relpath(asset, destination.parent)).as_posix())
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler('z', cfg['layout'].get('object_yaw_deg', 0.), degrees=True).as_matrix()
    pose[:3, 3] = cfg['layout']['object_translation_m']
    transform(stage, root, pose)
    module = importlib.import_module(f'envs.{cfg["task_name"]}.scene')
    module.apply_state(stage, cfg)
    support = root + cfg['object'].get('support_prim', '')
    low, _ = bounds(stage, support)
    _, tabletop = bounds(stage, '/World/Objects/Table/GreenSurface')
    pose[2, 3] += tabletop[2] - low[2]
    transform(stage, root, pose)
    if not dynamic:
        disable_physics(stage)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(0)
    stage.GetRootLayer().customLayerData = dict(stage.GetRootLayer().customLayerData) | {
        'taskName': cfg['task_name'], 'sceneMode': 'dynamic' if dynamic else 'static_preview',
        'taskConfig': json.dumps({k: v for k, v in cfg.items() if not k.startswith('_')}),
        'objectPlacement': json.dumps(pose.tolist()),
    }
    stage.GetRootLayer().Save()
    return stage


def validate(stage, cfg):
    import numpy as np
    from pxr import UsdPhysics
    root = cfg['object']['prim']
    low, high = bounds(stage, root + cfg['object'].get('support_prim', ''))
    object_low, object_high = bounds(stage, root)
    table_low, table_high = bounds(stage, '/World/Objects/Table/GreenSurface')
    checks = {
        'robot_present': bool(stage.GetPrimAtPath('/World/Robot')),
        'overview_present': bool(stage.GetPrimAtPath('/World/Overview')),
        'object_present': bool(stage.GetPrimAtPath(root)),
        'object_on_table': bool(abs(low[2] - table_high[2]) < .001),
        'support_inside_table': bool(np.all(low[:2] >= table_low[:2] - .001)
                                     and np.all(high[:2] <= table_high[:2] + .001)),
        'object_footprint_inside_table': bool(np.all(object_low[:2] >= table_low[:2] - .001)
                                             and np.all(object_high[:2] <= table_high[:2] + .001)),
        'static_rigid_bodies': all(not UsdPhysics.RigidBodyAPI(p).GetRigidBodyEnabledAttr().Get()
                                 for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)),
    }
    # Camera mounts and native sensor paths belong to the shared robot.
    from robots.split_aloha.cameras import camera_path
    checks['robot_cameras_present'] = all(stage.GetPrimAtPath(camera_path(stage, name))
        for name in ('camera_f', 'camera_l', 'camera_r'))
    report = {'task': cfg['task_name'], 'mode': 'static_preview', 'checks': checks,
              'passed': all(checks.values()), 'support_bounds_m': [low.tolist(), high.tolist()],
              'object_bounds_m': [object_low.tolist(), object_high.tolist()],
              'physics': 'NOT_EXECUTED', 'expert_collection': 'AVAILABLE' if cfg['task_name'] in ('toolbox', 'computer_plug') else 'NO_OPERATION_DEFINED'}
    if not report['passed']:
        raise ValueError(json.dumps(report, indent=2))
    return report


def configure_optics(cfg):
    """Apply object-specific optical depth after the shared render settings."""
    optics = cfg.get('object', {}).get('optics', {})
    if 'max_refraction_bounces' in optics:
        import carb
        value = optics['max_refraction_bounces']
        if type(value) is not int or not 1 <= value <= 32:
            raise ValueError('max_refraction_bounces must be an integer in [1, 32]')
        settings = carb.settings.get_settings()
        for path in ('/rtx/rtpt/maxBounces', '/rtx/rtpt/maxSpecularAndTransmissionBounces',
                     '/rtx/translucency/maxRefractionBounces'):
            settings.set_int(path, value)


def main(task):
    parser = argparse.ArgumentParser(description=f'{task} in the shared Split Aloha workcell')
    parser.add_argument('command', choices=['scene', 'view'] if task == 'computer' else ['scene', 'view', 'expert', 'render', 'replay'], nargs='?', default='view')
    parser.add_argument('--config', type=Path, default=REPO / 'env_cfg' / f'{task}.json')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--headless', action='store_true', help='Build and validate without opening a window')
    parser.add_argument('--animate', action='store_true', help='Kinematic illustration; does not run physics')
    parser.add_argument('--gui-seconds', type=float, default=0.)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if cfg['task_name'] != task:
        parser.error('Configuration task_name does not match this entrypoint')
    output = (args.output or REPO / 'data/validation' / task / time.strftime(args.command + '_%Y%m%d_%H%M%S')).resolve()
    if not output.is_relative_to(REPO / 'data/validation'):
        parser.error('Preparation output must be under data/validation/')
    if args.command not in ('render', 'replay'):
        if output.exists():
            parser.error('Output already exists; select a new directory')
        output.mkdir(parents=True)
    elif not (output / 'report.json').is_file():
        parser.error('Select an existing expert episode with --output')
    from isaacsim import SimulationApp
    headless = args.headless or args.command in ('scene', 'expert', 'render')
    app = SimulationApp({'headless': headless, 'multi_gpu': False,
                         'limit_cpu_threads': int(os.environ.get('PIPER_SIM_CPU_THREADS', '4')),
                         'renderer': cfg['rendering']['renderer']})
    try:
        if args.command == 'expert':
            from envs.common.expert.interface import task_config, task_interface
            from envs.common.expert.validate import validate as validate_episode
            cfg = task_config(task, args.config)
            result = task_interface(task).run_episode(app, cfg, output, seed=args.seed)
            validate_episode(output, require_success=True)
            print(json.dumps({'status': result['status'], 'output': str(output)}), flush=True)
            return
        if args.command == 'render':
            from envs.common.expert.render import render
            from envs.common.expert.validate import validate as validate_episode
            render(app, output)
            validate_episode(output, require_success=True)
            return
        if args.command == 'replay':
            import omni.usd, omni.timeline
            from envs.common.expert.interface import require_dynamic_output
            from envs.common.view import activate_overview, keep_window_open
            from envs.common.rendering import configure_rendering
            require_dynamic_output(output)
            omni.usd.get_context().open_stage(str(output / 'replay.usda'))
            configure_rendering(cfg['rendering'], quality='interactive'); configure_optics(cfg)
            activate_overview()
            timeline = omni.timeline.get_timeline_interface()
            timeline.set_looping(True); timeline.play(); keep_window_open(app)
            return
        stage = build(output / 'scene.usda', cfg)
        report = validate(stage, cfg)
        (output / 'validation.json').write_text(json.dumps(report, indent=2) + '\n')
        (output / 'scene_config.json').write_text(args.config.read_text())
        print(json.dumps(report), flush=True)
        if not headless:
            import omni.usd
            import omni.timeline
            from envs.common.rendering import configure_rendering
            from envs.common.view import activate_overview, keep_window_open
            omni.timeline.get_timeline_interface().stop()
            omni.usd.get_context().open_stage(str(output / 'scene.usda'))
            configure_rendering(cfg['rendering'], quality='interactive')
            configure_optics(cfg)
            activate_overview()
            if args.animate or args.gui_seconds:
                from isaacsim.core.rendering_manager import RenderingManager
                from robots.split_aloha.attachments import CableBindings
                stage = omni.usd.get_context().get_stage()
                stage.SetEditTarget(stage.GetSessionLayer())
                bindings = CableBindings(stage)
                module = importlib.import_module(f'envs.{task}.scene')
                begin = time.monotonic()
                while app.is_running() and (not args.gui_seconds or time.monotonic() - begin < args.gui_seconds):
                    if args.animate:
                        module.apply_state(stage, cfg, time.monotonic() - begin)
                    bindings.update()
                    app.update()
                    RenderingManager.render()
            else:
                keep_window_open(app)
    except BaseException:
        import traceback
        traceback.print_exc()
        raise
    finally:
        app.close(exit_code=1 if __import__('sys').exc_info()[0] else 0)
