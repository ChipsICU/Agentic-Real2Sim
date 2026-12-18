"""Resolve task-owned choices without changing shared robot or environment assets."""
import copy
import json
import math
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def load_task_config(path, overrides=None):
    path = Path(path).resolve()
    cfg = json.loads(path.read_text())
    # Episode-specific placement must be merged before resolving relative poses.
    for key, value in (overrides or {}).items():
        if key in ('layout', 'environment'):
            cfg.setdefault(key, {}).update(copy.deepcopy(value))
        else:
            cfg[key] = copy.deepcopy(value)
    if cfg.get('robot', 'split_aloha') != 'split_aloha':
        raise ValueError('This controller currently supports the split_aloha embodiment')
    environment = cfg.get('environment', {})
    room = environment.get('room', 'lab_room')
    if room not in ('lab_room', 'company', None):
        raise ValueError('Supported shared rooms: lab_room, company or null')
    cfg['layout'] = copy.deepcopy(cfg.get('layout', {}))
    cfg['layout']['reference_room'] = room is not None
    cfg['layout']['company'] = room == 'company'
    for key in ('table_translation_m', 'table_yaw_deg'):
        if key in environment:
            cfg['layout'][key] = copy.deepcopy(environment[key])
    if 'table_pose_in_robot' in environment:
        if any(key in environment for key in ('table_translation_m', 'table_yaw_deg')):
            raise ValueError('Choose either a world table pose or table_pose_in_robot')
        relative = environment['table_pose_in_robot']
        if (len(relative['translation_m']) != 3
                or not all(math.isfinite(v) for v in relative['translation_m'])
                or not math.isfinite(relative['yaw_deg'])):
            raise ValueError('Table relative pose requires three finite metres and a finite yaw')
        x, y, z = relative['translation_m']
        rx, ry, rz = cfg['layout']['robot_translation_m']
        yaw = cfg['layout']['robot_yaw_deg']
        c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        cfg['layout']['table_translation_m'] = [rx+c*x-s*y, ry+s*x+c*y, rz+z]
        cfg['layout']['table_yaw_deg'] = yaw+relative['yaw_deg']
    if 'lighting' in cfg:
        cfg['layout']['lighting'] = copy.deepcopy(cfg['lighting'])
    for name, raw in (('table', environment.get('table', cfg.get('table'))),
                      ('task', cfg.get('task'))):
        if not isinstance(raw, str):
            raise ValueError(f'Missing {name} asset path')
        asset = (path.parent / raw).resolve()
        if not asset.is_relative_to(REPO / 'assets') or not asset.is_dir():
            raise ValueError(f'{name} must select a local shared asset: {asset}')
        cfg[name] = str(asset)
    cfg['render_subframes'] = cfg.get('rendering', {}).get('subframes', cfg.get('render_subframes', 32))
    cfg['_source_config'] = str(path)
    if 'physics' in cfg:
        from envs.common.physics.profiles import validate_physics_config
        validate_physics_config(cfg)
    return cfg
