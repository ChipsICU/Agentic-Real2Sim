"""Task units and validation, usable without starting Isaac Sim."""
import math
from pathlib import Path
from envs.common.config import load_task_config

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'env_cfg/close_microwave.json'
from envs.common.expert.interface import ExpertInterface
EXPERT = ExpertInterface('close_microwave', CONFIG, 'envs.common.expert.collect',
                        'envs.common.expert.hinge:run_episode', ('left',))


def load_config(path=CONFIG):
    cfg = load_task_config(path)
    if cfg.get('task_name') != 'close_microwave':
        raise ValueError('Expected the close_microwave task')
    asset_dir(cfg)
    camera = cfg['front_camera']['rpy_deg']
    if len(camera) != 3 or not all(math.isfinite(v) for v in camera):
        raise ValueError('front_camera.rpy_deg requires three finite angles')
    quality = cfg['export_quality']
    if not math.isfinite(quality['supersample']) or not 1 <= quality['supersample'] <= 3:
        raise ValueError('Export supersample must be between 1 and 3')
    if type(quality['crf']) is not int or not 0 <= quality['crf'] <= 51:
        raise ValueError('Export CRF must be an integer between 0 and 51')
    height_offset = cfg['layout'].get('robot_lift_height_offset_m', 0.)
    if not math.isfinite(height_offset) or abs(height_offset) > .1:
        raise ValueError('Invalid static robot mounting height correction')
    d = cfg['door']
    if not all(math.isfinite(d[k]) for k in ('lower_deg', 'initial_deg', 'upper_deg')):
        raise ValueError('Door angles must be finite')
    if not 0 == d['lower_deg'] <= d['initial_deg'] <= d['upper_deg'] <= 105:
        raise ValueError('Door angles must satisfy 0 <= initial <= upper <= 105 degrees')
    compression = d.get('closed_stop_compression_deg', 0.)
    if not math.isfinite(compression) or not 0 <= compression <= .5:
        raise ValueError('Closed stop compression must be between 0 and 0.5 degrees')
    if not 0 < d['success_angle_deg'] < d['upper_deg']:
        raise ValueError('Invalid closed-door tolerance')
    if d['success_speed_deg_s'] <= 0 or d['success_hold_s'] <= 0:
        raise ValueError('Success speed and hold time must be positive')
    for key, value in cfg['latch'].items():
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f'Latch setting {key} must be finite and positive')
    if cfg['latch']['engagement_angle_deg'] + cfg['latch']['approach_blend_deg'] >= d['upper_deg']:
        raise ValueError('Latch engagement and approach must fit inside the door range')
    for key in ('glass_roughness', 'glass_reflection_scale', 'front_roughness',
                'front_clearcoat', 'front_clearcoat_roughness', 'window_specular', 'window_roughness'):
        if not 0 <= cfg['appearance'][key] <= 1:
            raise ValueError(f'Invalid appearance setting: {key}')
    return cfg


def asset_dir(cfg):
    task = Path(cfg['task']).resolve()
    if not (task / 'model/scene.usda').is_file():
        raise ValueError(f'Missing task model: {task / "model/scene.usda"}')
    return task
