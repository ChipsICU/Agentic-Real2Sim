"""Resolve a shared laptop asset and one of the two recorded demonstrations."""
import json
import hashlib
from pathlib import Path
from envs.common.config import REPO, load_task_config
CONFIG = REPO / 'env_cfg/close_laptop.json'
from envs.common.expert.interface import ExpertInterface
EXPERT = ExpertInterface('close_laptop', CONFIG, 'envs.common.expert.collect',
                        'envs.common.expert.hinge:run_episode', ('left', 'right'))


def render_signature(cfg):
    """Hash only inputs affecting simulation RGB, excluding external video sync."""
    inputs = {k: v for k, v in cfg.items()
              if k not in ('third_alignment', 'reference_video', '_source_config')}
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()


def load_config(path=CONFIG, episode='left'):
    episodes = json.loads(Path(path).read_text())['episodes']
    if episode not in episodes:
        raise ValueError('Episode must be left or right')
    cfg = load_task_config(path, overrides=episodes[episode])
    cfg.pop('episodes')
    cfg['episode'] = episode
    return cfg
