"""Insertion task configuration and expert collection interface."""
from envs.common.config import REPO, load_task_config
from envs.common.expert.interface import ExpertInterface

CONFIG = REPO / 'env_cfg/peg_insertion.json'
EXPERT = ExpertInterface('peg_insertion', CONFIG, 'envs.peg_insertion.expert.collect',
                        'envs.peg_insertion.expert.runtime:run_episode',
                        ('LeftArm', 'RightArm'), balanced=True)


def load_config(path=CONFIG):
    cfg = load_task_config(path)
    if cfg['task_name'] != EXPERT.task_name:
        raise ValueError('Expected the peg_insertion task')
    return cfg
