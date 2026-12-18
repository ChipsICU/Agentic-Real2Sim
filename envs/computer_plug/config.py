"""Native computer_plug robot expert and collection configuration."""
from envs.common.config import REPO
from envs.common.object_scene import load_config
from envs.common.expert.interface import ExpertInterface
CONFIG = REPO / 'env_cfg/computer_plug.json'
EXPERT = ExpertInterface('computer_plug', CONFIG, 'envs.common.expert.collect',
                        'envs.common.expert.manipulation:run_episode', ('left',))
