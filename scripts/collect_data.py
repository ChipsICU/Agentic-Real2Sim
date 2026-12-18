"""RoboTwin-style entry: collect_data.sh peg_insertion default [gpu_id]."""
import argparse
from pathlib import Path
import os
import subprocess
import yaml
from envs.common.config import REPO as PACKAGE
from envs.common.expert.interface import TASK_CONFIGS, task_interface, task_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task_name', choices=sorted(TASK_CONFIGS))
    parser.add_argument('task_config', nargs='?', default='default')
    parser.add_argument('gpu_id', nargs='?', default=None)
    parser.add_argument('--episodes', type=int)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--max-attempts', type=int)
    parser.add_argument('--physics-only', action='store_true', default=None)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--diagnostic', action='store_true',
                        help='Run unvalidated physics trials under data/validation; never release a dataset')
    args = parser.parse_args()
    interface = task_interface(args.task_name)
    profile_root = PACKAGE / 'env_cfg/collection' / args.task_name
    profile = profile_root / (args.task_config + '.yml')
    if profile.parent.resolve() != profile_root.resolve():
        parser.error('task_config must be a profile name')
    if not profile.is_file():
        parser.error(f'Unknown task profile: {profile}')
    cfg = yaml.safe_load(profile.read_text())
    if cfg['task_name'] != args.task_name or cfg['backend'] != 'isaacsim':
        parser.error('Task profile does not match the requested task/backend')
    count = cfg['episode_num'] if args.episodes is None else args.episodes
    if count < 1 or (interface.balanced and (count < 2 or count % 2)):
        parser.error('Episode count must be positive; balanced tasks require an even count')
    out = args.output or (Path('data/validation/collection') if args.diagnostic else Path(cfg['save_path'])) / args.task_name / args.task_config
    out = (PACKAGE / out).resolve()
    if not out.is_relative_to(PACKAGE / 'data'):
        parser.error('Collection output must be under data/')
    scene_config = (PACKAGE / cfg['scene_config']).resolve()
    if not scene_config.is_file():
        parser.error(f'Missing scene config: {scene_config}')
    resolved = task_config(args.task_name, scene_config)
    if resolved.get('robot', 'split_aloha') != cfg['embodiment']:
        parser.error('Collection embodiment differs from the selected scene robot')
    seed = cfg['seed'] if args.seed is None else args.seed
    attempts = cfg['max_attempts'] if args.max_attempts is None else args.max_attempts
    if attempts < 1:
        parser.error('--max-attempts must be positive')
    if args.diagnostic and not out.is_relative_to(PACKAGE / 'data/validation'):
        parser.error('Diagnostic output must be under data/validation/')
    from envs.common.physics.profiles import calibration_status, require_calibration
    status = calibration_status(resolved)
    print('Physics validation:', status['reason'], flush=True)
    if not args.dry_run and not args.diagnostic:
        require_calibration(resolved)
    cmd = [str(PACKAGE / 'scripts/python.sh'), '-m', 'envs.common.expert.collect',
           '--task', args.task_name,
           '--config', str(scene_config), '--output', str(out), '--episodes', str(count),
           '--seed', str(seed), '--max-attempts', str(attempts)]
    if args.diagnostic:
        cmd += ['--diagnostic']
    physics_only = cfg['physics_only'] if args.physics_only is None else args.physics_only
    if physics_only:
        cmd.append('--physics-only')
    print('Collection:', ' '.join(cmd), flush=True)
    if args.dry_run:
        return 0
    env = os.environ.copy()
    if args.gpu_id is not None:
        env['CUDA_VISIBLE_DEVICES'] = args.gpu_id
    return subprocess.call(cmd, cwd=PACKAGE, env=env)


if __name__ == '__main__':
    raise SystemExit(main())
