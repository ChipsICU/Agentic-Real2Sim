"""Build or open the initial laptop scene."""
import argparse
import json
from pathlib import Path

from envs.common.config import REPO, load_task_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['scene', 'view'], nargs='?', default='scene')
    parser.add_argument('--config', type=Path, default=REPO / 'env_cfg/laptop.json')
    parser.add_argument('--output', type=Path, default=REPO / 'data/validation/previews/laptop')
    args = parser.parse_args()
    cfg = load_task_config(args.config)
    output = args.output.resolve()
    if not output.is_relative_to(REPO / 'data'):
        parser.error('Output must be inside the repository data directory')
    from isaacsim import SimulationApp
    app = SimulationApp({'headless': args.command != 'view', 'multi_gpu': False,
                         'renderer': cfg['rendering']['renderer'],
                         'width': 1280, 'height': 720})
    try:
        from .scene import build, validate
        stage = build(output / 'scene.usda', cfg)
        report = validate(stage, cfg)
        (output / 'validation.json').write_text(json.dumps(report, indent=2) + '\n')
        (output / 'scene_config.json').write_text(args.config.read_text())
        print('LAPTOP_SCENE_OK', output, flush=True)
        if args.command == 'view':
            import omni.usd
            import omni.timeline
            from envs.common.rendering import configure_rendering
            from envs.common.view import activate_overview, keep_window_open
            omni.timeline.get_timeline_interface().stop()
            omni.usd.get_context().open_stage(str(output / 'scene.usda'))
            configure_rendering(cfg['rendering'], quality='interactive')
            activate_overview()
            keep_window_open(app)
    finally:
        app.close(exit_code=1 if __import__('sys').exc_info()[0] else 0)


if __name__ == '__main__':
    main()
