"""Independent close-microwave scene, replay and physics entry points."""
import argparse
from pathlib import Path
from .config import CONFIG, ROOT, load_config


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['scene', 'replay', 'reference', 'render', 'view', 'physics', 'validate', 'reflections', 'compare-third'])
    p.add_argument('--config', type=Path, default=CONFIG)
    p.add_argument('--output', type=Path, default=ROOT / 'data/runs/close_microwave')
    p.add_argument('--source', type=Path)
    p.add_argument('--frames', help='Render selected frame numbers, comma separated')
    p.add_argument('--stride', type=int, default=1)
    p.add_argument('--subframes', type=int, help='Override configured render accumulation')
    p.add_argument('--overview', action='store_true')
    p.add_argument('--reference',action='store_true',help='Explicitly inspect legacy kinematic reference outputs')
    p.add_argument('--workers',type=int,default=2,help='Concurrent replay candidates')
    p.add_argument('--cpu-threads',type=int,default=4)
    args = p.parse_args()
    if args.workers < 1 or args.cpu_threads < 1:
        p.error('workers and cpu-threads must be positive')
    if args.stride < 1 or (args.subframes is not None and args.subframes < 1):
        p.error('Stride and subframes must be positive')
    output = args.output.resolve()
    if not output.is_relative_to(ROOT / 'data'):
        p.error('Output must be under data/')
    if args.command != 'view' and output.is_relative_to(ROOT / 'data/runs'):
        p.error('Existing runs are protected; specify a new --output under data/validation')
    if args.command == 'replay':
        import subprocess
        command = [str(ROOT/'scripts/python.sh'), '-m', 'envs.common.expert.episode',
                   '--task', 'close_microwave', '--mode', 'replay',
                   '--config', str(args.config.resolve()), '--output', str(output),
                   '--workers', str(args.workers), '--cpu-threads', str(args.cpu_threads)]
        if args.source:
            command += ['--source', str(args.source.resolve())]
        if subprocess.call(command, cwd=ROOT):
            raise SystemExit(1)
        return
    cfg = load_config(args.config)
    if args.command in ('render','view','validate') and not args.reference:
        from envs.common.expert.interface import require_dynamic_output, resolve_replay_output
        output=resolve_replay_output(output)
        require_dynamic_output(output)
    output.mkdir(parents=True, exist_ok=True)
    if args.command == 'compare-third':
        from .third_view import compare
        compare(output, cfg)
        return
    from isaacsim import SimulationApp
    app = SimulationApp({'headless': args.command != 'view', 'multi_gpu': False,
                         'renderer': cfg['rendering'].get('renderer', 'RayTracedLighting'),
                         'width': 1280, 'height': 800,
                         'extra_args': ['--/app/asyncRendering=false']})
    failed = False
    try:
        if args.command == 'scene':
            from .scene import build
            build(output / 'scene.usda', cfg)
            print('SCENE_OK', output / 'scene.usda', flush=True)
        elif args.command == 'replay':
            from envs.common.expert.runtime import run_episode
            run_episode(app, cfg, output, mode='replay', source=args.source)
        elif args.command == 'reference':
            from .replay import export
            export(output, cfg, args.source)
        elif args.command == 'render':
            if not args.reference and not args.frames and args.stride == 1:
                from envs.common.expert.render import render
                render(app, output, subframes=args.subframes)
            else:
                from .render import render
                frames = [int(i) for i in args.frames.split(',')] if args.frames else None
                render(output, app, frames, args.stride, args.subframes)
        elif args.command == 'physics':
            from .physics import run
            run(output / 'physics', cfg, app)
        elif args.command == 'validate':
            from .validate import validate
            validate(output)
        elif args.command == 'reflections':
            from .reflections import inspect
            inspect(output, app)
        else:
            from envs.common.playback import prepare_view
            timeline = prepare_view(output, args.overview, cfg['rendering'])
            for _ in range(10):
                app.update()
            timeline.set_looping(True)
            timeline.play()
            while app.is_running():
                app.update()
    except BaseException:
        failed = True
        raise
    finally:
        app.close(exit_code=int(failed))


if __name__ == '__main__':
    main()
