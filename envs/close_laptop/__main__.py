"""Build, render and validate both source-timed laptop demonstrations."""
import argparse
from pathlib import Path
from .config import CONFIG, REPO, load_config


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['scene','replay','reference','render','view','forces','physics','compare-third','validate','all'])
    p.add_argument('--config',type=Path,default=CONFIG)
    p.add_argument('--episode',choices=['left','right','both'],default='both')
    p.add_argument('--output',type=Path,default=REPO/'data/runs/close_laptop')
    p.add_argument('--frames',help='Comma-separated preview frames')
    p.add_argument('--reference',action='store_true',help='Explicitly inspect legacy kinematic reference outputs')
    p.add_argument('--workers',type=int,default=2,help='Total concurrent replay candidates across selected arms')
    p.add_argument('--cpu-threads',type=int,default=4)
    a=p.parse_args();output=a.output.resolve()
    if a.workers < 1 or a.cpu_threads < 1:p.error('workers and cpu-threads must be positive')
    if not output.is_relative_to(REPO/'data'):p.error('Output must be under data/')
    if a.command != 'view' and output.is_relative_to(REPO/'data/runs'):
        p.error('Existing runs are protected; specify a new --output under data/validation')
    sides=['left','right'] if a.episode=='both' else [a.episode]
    if a.command in ('replay', 'all'):
        import subprocess
        from envs.common.parallel import completed_jobs
        # One side can use all slots; with both sides split the same global budget.
        side_workers=min(len(sides),a.workers)
        candidate_workers=max(1,a.workers//side_workers)
        def run_side(side):
            command = [str(REPO/'scripts/python.sh'), '-m', 'envs.common.expert.episode',
                       '--task', 'close_laptop', '--mode', 'replay', '--variant', side,
                       '--config', str(a.config.resolve()), '--output', str(output/side),
                       '--workers',str(candidate_workers),'--cpu-threads',str(a.cpu_threads)]
            return subprocess.call(command, cwd=REPO)
        failed=any(code != 0 for _,code in list(completed_jobs(run_side,sides,side_workers)))
        if a.command == 'replay':
            raise SystemExit(int(failed))
    if a.command in ['forces','compare-third']:
        for side in sides:
            cfg=load_config(a.config,side);target=output/side
            if a.command=='forces':
                from .forces import export
                export(target,cfg)
            else:
                from .third_view import compare
                compare(target)
        return
    from isaacsim import SimulationApp
    app=SimulationApp({'headless':a.command!='view','multi_gpu':False,'width':1280,'height':720,
                       'renderer':'RayTracedLighting','extra_args':['--/app/asyncRendering=false']})
    try:
        for side in sides:
            cfg=load_config(a.config,side);target=output/side
            if a.command in ('render','view','validate','all') and not a.reference:
                from envs.common.expert.interface import require_dynamic_output, resolve_replay_output
                target=resolve_replay_output(target)
                require_dynamic_output(target)
            target.mkdir(parents=True,exist_ok=True)
            if a.command=='scene':
                from .scene import build
                build(target/'scene.usda',cfg)
            if a.command == 'reference':
                from .replay import export
                export(target,cfg)
            if a.command in ['render','all']:
                if not a.reference and not a.frames:
                    from envs.common.expert.render import render
                    render(app,target)
                else:
                    from .render import render
                    render(target,app,[int(x) for x in a.frames.split(',')] if a.frames else None)
            # Dynamic contact forces are saved by the shared runtime. The
            # historical force reconstruction is available via `forces` only.
            if a.command=='view':
                import omni.usd,omni.timeline
                from envs.common.view import activate_overview,keep_window_open
                from envs.common.rendering import configure_rendering
                omni.usd.get_context().open_stage(str(target/'replay.usda'));configure_rendering(cfg['rendering'], quality='interactive');activate_overview()
                timeline=omni.timeline.get_timeline_interface();timeline.set_looping(True);timeline.play();keep_window_open(app)
                break
        if a.command in ['physics','all']:
            from .physics import run
            run(output/'physics',load_config(a.config,'left'),app)
        if a.command in ['validate','all'] and not a.frames:
            from .validate import validate
            for side in sides:
                from envs.common.expert.interface import resolve_replay_output
                validate(resolve_replay_output(output/side) if not a.reference else output/side)
    except BaseException:
        import traceback
        traceback.print_exc()
        raise
    finally:
        app.close(exit_code=1 if __import__('sys').exc_info()[0] else 0)

if __name__=='__main__':main()
