"""Simulator process entry point shared by physical replay and expert trials."""
import argparse
import os
from pathlib import Path
from envs.common.config import REPO
from .interface import TASK_CONFIGS, task_config, task_interface


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task',choices=TASK_CONFIGS,required=True)
    p.add_argument('--config',type=Path)
    p.add_argument('--variant')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--source',type=Path)
    p.add_argument('--mode',choices=['replay','expert'],default='replay')
    p.add_argument('--max-steps',type=int)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--single-rollout',action='store_true',help='Run one forward replay trial without parameter search')
    p.add_argument('--prepare-only',action='store_true',help='Freeze replay geometry and observations without running physics')
    p.add_argument('--workers',type=int,default=2,help='Maximum concurrent replay candidate processes (default: 2)')
    p.add_argument('--cpu-threads',type=int,default=int(os.environ.get('PIPER_SIM_CPU_THREADS','4')),
                   help='CPU thread limit per simulator process (default: 4)')
    args=p.parse_args()
    if args.mode == 'expert' and args.source is not None:
        p.error('Autonomous expert cannot consume a recording; --source is only valid for replay')
    if args.workers < 1 or args.cpu_threads < 1:
        p.error('workers and cpu-threads must be positive')
    if args.prepare_only and (args.mode != 'replay' or args.max_steps is not None):
        p.error('--prepare-only requires replay without --max-steps')
    if args.max_steps is not None and args.max_steps<1: p.error('max-steps must be positive')
    if not args.output.resolve().is_relative_to(REPO/'data'): p.error('Output must be under data/')
    if args.output.resolve().is_relative_to(REPO/'data/runs'):
        p.error('Existing runs are protected; use a new output under data/validation')
    cfg=task_config(args.task,args.config,args.variant)
    # The unified collector opens process.log before starting this subprocess.
    if args.output.exists() and any(p.name != 'process.log' for p in args.output.iterdir()):
        p.error('Output must be a new or empty directory')
    if args.mode == 'expert' and args.max_steps is not None:
        p.error('An expert must run its complete phase sequence')
    frozen = cfg.get('replay', {}).get('frozen', False)
    if args.mode=='replay' and not (args.single_rollout or args.prepare_only or frozen):
        from envs.common.replay.identify import run
        result = run(args)
        raise SystemExit(0 if result['status'] == 'PASS' else 1)
    from isaacsim import SimulationApp
    app=SimulationApp({'headless':True,'multi_gpu':False,'width':1280,'height':720,
                       'limit_cpu_threads':args.cpu_threads})
    try:
        from .runtime import run_episode
        if args.prepare_only:
            report=run_episode(app,cfg,args.output,mode='replay',source=args.source,prepare_only=True)
            print('REPLAY_PREPARED',report['status'],flush=True)
            return
        if args.mode == 'expert' and args.task == 'peg_insertion':
            import json
            import random
            rng = random.Random(args.seed)
            cfg['task_request'] = dict(seed=args.seed, arm=args.variant or 'LeftArm',
                holder_slot=rng.randrange(2), outlet=rng.randrange(1, 5),
                jitter_m=cfg.get('randomization_jitter_m', .003))
            args.output.mkdir(parents=True, exist_ok=True)
            options = argparse.Namespace(headless=True, no_cameras=True,
                capture_states=True, preview=False, compact=True)
            success = task_interface(args.task).run_episode(app, cfg, args.output, options)
            report = json.loads((args.output/'report.json').read_text())
            if success:
                from envs.peg_insertion.expert.validate import validate
                validate(args.output)
        else:
            runner = task_interface(args.task).run_episode if args.mode=='expert' else run_episode
            report=runner(app,cfg,args.output,mode=args.mode,source=args.source,
                          max_steps=args.max_steps,seed=args.seed)
            from .validate import validate
            validate(args.output)
        print('PHYSICAL_RESULT',report['status'],report['checks'],flush=True)
    except BaseException:
        import traceback
        traceback.print_exc()
        raise
    finally:
        app.close(exit_code=1 if __import__('sys').exc_info()[0] else 0)


if __name__=='__main__': main()
