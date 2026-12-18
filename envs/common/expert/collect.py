"""Unified collection coordinator; task interfaces are declared in config.py."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from envs.common.config import REPO
from envs.common.physics.profiles import require_calibration, model_fingerprint
from .interface import TASK_CONFIGS, task_config, task_interface


def atomic_json(path, value):
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(value,indent=2)+'\n'); tmp.replace(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task',choices=TASK_CONFIGS,required=True)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--episodes',type=int,default=2)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--max-attempts',type=int,default=4)
    p.add_argument('--physics-only',action='store_true')
    p.add_argument('--diagnostic',action='store_true')
    args=p.parse_args()
    if args.episodes<1 or args.max_attempts<1: p.error('Counts must be positive')
    cfg=task_config(args.task,args.config)
    out=args.output.resolve()
    if not out.is_relative_to(REPO/'data'): p.error('Output must be under data/')
    if out.is_relative_to(REPO/'data/runs'):
        p.error('Existing runs are protected; use a new directory under data/validation or data/datasets')
    if args.diagnostic:
        if not out.is_relative_to(REPO/'data/validation'): p.error('Diagnostic trials must stay under data/validation/')
    else: require_calibration(cfg)
    interface=task_interface(args.task)
    if not args.diagnostic:
        for variant in interface.variants:
            require_calibration(task_config(args.task,args.config,variant))
    if args.task=='peg_insertion':
        command=[str(REPO/'scripts/python.sh'),'-m',interface.collector_module,
                 '--config',str(args.config),'--output',str(out),'--episodes',str(args.episodes),
                 '--seed',str(args.seed),'--max-attempts',str(args.max_attempts)]
        if args.physics_only: command.append('--physics-only')
        if args.diagnostic: command.append('--diagnostic')
        return subprocess.call(command,cwd=REPO)
    out.mkdir(parents=True,exist_ok=True)
    with (out/'.collection.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        lock.write(str(os.getpid())); lock.flush()
        variants=interface.variants
        plan=dict(task=args.task,seed=args.seed,episodes=args.episodes,diagnostic=args.diagnostic,
                  physics_only=args.physics_only,config=json.loads(args.config.read_text()),
                  model_fingerprint=model_fingerprint(cfg))
        if (out/'plan.json').exists() and json.loads((out/'plan.json').read_text())!=plan:
            raise ValueError('Existing collection has a different plan or physical model')
        atomic_json(out/'plan.json',plan)
        successes=0; started=time.time()
        for i in range(args.episodes):
            variant=variants[i%len(variants)]; target=out/'episodes'/f'episode_{i:04d}'
            if target.exists():
                from .validate import validate
                validate(target,require_success=True); successes+=1; continue
            for attempt in range(args.max_attempts):
                work=out/'work'/f'episode_{i:04d}_{attempt:02d}'
                if work.exists(): raise ValueError(f'Unfinished attempt requires inspection: {work}')
                work.mkdir(parents=True)
                command=[str(REPO/'scripts/python.sh'),'-m','envs.common.expert.episode',
                         '--task',args.task,'--config',str(args.config.resolve()),'--variant',variant,
                         '--mode','expert','--seed',str(args.seed+i*100003+attempt),
                         '--output',str(work)]
                with (work/'process.log').open('w') as log:
                    result=subprocess.run(command,cwd=REPO,stdout=log,stderr=subprocess.STDOUT)
                try:
                    if result.returncode: raise RuntimeError('Physics process failed; see process.log')
                    from .validate import validate
                    validate(work,require_success=True)
                    if not args.physics_only:
                        command=[str(REPO/'scripts/python.sh'),'-m','envs.common.expert.render',str(work)]
                        with (work/'process.log').open('a') as log:
                            subprocess.run(command,cwd=REPO,stdout=log,stderr=subprocess.STDOUT,check=True)
                        validate(work,require_success=True)
                    # Keep the original work depth so USD relative references remain valid.
                    target.parent.mkdir(parents=True,exist_ok=True)
                    shutil.move(str(work),str(target)); successes+=1; break
                except (ValueError,RuntimeError,subprocess.CalledProcessError):
                    failed=out/'failed_attempts'/work.name; failed.parent.mkdir(exist_ok=True)
                    shutil.move(str(work),str(failed))
            else:
                atomic_json(out/'summary.json',dict(status='INCOMPLETE',successes=successes,
                    target=args.episodes,diagnostic=args.diagnostic))
                raise RuntimeError(f'No physically valid episode for {variant}; inspect failed_attempts')
            atomic_json(out/'summary.json',dict(status='RUNNING',successes=successes,
                target=args.episodes,diagnostic=args.diagnostic,elapsed_s=time.time()-started))
        atomic_json(out/'summary.json',dict(status='SUCCESS',successes=successes,
            target=args.episodes,diagnostic=args.diagnostic,elapsed_s=time.time()-started))
    return 0


if __name__=='__main__': raise SystemExit(main())
