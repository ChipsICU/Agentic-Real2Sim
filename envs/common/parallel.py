"""Bounded scheduling of independent simulator processes (never shared Kit state)."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import subprocess
import time


def completed_jobs(function, jobs, workers):
    """Yield (input index, result) as jobs finish; leave ordering to the caller."""
    if workers < 1:
        raise ValueError('workers must be positive')
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(function, job): i for i, job in enumerate(jobs)}
        for future in as_completed(futures):
            yield futures[future], future.result()


def run_process(command, log, *, cwd, cpu_threads=4):
    """Each child owns its SimulationApp and log; bound CPU oversubscription too."""
    if cpu_threads < 1:
        raise ValueError('cpu_threads must be positive')
    env = os.environ.copy()
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                'PXR_WORK_THREAD_LIMIT', 'PIPER_SIM_CPU_THREADS'):
        env[key] = str(cpu_threads)
    started = time.time()
    clock = time.monotonic()
    with log.open('w') as stream:
        try:
            result = subprocess.run([str(x) for x in command], cwd=cwd, env=env,
                                    stdout=stream, stderr=subprocess.STDOUT)
            returncode = result.returncode
        except OSError as error:
            stream.write(f'Failed to start process: {error}\n')
            returncode = -1
    finished = time.time()
    return dict(returncode=returncode, started_at_unix_s=started,
                finished_at_unix_s=finished, elapsed_s=time.monotonic()-clock,
                command=[str(x) for x in command], log=str(log), cpu_threads=cpu_threads)
