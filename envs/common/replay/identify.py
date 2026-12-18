"""Prepare visual/contact geometry once, then fit independent forward trials."""
import json
from pathlib import Path
import numpy as np
from envs.common.config import REPO
from envs.common.parallel import completed_jobs, run_process
from envs.common.physics.trajectory import candidates, trajectory_loss
from envs.common.expert.interface import task_config
from .observations import write_json
from .preparation import portable_config
from .force import peak_constraint


def evaluate_trial(target, cfg):
    trial = {}
    if (target/'report.json').is_file():
        report = json.loads((target/'report.json').read_text())
        trial.update(completed_physics_steps=report.get('completed_physics_steps', 0),
                     status=report['status'])
    try:
        with np.load(target/'observations.npz') as obs, np.load(target/'trajectory.npz') as sim:
            key = 'angle_rad' if 'angle_rad' in obs else 'position_m'
            predicted = sim['object_angle_rad' if key == 'angle_rad' else 'object_position_m']
            for held, name in ((False, 'fit_rmse'), (True, 'temporal_holdout_rmse')):
                loss = trajectory_loss(sim['time_s'], predicted, obs['time_s'], obs[key], held)
                trial[name] = loss if np.isfinite(loss) else None
            # Normalize different units before combining motion and force errors.
            scale = np.deg2rad(3.) if key == 'angle_rad' else .005
            score = trial['fit_rmse']/scale if trial['fit_rmse'] is not None else None
            protocol=cfg.get('replay',{}).get('validation_protocol','recorded_timing')
            if protocol=='recorded_timing':
                # Annotated object tracks are diagnostics, not a time target.
                validation=report.get('replay_validation',{})
                error=validation.get('metrics',{}).get('recorded_joint_rmse_rad')
                complete=validation.get('checks',{}).get('full_source_duration',False)
                score=error/.05 if error is not None and complete else None
            constraint = cfg.get('replay', {}).get('force_calibration')
            if constraint:
                force = peak_constraint(cfg, sim['time_s'], sim['robot_contact_force_world_n'],
                                        sim['robot_contact_torque_world_nm'] if 'robot_contact_torque_world_nm' in sim else None)
                trial['force_validation'] = force
                if score is not None:
                    score += force['absolute_error_n']/force['tolerance_n'] if force['complete_window'] else float('inf')
            trial['objective'] = score if score is not None and np.isfinite(score) else None
    except (FileNotFoundError, KeyError, ValueError) as error:
        trial['error'] = str(error)
    return trial


def run(args):
    output = args.output.resolve()
    if not any(output.is_relative_to(REPO/f'data/{folder}') for folder in ('validation','replays')):
        raise ValueError('Replay identification must use a new directory under data/validation or data/replays')
    if args.max_steps is not None:
        raise ValueError('Identification requires the complete recording; --single-rollout allows truncated diagnostics')
    workers = getattr(args, 'workers', 2)
    cpu_threads = getattr(args, 'cpu_threads', 4)
    if workers < 1 or cpu_threads < 1:
        raise ValueError('workers and cpu-threads must be positive')
    output.mkdir(parents=True, exist_ok=True)
    if any(p.name != 'process.log' for p in output.iterdir()):
        raise ValueError('Replay identification output must be new or empty')
    cfg = task_config(args.task, args.config, args.variant)
    base = [str(REPO/'scripts/python.sh'), '-m', 'envs.common.expert.episode',
            '--task', args.task, '--mode', 'replay', '--cpu-threads', str(cpu_threads)]
    if args.variant:
        base += ['--variant', args.variant]
    if args.source:
        base += ['--source', str(args.source.resolve())]
    preparation = output/'preparation'
    command = base + ['--prepare-only', '--output', str(preparation)]
    if args.config:
        command += ['--config', str(args.config.resolve())]
    print('PREPARE_REPLAY', args.task, flush=True)
    process = run_process(command, output/'preparation.log', cwd=REPO, cpu_threads=cpu_threads)
    execution = dict(workers=workers, cpu_threads=cpu_threads, preparation_process=process,
                     geometry_reused=True, backend='independent_isaacsim_processes')
    if process['returncode'] != 0:
        result = dict(status='FAIL', trials=[], parameters_identified=False, execution=execution,
                      reason='Visual/contact preparation failed; inspect preparation.log')
        write_json(output/'identification.json', result)
        return result
    cfg = task_config(args.task, preparation/'prepared_config.json', args.variant)
    cfg.setdefault('replay', {})['prepared_observations'] = str(preparation)
    path, bounds, choices = candidates(cfg)
    trials = []
    for index, (value, candidate) in enumerate(choices):
        write_json(output/f'candidate_{index}.json', portable_config(candidate))
    def forward(job):
        index, (value, candidate) = job
        target = output/f'trial_{index}'
        cmd = base + ['--single-rollout', '--config', str(output/f'candidate_{index}.json'),
                      '--output', str(target)]
        print('IDENTIFY', args.task, index+1, '/', len(choices), '.'.join(path), value, flush=True)
        process = run_process(cmd, output/f'trial_{index}.log', cwd=REPO, cpu_threads=cpu_threads)
        return dict(index=index, value=value, returncode=process['returncode'], process=process,
                    output=target.name, **evaluate_trial(target, candidate))
    for _, trial in completed_jobs(forward, list(enumerate(choices)), workers):
        trials.append(trial)
        trials.sort(key=lambda row: row['index'])
        write_json(output/'identification.json', dict(status='FITTING', trials=trials, execution=execution))
        print('IDENTIFY_DONE', args.task, trial['index'], trial.get('status', 'ERROR'), flush=True)
    eligible = [t for t in trials if t['returncode'] == 0 and t.get('objective') is not None]
    if not eligible:
        diagnostic = max(trials, key=lambda t: t.get('completed_physics_steps', 0))
        result = dict(status='FAIL', trials=trials, parameters_identified=False, execution=execution,
                      diagnostic_trial=diagnostic['output'],
                      reason='No complete forward physics trial; partial trajectories cannot calibrate a model')
        write_json(output/'identification.json', result)
        return result
    best = min(eligible, key=lambda t: (t['status']!='SUCCESS', t['objective'], t['index']))
    selected = choices[best['index']][1]
    final = json.loads((output/best['output']/'report.json').read_text())
    response_span = max(t['objective'] for t in eligible)-min(t['objective'] for t in eligible)
    physics_observable = cfg.get('replay',{}).get('force_calibration') or cfg.get('replay',{}).get('validation_protocol')=='measured_visual_track'
    identifiable = bool(physics_observable and len(eligible) > 1 and response_span > 1e-5)
    accepted = final['status'] == 'SUCCESS' and final['replay_validation']['status'] == 'PASS'
    config_name = ('fitted_config.json' if identifiable else 'replay_config.json') if accepted else 'candidate_config.json'
    profile = portable_config(selected)
    profile['replay']['frozen'] = True
    write_json(output/config_name, profile)
    result = dict(status='PASS' if accepted else 'FAIL', selected_trial=best['output'],
        parameter_path=path, parameter_bounds=bounds, parameter_value=best['value'], trials=trials,
        shared_config=config_name, parameters_identified=identifiable, execution=execution,
        candidate_loss_span=response_span, independent_force_validated=False,
        objective='Recorded joint RMSE / 0.05 rad (or measured visual track when explicitly enabled) + supplied force peak error / force tolerance',
        identifiability='Only force or explicitly measured object tracks identify resistance; successful playback alone does not. Other coefficients remain priors.',
        holdout_scope='Every fifth annotation retained as a diagnostic; not an independent recording.',
        validation=final['replay_validation'])
    write_json(output/'identification.json', result)
    print('IDENTIFICATION_RESULT', result['status'], best['output'], flush=True)
    return result
