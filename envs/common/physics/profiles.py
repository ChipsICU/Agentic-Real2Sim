"""Versioned physical parameters; the same fingerprint is used in every mode.

An identified parameter set is not automatically validated. Dataset release
requires independent dynamic and visual evidence bound to this fingerprint.
"""
import copy
import hashlib
import json
from pathlib import Path

MODEL_REVISION = 1


def validate_physics_config(cfg):
    import math
    physics = cfg['physics']
    if physics.get('model') not in ('axial_insertion','dry_friction_hinge','latch_hinge','contact_manipulation'):
        raise ValueError('Unknown physics.model')
    if not isinstance(physics.get('parameters'),dict):
        raise ValueError('physics.parameters must be an object')
    if physics.get('finger_collision_approximation','convexHull') not in ('convexHull','convexDecomposition'):
        raise ValueError('Unknown finger collision approximation')
    hz, fps = cfg.get('physics_hz'),cfg.get('control_hz')
    if type(hz) is not int or type(fps) is not int or fps<=0 or hz<fps or hz%fps:
        raise ValueError('Physics frequency must be a positive integer multiple of control frequency')
    # Reject NaN and infinity anywhere in the physical configuration.
    json.dumps(physics,allow_nan=False)
    for key,value in cfg.get('expert',{}).items():
        if key=='policy': continue
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<0:
            raise ValueError(f'Invalid expert parameter: {key}')
    if physics['model']=='contact_manipulation':
        p = physics['parameters']
        if p['mass_kg'] <= 0 or any(p[key] < 0 for key in
                ('gripper_friction', 'slide_friction_n', 'slide_damping_n_s_m')):
            raise ValueError('Invalid manipulation mass, friction or damping')
    if physics['model']=='axial_insertion':
        p=physics['parameters']
        if p['mass_kg']<=0 or p['entry_gap_m']<=0 or p['resistance_n']<0:
            raise ValueError('Invalid insertion mass, gap or resistance')
        if not 0<p.get('resistance_tilt_tolerance_deg',math.degrees(math.acos(.995)))<=30:
            raise ValueError('Insertion resistance tilt tolerance must lie in (0, 30] degrees')
        if type(p.get('implicit_static_friction', False)) is not bool:
            raise ValueError('implicit_static_friction must be boolean')
        from .insertion import InsertionResistance
        InsertionResistance([0, 0, 0], p['resistance_n'], gap_profile=p.get('resistance_gap_profile_m'))
        if 'gripper_friction' in p and (not isinstance(p['gripper_friction'],(int,float))
                                        or not math.isfinite(p['gripper_friction'])
                                        or p['gripper_friction']<0):
            raise ValueError('Invalid gripper friction')


def apply_overrides(base, overrides):
    result = copy.deepcopy(base)
    for key, value in overrides.items():
        if key not in result:
            raise ValueError(f'Unknown physical parameter: {key}')
        if isinstance(value, dict) and isinstance(result[key], dict):
            result[key] = apply_overrides(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def resolved_model(cfg):
    validate_physics_config(cfg)
    kind = cfg['physics']['model']
    if kind in ('axial_insertion', 'contact_manipulation'):
        parameters = dict(cfg['physics']['parameters'])
    elif kind == 'dry_friction_hinge':
        from .laptop import load_profile
        parameters = load_profile(cfg)
    elif kind == 'latch_hinge':
        from .microwave import load_profile
        parameters = load_profile(cfg)
    else:
        raise ValueError(f'Unknown physical model: {kind}')
    # Include solver, controller, robot and task assets: calibration cannot be
    # silently reused after changing any dynamics-affecting implementation.
    from envs.common.config import REPO
    files = list((REPO / 'envs/common/physics').glob('*.py'))
    files += list((REPO / 'envs/common/expert').glob('*.py'))
    files += list((REPO / 'envs/common/replay').glob('*.py'))
    files += [REPO / 'robots/split_aloha/assets/SplitAlohaPhysics.usdc']
    files += list((REPO/'envs/peg_insertion/expert').glob('*.py'))
    files += [REPO/'envs/common/kinematics.py']
    files += list((REPO/'envs'/cfg['task_name']).glob('*.py'))
    files += list((Path(cfg['task']) / 'model').rglob('*.usda'))
    hashes = {str(p.relative_to(REPO)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(files) if p.is_file()}
    return dict(revision=MODEL_REVISION, model=kind, parameters=parameters,
                finger_collision_approximation=cfg['physics'].get('finger_collision_approximation','convexHull'),
                physics_hz=cfg['physics_hz'], controller=cfg.get('expert', {}),
                layout=cfg.get('layout', {}),control_hz=cfg['control_hz'],
                dependencies=hashes)


def model_fingerprint(cfg):
    return hashlib.sha256(json.dumps(resolved_model(cfg), sort_keys=True).encode()).hexdigest()


def calibration_status(cfg):
    """Fail closed; an old fixture PASS or a fitted peak is not certification."""
    fingerprint = model_fingerprint(cfg)
    raw = cfg['physics'].get('validation_manifest')
    if not raw:
        return dict(ready=False, fingerprint=fingerprint, reason='No independent validation manifest')
    path = (Path(cfg['_source_config']).parent / raw).resolve()
    if not path.is_file():
        return dict(ready=False, fingerprint=fingerprint, reason=f'Missing validation manifest: {path}')
    report = json.loads(path.read_text())
    required = ('dynamic_robot_contact', 'visual_alignment')
    checks = report.get('checks', {})
    ready = (report.get('model_fingerprint') == fingerprint
             and all(checks.get(k) is True for k in required)
             and (checks.get('held_out_motion_validation') is True
                  or checks.get('held_out_force_validation') is True)
             and bool(report.get('evidence')))
    # Evidence itself is immutable, not just an unchecked list of filenames.
    for item in report.get('evidence', []):
        source = (path.parent / item['path']).resolve()
        ready &= source.is_file() and hashlib.sha256(source.read_bytes()).hexdigest() == item['sha256']
    return dict(ready=bool(ready), fingerprint=fingerprint,
                force_validated=bool(ready and checks.get('held_out_force_validation') is True),
                reason='Validated' if ready else 'Stale or incomplete independent validation')


def require_calibration(cfg):
    status = calibration_status(cfg)
    if not status['ready']:
        raise ValueError(status['reason'] + '; run diagnostic replay and validate the model before dataset collection')
    return status
