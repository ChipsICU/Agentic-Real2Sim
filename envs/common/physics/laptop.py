"""Effective dry-friction hinge, shared by replay, fixtures and experts."""
import json
import math
import numpy as np
from pathlib import Path
from .hinge import gravity_torque as _gravity_torque, implicit_dry_friction


def load_profile(cfg):
    from .profiles import apply_overrides
    profile = json.loads((Path(cfg['task'])/'metadata/physical_properties.json').read_text())
    # The imported effective-load prior canceled native gravity completely.
    # A replay may instead identify a physical friction hinge where gravity
    # increasingly assists closing as the lid becomes horizontal.
    profile['gravity_compensation_fraction']=1.
    profile['static_friction_multiplier']=1.
    profile['resistance_angle_profile_deg_nm']=[]
    profile=apply_overrides(profile, cfg.get('physics', {}).get('parameters', {}))
    if not 0<=profile['gravity_compensation_fraction']<=1:
        raise ValueError('Laptop gravity compensation fraction must lie in [0, 1]')
    if profile['static_friction_multiplier']<1:
        raise ValueError('Static hinge friction cannot be below kinetic friction')
    points=profile['resistance_angle_profile_deg_nm']
    if points:
        points=np.asarray(points,dtype=float)
        if points.ndim!=2 or points.shape[1]!=2 or not np.isfinite(points).all() or np.any(np.diff(points[:,0])<=0) or np.any(points[:,1]<0):
            raise ValueError('Hinge resistance profile requires increasing finite angles and nonnegative torques')
    return profile


def gravity_torque(q, profile):
    mass=profile['links']['lid']['mass_kg']; com=profile['links']['lid']['com_m']
    return _gravity_torque(mass, com, q, profile['gravity_m_s2'])


def passive_torque(q, velocity, external, dt, profile):
    """Dry friction and load with an explicit native-gravity calibration fraction."""
    inertia=profile['hinge_inertia_kg_m2']; odd=profile['effective_odd_resistance_nm']['nominal']
    if profile.get('resistance_angle_profile_deg_nm'):
        points=np.asarray(profile['resistance_angle_profile_deg_nm'])
        odd=float(np.interp(math.degrees(q),points[:,0],points[:,1]))
    even=profile['effective_even_load_nm']['nominal']
    fraction=profile.get('gravity_compensation_fraction',1.)
    gravity=gravity_torque(q,profile)
    limit=odd*profile.get('static_friction_multiplier',1.) if abs(velocity)<.015 else odd
    friction=implicit_dry_friction(velocity, external+(1.-fraction)*gravity, dt, inertia, limit, even)
    return -even-fraction*gravity+friction
