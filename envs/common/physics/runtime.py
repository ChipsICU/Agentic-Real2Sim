"""Stateful passive mechanisms, independent of replay or expert policy."""
import numpy as np
from .laptop import load_profile as laptop_profile, passive_torque
from .microwave import DoorState


def apply_body_properties(stage, root, profile, names):
    """Apply resolved masses/inertias to the composition, never to source assets."""
    from pxr import UsdPhysics, Gf
    for key, suffix in names.items():
        data=profile['links'][key]
        api=UsdPhysics.MassAPI.Apply(stage.GetPrimAtPath(root+'/'+suffix))
        inertia=list(data['inertia_diagonal_kg_m2'])
        if key=='lid' and 'hinge_inertia_kg_m2' in profile:
            com=data['com_m']
            inertia[0]=profile['hinge_inertia_kg_m2']-data['mass_kg']*(com[1]**2+com[2]**2)
        if data['mass_kg']<=0 or min(inertia)<=0:
            raise ValueError('Mass and central principal inertias must be positive')
        api.CreateMassAttr(float(data['mass_kg']))
        api.CreateCenterOfMassAttr(Gf.Vec3f(*data['com_m']))
        api.CreateDiagonalInertiaAttr(Gf.Vec3f(*inertia))


class HingeMechanism:
    def __init__(self, cfg):
        self.kind = cfg['physics']['model']
        self.state = DoorState(cfg) if self.kind == 'latch_hinge' else None
        self.profile = self.state.profile if self.state else laptop_profile(cfg)

    def effort(self, angle, velocity, external, dt):
        if self.state:
            return self.state.update(angle, velocity, dt)
        return float(passive_torque(angle, velocity, external, dt, self.profile))


def contact_wrench(forces, points, normals, counts, starts, origin, friction=None):
    """Sum solver contact forces about a world-space origin (SI units)."""
    force, moment = np.zeros(3), np.zeros(3)
    for count, start in zip(np.asarray(counts).ravel(), np.asarray(starts).ravel()):
        selection = slice(int(start), int(start + count))
        f = np.asarray(forces)[selection].reshape(-1, 1) * np.asarray(normals)[selection]
        force += f.sum(axis=0)
        moment += np.cross(np.asarray(points)[selection] - origin, f).sum(axis=0)
    if friction is not None:
        tangents, points, counts, starts = friction
        for count, start in zip(np.asarray(counts).ravel(), np.asarray(starts).ravel()):
            selection = slice(int(start), int(start + count))
            f = np.asarray(tangents)[selection]
            force += f.sum(axis=0)
            moment += np.cross(np.asarray(points)[selection] - origin, f).sum(axis=0)
    return force, moment
