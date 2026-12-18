"""Optional task load, separate from envs.peg_insertion.expert actions and from immutable USD assets.

An uncalibrated, axial Coulomb insertion resistance. The static socket takes the
reaction. It neither moves the plug nor assists downward motion. A zero limit
reproduces only the contacts in the supplied assets.
"""

import numpy as np


class InsertionResistance:
    def __init__(self, goal, force_n, mass_kg=0.04, entry_gap_m=0.0105, physics_hz=240,
                 implicit_static=False, gap_profile=None):
        self.goal = np.array(goal)
        self.limit = float(force_n)
        self.mass = mass_kg
        self.entry_gap = entry_gap_m
        self.physics_hz = physics_hz
        self.implicit_static = implicit_static
        self.gap_profile = np.asarray(gap_profile if gap_profile is not None else [], dtype=float)
        if self.gap_profile.size and (
            self.gap_profile.ndim != 2 or self.gap_profile.shape[1] != 2
            or not np.isfinite(self.gap_profile).all()
            or np.any(np.diff(self.gap_profile[:, 0]) <= 0)
            or np.any(self.gap_profile[:, 1] < 0)
        ):
            raise ValueError('Insertion gap profile needs increasing gaps and nonnegative force multipliers')

    def force(self, position, velocity, contact_force, upright=True):
        gap = position[2] - self.goal[2]
        if (
            self.limit <= 0
            or not upright
            or np.linalg.norm(position[:2] - self.goal[:2]) > 0.002
            or not -0.001 < gap < self.entry_gap
        ):
            return np.zeros(3)
        # Implicit Coulomb friction: cancel the predicted free velocity if the
        # required impulse fits the static limit, otherwise slide at the limit.
        # Use the complete one-step impulse, including small upward rebounds.
        # Dropping resistance on every rebound lets a loaded plug ratchet down
        # under gravity even when its external load is below the static limit.
        # A seated contact may unload after passing the spring's peak. This is
        # a spatial friction law, never a prescribed displacement or time force.
        limit = self.limit
        if self.gap_profile.size:
            limit *= float(np.interp(gap, self.gap_profile[:, 0], self.gap_profile[:, 1]))
        upward = np.clip(
            self.mass * 9.81
            - contact_force[:, 2].sum()
            - (1. if self.implicit_static else .5) * self.mass * self.physics_hz * velocity[2],
            -limit if self.implicit_static else 0.,
            limit,
        )
        if not self.implicit_static and velocity[2]>0.:
            upward=0.
        return np.array([0.0, 0.0, upward])

    def apply(self, body, position, velocity, contact_force, upright=True):
        force = self.force(position, velocity, contact_force, upright)
        body.apply_forces(force[None], local_frame=False)
        return force
