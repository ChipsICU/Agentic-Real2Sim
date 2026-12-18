"""Shared single-axis passive-hinge primitives.

close_laptop and close_microwave both model a single revolute joint carrying
a passive load, but their specific force laws differ (implicit dry friction
with gravity compensation for the laptop lid; an empirical spring/damper and
latch hold for the microwave door) -- they are not the same formula and are
not merged into one. What genuinely repeats across the two is lower-level:
computing a rigid body's own gravity torque about the hinge axis, taking one
implicit-Euler step of bounded Coulomb friction, and the plain linear
spring/damper terms. Each task composes these primitives into its own net
passive-torque law.
"""
import numpy as np


def gravity_torque(mass_kg, com_m, q, gravity_m_s2=9.80665):
    """Torque about the hinge x-axis from a rigid body's own weight.

    ``com_m`` is the body's center of mass in the link frame at q=0;
    rotation by `q` about x tips it from -y toward -z (the laptop lid's
    convention). Matches close_laptop's original scalar formula exactly
    when called with that task's lid mass/COM/gravity.
    """
    com_y, com_z = com_m[1], com_m[2]
    return -mass_kg * gravity_m_s2 * (-com_y * np.cos(q) - com_z * np.sin(q))


def implicit_dry_friction(velocity, external, dt, inertia_kg_m2, odd_resistance_nm, even_load_nm):
    """One implicit-Euler step of bounded Coulomb friction opposing motion.

    ``free`` is the velocity the hinge would reach from ``external`` and
    ``even_load_nm`` alone over this step; ``odd_resistance_nm`` then removes
    kinetic energy without crossing zero velocity (no overshoot into
    reversal). Returns the torque that produced that reduction -- the
    friction reaction alone. Callers add gravity/load torques separately.
    """
    free = velocity + (external - even_load_nm) * dt / inertia_kg_m2
    next_velocity = np.sign(free) * np.maximum(0., np.abs(free) - odd_resistance_nm * dt / inertia_kg_m2)
    return (next_velocity - free) * inertia_kg_m2 / dt


def viscous_damping(velocity, damping_nm_s_rad):
    """Linear viscous damping torque, -c*velocity."""
    return -damping_nm_s_rad * velocity


def spring_damper_hold(angle, velocity, stiffness_nm_rad, damping_nm_s_rad):
    """Linear spring+damper torque holding a hinge at angle=0."""
    return -stiffness_nm_rad * angle + viscous_damping(velocity, damping_nm_s_rad)


def required_hinge_effort(acceleration, inertia, even_load, odd_resistance, velocity):
    """External torque balancing an effective constant load and dry friction."""
    return inertia * np.asarray(acceleration) + even_load + odd_resistance * np.sign(velocity)
