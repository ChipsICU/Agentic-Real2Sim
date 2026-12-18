"""Shared unilateral Kelvin-Voigt normal contact law.

Both the peg_insertion real-recording identification (fitting z0, a damping
ratio and a stiffness scale against an externally supplied force peak) and
the reduced-rollout forward simulation (evaluating the calibrated law at
simulation rate) evaluate the same contact law. This module gives that one
formula a single definition so the two call sites cannot drift apart.
"""
import numpy as np

MODEL_NAME = "unilateral Kelvin-Voigt normal contact, F=max(k*delta+c*delta_dot,0)"


def contact_force(z0, z, zdot, stiffness, damping):
    """Normal contact force where ``z`` has penetrated past plane ``z0``.

    ``compression = max(z0-z, 0)``; ``compression_rate = -zdot`` (``zdot`` is
    the time derivative of ``z``, the same sign convention at both call
    sites). Returns ``max(stiffness*compression + damping*compression_rate, 0)``,
    forced to zero whenever there is no compression (``z >= z0``) even if the
    damping term alone would otherwise be positive. Accepts scalars or arrays.
    """
    compression = np.maximum(z0 - z, 0.)
    raw = compression * stiffness - zdot * damping
    return np.where(compression > 0, np.maximum(raw, 0.), 0.)
