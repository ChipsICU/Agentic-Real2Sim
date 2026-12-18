"""Shared progressive-engagement resistance model.

A mechanism part travels into engagement (e.g. the microwave door's two
latch hooks sliding into their slots) against a load that ramps smoothly
from zero at first contact to a calibrated peak at full insertion, plus a
velocity-proportional damping term capped by that same peak. This is kept
separate from envs.common.physics.contact's unilateral spring/damper law:
that one is a continuous normal-contact force driven by penetration depth
with no fixed "full travel" scale; this one is a bounded 0->1 progress
ramp over a known total travel, specific to graded engagement features.
"""
from . import smoothstep


def engagement_resistance(depth, full_depth, velocity, axial_arm, peak, damping_coeff):
    """Opposing load ramping smoothly from 0 to ``peak`` as insertion proceeds.

    ``depth``/``full_depth`` give travel fraction (0 at first contact, 1 at
    full insertion); withdrawal (``velocity>0`` in the caller's convention,
    i.e. moving back out of engagement) and ``depth<=0`` (not yet touching)
    both yield zero. The velocity-proportional damping term adds to, and is
    capped by, the ramped peak -- it can only increase resistance toward
    ``peak``, never beyond it.
    """
    if depth <= 0 or velocity > 0:
        return 0.
    fraction = min(1., depth / full_depth)
    ramp = smoothstep(fraction)
    damping = damping_coeff * max(0., -velocity * axial_arm) * axial_arm
    return min(peak, peak * ramp + damping)
