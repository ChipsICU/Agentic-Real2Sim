"""Shared physical models reused across task physics/force modules."""
import numpy as np


def smoothstep(t):
    """Cubic smoothstep: clamps to [0,1], then t*t*(3-2*t) (zero slope at both ends).

    Repeats, with the input already clamped by the caller or clamped here
    for free, across close_laptop's contact-onset/withdrawal blending,
    close_microwave's latch-engagement and closing-speed ramps, and
    peg_insertion's grasp/release payload-weight ramp.
    """
    t = np.clip(t, 0., 1.)
    return t * t * (3. - 2. * t)
