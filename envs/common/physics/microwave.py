"""Passive hinge and latch, adapted from the supplied microwave mechanism model.

The task configuration supplies the measured edge-force peak and engagement
angle. Radians and SI efforts throughout this runtime module.
"""
import json
import math
from pathlib import Path
from envs.common.physics import smoothstep
from envs.common.physics.hinge import spring_damper_hold, viscous_damping
from envs.common.physics.engagement import engagement_resistance


def load_profile(cfg):
    profile = json.loads((Path(cfg['task']) / 'metadata/mechanism_profile.json').read_text())
    from .profiles import apply_overrides
    profile['door']['max_angle_rad'] = math.radians(cfg['door']['upper_deg'])
    profile['door']['closed_stop_compression_deg'] = cfg['door'].get('closed_stop_compression_deg', 0.)
    profile['latch_geometry'] = json.loads((Path(cfg['task']) / 'metadata/latch_geometry.json').read_text())
    profile['latch_control'] = cfg['latch']
    profile['door']['closing_peak_n'] = cfg['latch']['peak_edge_force_n']
    profile = apply_overrides(profile, cfg.get('physics', {}).get('parameters', {}))
    profile['door']['closing_peak_torque_nm'] = profile['door']['closing_peak_n'] * profile['door']['lever_arm_m']
    return profile


def hook_insertion(angle, profile):
    """Equivalent hook compression over the user-calibrated engagement range.

    Use the mesh tip's normal travel to shape progress from the configured entry angle to shut,
    scaled to the closed mesh penetration (17 mm). This is a reduced contact
    model, not literal mesh/slot overlap at every intermediate angle.
    """
    g = profile['latch_geometry']
    depths, rates = [], []
    engage = entry_angle(profile)
    for hook in g['hooks']:
        x, y, _ = hook['tip_local_m']
        start_y = -x * math.sin(engage) + y * math.cos(engage)
        full_depth = g['hinge_origin_m'][1] + y - g['slot_entry_y_m']
        scale = full_depth / (y - start_y)
        depth = (-x * math.sin(angle) + y * math.cos(angle) - start_y) * scale
        depths.append(max(0., depth))
        rates.append((x * math.cos(angle) + y * math.sin(angle)) * scale)
    return sum(depths) / len(depths), sum(rates) / len(rates)


def entry_angle(profile):
    """User-specified start of latch engagement, in opening-angle radians."""
    return math.radians(profile['latch_control']['engagement_angle_deg'])


def mesh_plane_entry_angle(profile):
    """Original front-plane approximation, retained only as a diagnostic."""
    g = profile['latch_geometry']
    x, y, _ = g['hooks'][0]['tip_local_m']
    return math.atan2(y, x) + math.asin((g['hinge_origin_m'][1] - g['slot_entry_y_m']) / math.hypot(x, y))


def latch_resistance(angle, velocity, profile):
    """Opening torque opposing hook insertion, calibrated at the remote door edge.

    The configured peak is the TOTAL force perpendicular to the far edge, not per hook.
    The two slot reactions use the effective compression arm of the contact model.
    """
    depth, axial_arm = hook_insertion(angle, profile)
    full_depth, _ = hook_insertion(0., profile)
    peak = profile['door']['closing_peak_torque_nm']
    damping_coeff = profile['latch_control']['resistance_damping_n_s_m']
    return engagement_resistance(depth, full_depth, velocity, axial_arm, peak, damping_coeff)


def closing_speed(angle, profile):
    """Blend into peg-style 3 mm/s pressing before the hook enters the slot."""
    ctl = profile['latch_control']
    blend = math.radians(ctl['approach_blend_deg'])
    weight = smoothstep((angle - entry_angle(profile)) / blend)
    slow = ctl['closing_edge_speed_m_s'] / profile['door']['lever_arm_m']
    return slow + weight * (ctl['free_closing_speed_rad_s'] - slow)


def door_passive(angle, velocity, latched, profile):
    h = profile['door']
    if latched:
        return spring_damper_hold(angle, velocity, h['latch_hold_stiffness_nm_rad'], h['latch_hold_damping_nm_s_rad'])
    spring = h['pop_open_torque_nm'] * max(0., 1. - angle / h['pop_open_range_rad'])
    # The pop-open spring is already part of the total measured edge resistance.
    ramp = max(0., latch_resistance(angle, velocity, profile) - spring)
    return spring + ramp + viscous_damping(velocity, h['hinge_damping_nm_s_rad'])


class ClosingController:
    """Velocity feedback with a force cap; never subtract the passive load.

    The integral builds pressing force as the hook spring resists insertion,
    analogous to low-speed peg pressing with a maximum measured contact load.
    """
    def __init__(self, profile):
        self.profile = profile
        self.integral = 0.

    def effort(self, angle, velocity, dt, latched=False):
        if latched:
            return 0.
        ctl = self.profile['latch_control']
        error = -closing_speed(angle, self.profile) - velocity
        limit = self.profile['door']['closing_peak_torque_nm']
        proposed = self.integral + ctl['velocity_integral_gain_nm_rad'] * error * dt
        raw = ctl['velocity_gain_nm_s_rad'] * error + proposed
        effort = min(0., max(-limit, raw))
        if raw == effort or (raw < -limit and error > 0) or (raw > 0 and error < 0):
            self.integral = proposed
        return effort


class DoorState:
    def __init__(self, cfg):
        self.cfg = cfg['door']
        self.profile = load_profile(cfg)
        self.latched = self.cfg['initial_deg'] == 0
        self.closed_time = 0.

    def update(self, angle, velocity, dt):
        if dt <= 0 or not all(math.isfinite(v) for v in (angle, velocity, dt)):
            raise ValueError('Finite state and positive dt required')
        h = self.profile['door']
        if angle <= h['relatch_angle_rad'] and velocity <= 0:
            self.latched = True
        closed = (abs(angle) <= math.radians(self.cfg['success_angle_deg'])
                  and abs(velocity) <= math.radians(self.cfg['success_speed_deg_s']))
        self.closed_time = self.closed_time + dt if closed and self.latched else 0.
        return door_passive(angle, velocity, self.latched, self.profile)

    @property
    def success(self):
        return self.closed_time + 1e-9 >= self.cfg['success_hold_s']
