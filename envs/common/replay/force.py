"""Recorded insertion peak constraints, separate from independent force validation."""
import numpy as np


def peak_constraint(cfg, times, robot_forces, robot_torques=None):
    settings = cfg.get('replay', {}).get('force_calibration')
    if not settings:
        return None
    target = float(settings['peak_n'])
    tolerance = float(settings.get('relative_tolerance', .1)) * target
    start, end = settings['window_frames']
    axis = np.asarray(settings.get('axis_world', [0., 0., -1.]), dtype=float)
    if (not np.isfinite(target) or target <= 0 or not np.isfinite(tolerance) or tolerance <= 0
            or not 0 <= start < end or axis.shape != (3,)
            or not np.isfinite(axis).all() or np.linalg.norm(axis) < 1e-12):
        raise ValueError('Invalid replay force calibration constraint')
    start, end = np.asarray([start, end]) / cfg['control_hz']
    times = np.asarray(times)
    mask = (times >= start) & (times <= end)
    complete = times[0] <= start and times[-1] + 1e-6 >= end
    quantity = settings.get('quantity','axial_force')
    if quantity == 'edge_normal_force':
        hinge_axis=np.asarray(settings['hinge_axis_world'],dtype=float)
        lever=float(settings['lever_arm_m'])
        if lever<=0 or not np.isfinite(lever) or hinge_axis.shape!=(3,) or not np.isfinite(hinge_axis).all() or np.linalg.norm(hinge_axis)<1e-12:
            raise ValueError('Invalid hinge axis or edge lever arm')
        if robot_torques is None:
            raise ValueError('Edge normal force requires the robot contact torque about the hinge')
        signal=-np.asarray(robot_torques)@(hinge_axis/np.linalg.norm(hinge_axis))/lever
    elif quantity == 'axial_force':
        signal=np.asarray(robot_forces) @ (axis / np.linalg.norm(axis))
    else:
        raise ValueError(f'Unknown force quantity: {quantity}')
    peak = float(np.maximum(signal[mask], 0).max()) if mask.any() else None
    error = abs(peak-target) if peak is not None else None
    global_index = int(np.argmax(signal))
    outside = ~mask
    return dict(status='PASS' if complete and error is not None and error <= tolerance else 'FAIL',
                target_peak_n=target, simulated_peak_n=peak, absolute_error_n=error,
                tolerance_n=tolerance, complete_window=bool(complete),
                window_frames=settings['window_frames'],
                full_trajectory_peak_n=float(max(signal[global_index], 0.)),
                full_trajectory_peak_time_s=float(times[global_index]),
                outside_window_peak_n=float(np.maximum(signal[outside], 0).max()) if outside.any() else None,
                source=settings.get('source', 'user_provided_peak'),
                independent_force_validated=False,
                quantity=quantity,
                scope='Robot contact load in the recorded window; hinge torque divided by edge lever arm for door force')
