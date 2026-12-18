"""Reproducible tabletop registration in a calibrated external camera."""
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def fit_table(overview, near_corners_px):
    """Fit world xy/yaw, with fixed 1 x .6 m workbench and .77 m top.

    Input corners are the left/right endpoints of the near tabletop edge.
    They constrain placement, not independent camera or dimensional accuracy.
    """
    camera = np.asarray(overview['world_from_usd_camera']).T
    rotation = camera[:3, :3] @ np.diag([1, -1, -1])
    focal = overview['focal_length_mm'] * 1280 / overview['horizontal_aperture_mm']
    corners = np.array([[-.5, -.3, .77], [.5, -.3, .77]])
    def residual(parameters):
        x, y, yaw = parameters
        world = corners @ Rotation.from_euler('z', yaw).as_matrix().T + [x, y, 0]
        points = (world-camera[:3, 3]) @ rotation
        pixels = points[:, :2] / points[:, 2, None] * focal + [640, 360]
        return (pixels-np.asarray(near_corners_px)).ravel()
    fit = least_squares(residual, [0., 0., 0.])
    return dict(translation_m=[*fit.x[:2].tolist(), 0.],
                yaw_deg=float(np.rad2deg(fit.x[2])),
                rms_px=float(np.sqrt(np.mean(fit.fun**2))))
