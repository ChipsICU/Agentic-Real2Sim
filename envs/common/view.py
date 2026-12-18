"""Shared third-person RGB camera and operator viewport, separate from RGB-D sensors."""

import numpy as np
from pxr import Gf, UsdGeom

CAMERA_PATH = "/World/Overview"
DEFAULT_VIEW = {
    "eye_m": [-0.0285163546446148, -0.42961637730436164, 1.9998647775791354],
    "target_m": [-0.028300791519890633, -0.16099849567067925, 1.0366179830351996],
    "focal_length_mm": 30.0,
}


def create_overview(stage, settings=None):
    settings = DEFAULT_VIEW | (settings or {})
    if "world_from_usd_camera" in settings:
        # Gf/USD use row-vector matrices. Keep the exact UI camera frame,
        # including roll, instead of reconstructing it with a look-at.
        matrix = np.asarray(settings["world_from_usd_camera"], dtype=float)
        if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
            raise ValueError("Overview camera transform must be a finite 4x4 matrix")
        pose = Gf.Matrix4d(matrix.tolist())
    else:
        eye = np.asarray(settings["eye_m"], dtype=float)
        target = np.asarray(settings["target_m"], dtype=float)
        pose = (
            Gf.Matrix4d()
            .SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1))
            .GetInverse()
        )
    camera = UsdGeom.Camera.Define(stage, CAMERA_PATH)
    camera.ClearXformOpOrder()
    camera.AddTransformOp().Set(pose)
    camera.CreateHorizontalApertureAttr(float(settings.get("horizontal_aperture_mm", 36.0)))
    camera.CreateVerticalApertureAttr(float(settings.get("vertical_aperture_mm", 20.25)))
    camera.CreateFocalLengthAttr(float(settings["focal_length_mm"]))
    camera.CreateHorizontalApertureOffsetAttr(float(settings.get("horizontal_aperture_offset_mm", 0.0)))
    camera.CreateVerticalApertureOffsetAttr(float(settings.get("vertical_aperture_offset_mm", 0.0)))
    camera.CreateClippingRangeAttr(Gf.Vec2f(*settings.get("clipping_range_m", [0.05, 100.0])))
    data = dict(stage.GetRootLayer().customLayerData)
    data["cameraSettings"] = {"boundCamera": CAMERA_PATH}
    stage.GetRootLayer().customLayerData = data


def activate_overview():
    from omni.kit.viewport.utility import get_active_viewport

    viewport = get_active_viewport()
    if viewport is not None:
        viewport.camera_path = CAMERA_PATH


def keep_window_open(app, bindings=None):
    """Pump window events without advancing physics until the user closes it."""
    from isaacsim.core.rendering_manager import RenderingManager
    import omni.timeline

    if bindings is None:
        import omni.usd
        from robots.split_aloha.attachments import CableBindings

        bindings = CableBindings(omni.usd.get_context().get_stage())
    print(
        "Viewer ready. Close the window or press Ctrl+C in the terminal to exit.",
        flush=True,
    )
    try:
        while app.is_running():
            if omni.timeline.get_timeline_interface().is_playing():
                app.update()
            bindings.update()
            RenderingManager.render()
    except KeyboardInterrupt:
        pass
