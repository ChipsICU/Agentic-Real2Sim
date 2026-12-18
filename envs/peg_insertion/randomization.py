"""Seeded reset-only task placement, with visibility and reachability rejection.

Source USD layers stay unchanged. The policy cannot call any of these setters.
"""

from dataclasses import dataclass, asdict
import json
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import UsdGeom, Usd
from .scene import matrix, transform, ROOT, PLUG
from .paths import ROBOT_XML
from robots.split_aloha.cameras import camera_path, read_intrinsics


@dataclass(frozen=True)
class TaskRequest:
    seed: int
    arm: str
    holder_slot: int
    outlet: int
    jitter_m: float = 0.003


def pose(xyz, rotation):
    result = np.eye(4)
    result[:3, :3] = rotation
    result[:3, 3] = xyz
    return result


def visible(stage, points, margin=12):
    """Require complete object bounds inside both front RGB and depth images."""
    from robots.split_aloha.cameras import CAMERA_SETTINGS

    report = {}
    for stream in ("color", "depth"):
        camera = UsdGeom.Camera.Get(stage, camera_path(stage, "camera_f", stream))
        world = matrix(stage, str(camera.GetPath()))
        fx, fy, cx, cy = read_intrinsics(camera)
        local = (np.linalg.inv(world) @ np.c_[points, np.ones(len(points))].T).T[:, :3]
        uv = local[:, :2] / -local[:, 2, None] * [fx, -fy] + [cx, cy]
        size = CAMERA_SETTINGS["camera_f"][stream]
        good = (
            (local[:, 2] < 0)
            & (uv[:, 0] > margin)
            & (uv[:, 0] < size["width"] - margin)
            & (uv[:, 1] > margin)
            & (uv[:, 1] < size["height"] - margin)
        )
        report[stream] = dict(
            all_bounds_visible=bool(good.all()),
            min_uv=uv.min(0).tolist(),
            max_uv=uv.max(0).tolist(),
        )
    return all(row["all_bounds_visible"] for row in report.values()), report


def object_bounds(stage):
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    points = []
    for path in ("/World/Task/Holder", "/World/Task/Socket/Housing", PLUG):
        box = cache.ComputeWorldBound(stage.GetPrimAtPath(path)).ComputeAlignedBox()
        lo, hi = np.array(box.GetMin()), np.array(box.GetMax())
        points.extend(
            [
                [x, y, z]
                for x in (lo[0], hi[0])
                for y in (lo[1], hi[1])
                for z in (lo[2], hi[2])
            ]
        )
    return np.asarray(points)


def apply_randomization(stage, request):
    from envs.peg_insertion.expert.kinematics import ArmIK

    if (
        request.arm not in ("LeftArm", "RightArm")
        or request.holder_slot not in (0, 1)
        or request.outlet not in (1, 2, 3, 4)
    ):
        raise ValueError("Invalid randomized task request")
    rng = np.random.default_rng(request.seed)
    left = request.arm == "LeftArm"
    # Point the long lead toward the far side for the two transverse outlets.
    yaw = 180 if request.outlet in (2, 3) else (0 if left else 180)
    target_R = Rotation.from_euler("z", yaw, degrees=True).as_matrix()
    plug_R = target_R @ Rotation.from_euler("z", 180, degrees=True).as_matrix()
    grip_R = target_R @ np.diag([1.0, -1.0, -1.0])
    original_socket = matrix(stage, "/World/Task/Socket")
    outlet_local = np.linalg.inv(original_socket) @ matrix(
        stage, f"/World/Task/Socket/Outlet{request.outlet}"
    )
    socket_R = target_R @ outlet_local[:3, :3].T
    holder_R = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    holder_slot_local = np.array(
        [-0.04 if request.holder_slot == 0 else 0.04, 0.0, 0.02]
    )
    plug_x = 0.20 if request.outlet == 4 else 0.17
    nominal_plug = np.array(
        [-plug_x if left else plug_x, -0.07 if request.holder_slot == 0 else 0.01, 0.79]
    )
    nominal_goal = np.array([0.005 if left else -0.005, -0.037, 0.802])
    pickup_R = grip_R.copy()
    reference = json.loads(
        stage.GetRootLayer().customLayerData.get("referenceTaskLayout", "null")
    )
    if reference and left:
        # Select the real outlet frame without rotating or recentering the strip.
        socket_R = original_socket[:3, :3]
        holder_R = Rotation.from_euler("z", reference.get("holder_yaw_deg", 90), degrees=True).as_matrix()
        target_R = socket_R @ outlet_local[:3, :3]
        if request.outlet in (2, 3):
            # Parallel blades also mate after a half turn. Use the -90 degree
            # hand orientation to avoid crossing the wrist's +/-pi stop.
            target_R = target_R @ Rotation.from_euler(
                "z", 180, degrees=True
            ).as_matrix()
        # The two holder slots have a fixed blade direction. Rotate in the air
        # for transverse outlets instead of spawning blades across the slot.
        plug_R = Rotation.from_euler("z", 180, degrees=True).as_matrix()
        pickup_R = np.diag([1.0, -1.0, -1.0])
        grip_R = target_R @ np.diag([1.0, -1.0, -1.0])
        nominal_plug = (
            np.asarray(reference["holder_translation_m"]) + holder_R @ holder_slot_local
        )
        nominal_goal = (
            np.asarray(reference["socket_translation_m"]) + socket_R @ outlet_local[:3, 3]
        )
    reason = ""
    for trial in range(200):
        plug = (
            nominal_plug
            + np.r_[rng.uniform(-request.jitter_m, request.jitter_m, 2), 0.0]
        )
        goal = (
            nominal_goal
            + np.r_[rng.uniform(-request.jitter_m, request.jitter_m, 2), 0.0]
        )
        holder = pose(plug - holder_R @ holder_slot_local, holder_R)
        socket = pose(goal - socket_R @ outlet_local[:3, 3], socket_R)
        transform(stage, "/World/Task/Holder", holder)
        transform(stage, "/World/Task/Socket", socket)
        transform(stage, PLUG, pose(plug, plug_R), reset=True)
        points = object_bounds(stage)
        camera_good, camera_report = visible(stage, points)
        if (
            not camera_good
            or (abs(points[:, 0]) > 0.48).any()
            or (abs(points[:, 1]) > 0.28).any()
        ):
            reason = str(camera_report)
            continue
        # Keep holder and outlet assembly apart in the tabletop plane.
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
        boxes = [
            cache.ComputeWorldBound(stage.GetPrimAtPath(p)).ComputeAlignedBox()
            for p in ("/World/Task/Holder", "/World/Task/Socket/Housing")
        ]
        low = [np.array(b.GetMin())[:2] for b in boxes]
        high = [np.array(b.GetMax())[:2] for b in boxes]
        if not np.any((high[0] + 0.012 < low[1]) | (high[1] + 0.012 < low[0])):
            reason = "holder/socket overlap"
            continue
        ik = ArmIK(
            ROBOT_XML, matrix(stage, ROOT + f"/Lift/{request.arm}/Piper/base_link")
        )
        try:
            for point, offset, rotation in [
                (plug + [0, 0, 0.158], None, pickup_R),
                (plug + [0, 0, 0.048], None, pickup_R),
                (plug + [0, 0, 0.148], None, pickup_R),
                (goal + [0, 0, 0.148], None, grip_R),
                (goal + [0, 0, 0.058], None, grip_R),
                (goal + [0, 0, 0.085], [0, 0, 0.13503], grip_R),
                (goal + [0, 0, 0.04], [0, 0, 0.13503], grip_R),
                (goal + [0, 0, 0.12], [0, 0, 0.13503], grip_R),
            ]:
                ik.solve(point, rotation, offset)
            # Validate the same smooth air transfer used by the controller.
            delta = Rotation.from_matrix(grip_R @ pickup_R.T).as_rotvec()
            for t in np.linspace(0, 1, 21):
                point = (1 - t) * (plug + [0, 0, 0.148]) + t * (goal + [0, 0, 0.148])
                ik.solve(point, Rotation.from_rotvec(t * delta).as_matrix() @ pickup_R)
        except RuntimeError as error:
            reason = str(error)
            continue
        from .power_cable import update as update_power_cable

        update_power_cable(stage)
        return dict(
            **asdict(request),
            layout="reference_photo" if reference and left else "arm_reachable",
            proposal=trial,
            plug_position_m=plug.tolist(),
            goal_position_m=goal.tolist(),
            plug_rotation=plug_R.tolist(),
            pickup_rotation=pickup_R.tolist(),
            grip_rotation=grip_R.tolist(),
            holder_world=holder.tolist(),
            socket_world=socket.tolist(),
            front_visibility=camera_report,
        )
    raise RuntimeError(
        f"No visible, separated and reachable layout for {request}: {reason}"
    )
