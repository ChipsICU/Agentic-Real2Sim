"""Bind original Piper accessories to measured link poses, without moving bodies.

Ties inherit the rigid link transform. Flexible curves are reconstructed through
the same link-local tie anchors before every rendered/recorded frame. Only curve
geometry in the session layer is written; no joint or rigid-body pose is set.
"""

import json

import numpy as np
import warp as wp
from pxr import Gf, Sdf, Usd, UsdGeom, Vt
from scipy.spatial.transform import Rotation
from robots.common.cable_frames import braid_points
from .paths import CONFIGS

ROOT = "/World/Robot/Lift"
SIDES = ("LeftArm", "RightArm")
CURVES = (
    "MainHarness",
    "WristRibbon",
    "Braid0",
    "Braid1",
    "Braid2",
    "Braid3",
    "Ribbon1",
    "Ribbon2",
    "Ribbon3",
)


def declare_bindings(stage):
    """Persist explicit attachment relationships in the new task layer."""
    cfg = json.loads((CONFIGS / "piper_config.json").read_text())
    for side in SIDES:
        root = f"{ROOT}/{side}/Piper"
        links = {
            p.GetName(): p.GetPath()
            for p in Usd.PrimRange(stage.GetPrimAtPath(root))
            if p.GetName() in ("base_link", *(f"link{i}" for i in range(1, 9)))
        }
        for tie in cfg["cable_ties"]:
            link = links[tie["body"]]
            for suffix in ("", "Lock", "Tail"):
                prim = stage.GetPrimAtPath(link.AppendChild(tie["name"] + suffix))
                if not prim:
                    raise ValueError(
                        f'Missing original tie: {link}/{tie["name"]}{suffix}'
                    )
                prim.CreateRelationship("attachment:link", custom=True).SetTargets(
                    [link]
                )
        for name in CURVES:
            prim = stage.GetPrimAtPath(f"{root}/Cables/{name}")
            if not prim:
                raise ValueError(f"Missing original cable: {root}/Cables/{name}")
            prim.CreateRelationship("attachment:links", custom=True).SetTargets(
                list(links.values())
            )
            prim.CreateAttribute(
                "attachment:mode", Sdf.ValueTypeNames.Token, custom=True
            ).Set("measuredLinkPoses")


class _ArmBinding:
    def __init__(self, stage, side):
        from .piper.cables import CableRoutes, CONFIG

        self.arm = CableRoutes(stage, f"{ROOT}/{side}/Piper")
        self.radius = CONFIG["cables"]["main_radius_m"]
        self.root = f"{ROOT}/{side}/Piper"
        self.previous = None
        self.updates = 0
        self.max_anchor_error = 0.0
        # The original clearance code queries link meshes. Supply the same
        # measured transforms as the cable router instead of a separate FK pose.
        self.arm.clearance.pose = self._clearance_pose

    def _clearance_pose(self, unused_qpos):
        clearance = self.arm.clearance
        clearance.positions = wp.array(
            self.arm.data.xpos[clearance.bodies], dtype=wp.vec3, device=clearance.device
        )
        clearance.rotations = wp.array(
            self.arm.data.xmat[clearance.bodies].reshape(-1, 3, 3),
            dtype=wp.mat33,
            device=clearance.device,
        )

    def update(self, world, root_world):
        local = np.array(
            [
                np.linalg.inv(root_world) @ world[path]
                for i, path in self.arm.paths.items()
                if i
            ]
        )
        if self.previous is not None and np.max(np.abs(local - self.previous)) < 1e-8:
            return
        self.previous = local.copy()
        for i, pose in enumerate(local, 1):
            self.arm.data.xpos[i] = pose[:3, 3]
            self.arm.data.xmat[i] = pose[:3, :3].reshape(-1)
        points = self.arm.cable_points()
        anchors = np.array([self.arm.on(t["body"], t["anchor"]) for t in self.arm.ties])
        error = np.linalg.norm(
            points["MainHarness"][self.arm.tie_sample_indices] - anchors, axis=1
        ).max()
        self.max_anchor_error = max(self.max_anchor_error, float(error))
        if error > 1e-6:
            raise RuntimeError(f"{self.root}: cable detached from a tie by {error} m")
        points.update(braid_points(points["MainHarness"], self.radius))
        for name, pts in points.items():
            curve = self.arm.curves[name]
            curve.GetCurveVertexCountsAttr().Set([len(pts)])
            curve.GetPointsAttr().Set(
                Vt.Vec3fArray.FromNumpy(np.asarray(pts, dtype=np.float32))
            )
            radius = float(curve.GetWidthsAttr().Get()[0]) * 0.5
            curve.CreateExtentAttr().Set(
                [
                    Gf.Vec3f(*map(float, pts.min(0) - radius)),
                    Gf.Vec3f(*map(float, pts.max(0) + radius)),
                ]
            )
        self.updates += 1


class CableBindings:
    def __init__(self, stage):
        self.stage = stage
        self.arms = [_ArmBinding(stage, side) for side in SIDES]

    def update(self, link_paths=None, link_poses=None):
        """Read PhysX xyzw link poses, or current Fabric transforms in the viewer."""
        cache = UsdGeom.XformCache()
        roots = {
            arm.root: np.array(
                cache.GetLocalToWorldTransform(self.stage.GetPrimAtPath(arm.root))
            ).T
            for arm in self.arms
        }
        if link_paths is not None:
            world = {}
            for path, pose in zip(link_paths, link_poses):
                mat = np.eye(4)
                mat[:3, :3] = Rotation.from_quat(pose[3:7]).as_matrix()
                mat[:3, 3] = pose[:3]
                world[path] = mat
        else:
            # A stopped viewer can use USD; once playing, Fabric owns link poses.
            import omni.timeline

            fabric = None
            if not omni.timeline.get_timeline_interface().is_stopped():
                import usdrt
                from isaacsim.core.experimental.utils import stage as stage_utils

                fs = stage_utils.get_current_stage(backend="fabric")
                fabric = usdrt.hierarchy.IFabricHierarchy().get_fabric_hierarchy(
                    fs.GetFabricId(), fs.GetStageIdAsStageId()
                )

            def read(path):
                if fabric is not None:
                    import usdrt

                    return np.array(fabric.get_world_xform(usdrt.Sdf.Path(path))).T
                return np.array(
                    cache.GetLocalToWorldTransform(self.stage.GetPrimAtPath(path))
                ).T

            roots = {arm.root: read(arm.root) for arm in self.arms}
            world = {
                path: read(path)
                for arm in self.arms
                for i, path in arm.arm.paths.items()
                if i
            }
        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            for arm in self.arms:
                arm.update(world, roots[arm.root])

    def report(self):
        return {
            "mode": "measured link poses; rigid ties and pinned flexible curves",
            "updates": {side: arm.updates for side, arm in zip(SIDES, self.arms)},
            "max_tie_anchor_error_m": max(arm.max_anchor_error for arm in self.arms),
        }
