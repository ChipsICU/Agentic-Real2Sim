"""Measured-link cable routes extracted from the supplied Piper implementation.

No asset builders, joint pose setters or object pose setters are included.
"""

import json
import mujoco as mj
import numpy as np
from pxr import UsdGeom
from scipy.spatial.transform import Rotation
from ..paths import PIPER, PIPER_XML, CONFIGS
from .routing import MeshClearance, sample_route, tie_layout

XML = PIPER_XML
CONFIG = json.loads((CONFIGS / "piper_config.json").read_text())
CAD_DIR = PIPER / "cad"
CAD = json.loads((CAD_DIR / "manifest.json").read_text())
CAMERA_FRAME = np.array(CAD["camera_to_tool_mm"])


def camera_point(native_mm):
    return (CAMERA_FRAME[:3, :3] @ np.asarray(native_mm) + CAMERA_FRAME[:3, 3]) / 1000


CAMERA_CABLE_END = camera_point(CONFIG["camera"]["connector"]["cable_exit_native_mm"])
BRAID_RADIUS = CONFIG["cables"]["braid_radius_m"]
CABLE_ENVELOPE = CONFIG["cables"]["main_radius_m"] + BRAID_RADIUS + 0.00003


def wrist_ribbon_layout(model):
    """Rear socket on the forearm cylinder; front socket is native link4_4.

    Reference coordinates are in link4 at joint4=0. Rear controls are converted
    to link3 so their attachment stays fixed when joint4 turns.
    """
    wrist = model.body("link4").id
    rotation = Rotation.from_quat(np.roll(model.body_quat[wrist], -1))
    position = model.body_pos[wrist]

    def forearm(point):
        return position + rotation.apply(point)

    return dict(
        rear_rotation=rotation,
        rear_socket=forearm([0.0305, 0, -0.084]),
        controls=[
            ("link3", forearm(p))
            for p in (
                [0.0305, 0, -0.0795],
                [0.0345, 0, -0.074],
                [0.037, 0, -0.065],
                [0.039, 0, -0.052],
            )
        ]
        + [
            ("link4", np.array(p))
            for p in ([0.0365, 0, -0.040], [0.0325, 0, -0.0335], [0.0305, 0, -0.0305])
        ],
    )


class CableRoutes:
    def __init__(self, stage, root):
        self.stage = stage
        self.model = mj.MjModel.from_xml_path(str(XML))
        self.data = mj.MjData(self.model)
        self.ties = tie_layout(self.model, CONFIG)
        self.ribbon_layout = wrist_ribbon_layout(self.model)
        self.clearance = MeshClearance(
            XML, [("link6", CAD_DIR / part["mesh"]) for part in CAD["parts"]]
        )
        self.paths = {0: root}
        for i in range(1, self.model.nbody):
            self.paths[i] = (
                self.paths[self.model.body_parentid[i]] + "/" + self.model.body(i).name
            )
        self.named_paths = {
            self.model.body(i).name: self.paths[i] for i in range(1, self.model.nbody)
        }
        self.curves = {
            name: UsdGeom.BasisCurves.Get(stage, root + "/Cables/" + name)
            for name in (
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
        }

    def on(self, name, xyz):
        b = self.data.body(name)
        return b.xpos + b.xmat.reshape(3, 3) @ xyz

    def cable_points(self):
        on = self.on
        self.clearance.pose(self.data.qpos)
        # Every tie gets an exact interpolation knot and a straight local run.
        # Keep the power lead on the front (-Z) side across the elbow service loop.
        main = [
            on("base_link", [-0.077, 0, 0.035]),
            on("base_link", [-0.115, -0.040, 0.050]),
            on("link1", [0.070, -0.070, -0.025]),
        ]
        pinned = [0]
        self.tie_sample_indices = []
        for i, tie in enumerate(self.ties):
            if i == 1:
                mid = (self.ties[0]["anchor"] + tie["anchor"]) / 2
                mid[2] -= 0.0015
                main.append(on("link2", mid))
            if i == 2:
                main.extend(
                    [
                        on("link2", [0.285, -0.065, -0.060]),
                        on("link3", [0.045, -0.135, -0.064]),
                        on("link3", [-0.075, -0.025, -0.050]),
                    ]
                )
            # Link3 runs toward negative local X from elbow to wrist.
            offsets = (
                (0.006, 0, -0.006) if tie["body"] == "link3" else (-0.006, 0, 0.006)
            )
            for dx in offsets:
                if dx == 0:
                    pinned.append(len(main))
                    self.tie_sample_indices.append(len(main) * 24)
                main.append(on(tie["body"], tie["anchor"] + [dx, 0, 0]))
        # The braided cable runs continuously through the ties to the camera.
        # There is no separate arm-power cable or branch at joint4.
        cam_end = on("link6", CAMERA_CABLE_END)
        main.extend(
            [
                on("link3", [-0.158, 0.054, -0.041]),
                on("link3", [-0.200, 0.060, -0.043]),
                on("link4", [0.025, 0.045, 0.012]),
                on("link5", [0.030, 0.028, -0.044]),
                on("link6", camera_point([-44, 979, 110])),
                on("link6", camera_point([-30, 991, 120.184])),
                on("link6", camera_point([-12, 990, 120.184])),
                on("link6", camera_point([-10, 983.9, 120.184])),
                cam_end,
            ]
        )
        pinned.append(len(main) - 1)
        main, pins = sample_route(main, pinned)
        main = self.clearance.project(main, CABLE_ENVELOPE, pins)
        controls = [on(body, point) for body, point in self.ribbon_layout["controls"]]
        spine, _ = sample_route(controls)
        rear_width = self.data.body("link3").xmat.reshape(3, 3) @ self.ribbon_layout[
            "rear_rotation"
        ].apply([0, 1, 0])
        front_width = self.data.body("link4").xmat.reshape(3, 3)[:, 1]
        blend = np.linspace(0, 1, len(spine))[:, None]
        width = (1 - blend) * rear_width + blend * front_width
        tangent = np.gradient(spine, axis=0)
        tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
        width -= tangent * np.sum(width * tangent, axis=1, keepdims=True)
        width /= np.linalg.norm(width, axis=1, keepdims=True)
        self.ribbon_endpoints = {}
        self.ribbon_exposed = {}
        result = {"MainHarness": main}
        for i, name in enumerate(("WristRibbon", "Ribbon1", "Ribbon2", "Ribbon3")):
            line = spine + (i - 1.5) * CONFIG["cables"]["ribbon_pitch_m"] * width
            # Tips enter their sockets; clearance applies to the exposed cable.
            tip_distance = np.minimum(
                np.linalg.norm(line - line[0], axis=1),
                np.linalg.norm(line - line[-1], axis=1),
            )
            terminal = np.flatnonzero(tip_distance < 0.002)
            self.ribbon_endpoints[name] = line[[0, -1]].copy()
            self.ribbon_exposed[name] = tip_distance >= 0.002
            result[name] = self.clearance.project(
                line, CONFIG["cables"]["ribbon_radius_m"], terminal
            )
        return result
