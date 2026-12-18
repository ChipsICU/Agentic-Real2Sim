"""Peg insertion composition over the shared robot and environment."""
import json
import os
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from envs.common.scene import ROOT, LINK, matrix, transform, capture_camera_settings, build_base

PLUG = "/World/Task/Plug"


def build(destination, table, task, view_settings=None, layout=None):
    layout = layout or {}
    stage = build_base(destination, table, view_settings, layout)
    destination = Path(destination).resolve()
    relative = lambda path: Path(os.path.relpath(path, destination.parent)).as_posix()
    # Import only the task assembly, excluding the legacy robot and room.
    stage.DefinePrim("/World/Task", "Xform").GetReferences().AddReference(
        relative(task / "model/scene.usda"), "/World/Task"
    )
    stage.DefinePrim(
        "/World/CollisionMaterial", "Material"
    ).GetReferences().AddReference(
        relative(task / "model/scene.usda"), "/World/CollisionMaterial"
    )
    # Reference-photo layout is authored only in the composition layer.
    if task_layout := layout.get("task"):
        holder = np.eye(4)
        holder[:3, :3] = Rotation.from_euler("z", task_layout.get("holder_yaw_deg", 90), degrees=True).as_matrix()
        holder[:3, 3] = task_layout["holder_translation_m"]
        socket = np.eye(4)
        socket[:3, :3] = Rotation.from_euler("z", task_layout.get("socket_yaw_deg", 0), degrees=True).as_matrix()
        socket[:3, 3] = task_layout["socket_translation_m"]
        plug = np.eye(4)
        plug[:3, :3] = Rotation.from_euler("z", task_layout.get("plug_yaw_deg", 180), degrees=True).as_matrix()
        plug[:3, 3] = task_layout.get("plug_translation_m", (holder @ [-0.04, 0, 0.02, 1])[:3])
        transform(stage, "/World/Task/Holder", holder)
        transform(stage, "/World/Task/Socket", socket)
        transform(stage, PLUG, plug, reset=True)
        stage.GetRootLayer().customLayerData = {
            **stage.GetRootLayer().customLayerData,
            "referenceTaskLayout": json.dumps(task_layout),
        }
    from .power_cable import create as create_power_cable
    create_power_cable(stage)
    stage.GetRootLayer().Save()
    return stage
