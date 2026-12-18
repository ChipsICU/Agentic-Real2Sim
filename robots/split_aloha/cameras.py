"""Three local RGB-D rigs; capture uses each camera's actual stage transform."""

import copy
import json
from pathlib import Path
import numpy as np
from pxr import Usd, UsdGeom
from .paths import CONFIGS

LIFT = "/World/Robot/Lift"
CAMERA_SETTINGS = json.loads((CONFIGS / "aloha_config.json").read_text())["cameras"]
NAMES = ("camera_l", "camera_f", "camera_r")


def rig_paths(stage):
    paths = {"camera_f": LIFT + "/CAD/Part_137/SensorRig"}
    for name, side in [("camera_l", "LeftArm"), ("camera_r", "RightArm")]:
        root = stage.GetPrimAtPath(LIFT + "/" + side + "/Piper")
        link = next(p for p in Usd.PrimRange(root) if p.GetName() == "link6")
        paths[name] = str(link.GetPath()) + "/PhotoAccessories/SensorRig"
    return paths


def camera_path(stage, name, stream="color"):
    return (
        rig_paths(stage)[name]
        + "/Adjust/"
        + ("Color" if stream == "color" else "DepthFrame/Depth")
    )


def read_intrinsics(camera):
    p = camera.GetPrim()
    pre = "omni:lensdistortion:opencvPinhole:"
    return [float(p.GetAttribute(pre + k).Get()) for k in ("fx", "fy", "cx", "cy")]


class CameraStreams:
    """Six render products; only publish every 1/30 s of the supplied simulation clock."""

    def __init__(self, stage, settings=None):
        import omni.replicator.core as rep

        self.stage = stage
        self.settings = copy.deepcopy(settings or CAMERA_SETTINGS)
        self.rep = rep
        self.products = {}
        self.annotators = {}
        self.latest = {}
        self.sequence = 0
        self.last_time = -1.0
        self.timestamps = []
        for name in NAMES:
            for stream in ("color", "depth"):
                s = self.settings[name][stream]
                key = (name, stream)
                product = rep.create.render_product(
                    camera_path(stage, name, stream), (s["width"], s["height"])
                )
                ann = rep.AnnotatorRegistry.get_annotator(
                    "rgb" if stream == "color" else "distance_to_image_plane"
                )
                ann.attach(product)
                self.products[key] = product
                self.annotators[key] = ann

    def sample(self, simulation_time, force=False):
        if not force and simulation_time - self.last_time < 1 / 30 - 1e-8:
            return False
        data = {}
        for key, ann in self.annotators.items():
            arr = np.asarray(ann.get_data())
            s = self.settings[key[0]][key[1]]
            if arr.shape[:2] != (s["height"], s["width"]):
                return False
            data[key] = arr.copy()
        self.latest = data
        self.last_time = float(simulation_time)
        self.timestamps.append(self.last_time)
        self.sequence += 1
        return True

    def save_snapshot(self, directory, index=None):
        from PIL import Image

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        suffix = f"_{index:06d}" if index is not None else ""
        for (name, stream), arr in self.latest.items():
            if stream == "color":
                Image.fromarray(arr[:, :, :3]).save(
                    directory / (name + suffix + "_color.png")
                )
            else:
                np.save(
                    directory / (name + suffix + "_depth_m.npy"), arr.astype(np.float32)
                )
        meta = {
            "sequence": self.sequence,
            "simulation_time_s": self.last_time,
            "cameras": self.settings,
            "depth_units": "metres; z-depth (distance_to_image_plane); nonfinite pixels have no return",
            "world_from_usd_camera": {
                name: {
                    stream: np.array(
                        UsdGeom.XformCache().GetLocalToWorldTransform(
                            self.stage.GetPrimAtPath(
                                camera_path(self.stage, name, stream)
                            )
                        )
                    ).tolist()
                    for stream in ("color", "depth")
                }
                for name in NAMES
            },
        }
        (directory / ("calibration" + suffix + ".json")).write_text(
            json.dumps(meta, indent=2) + "\n"
        )

    def close(self):
        for key, ann in self.annotators.items():
            ann.detach(self.products[key])
        for product in self.products.values():
            product.destroy()
        self.annotators.clear()
        self.products.clear()
