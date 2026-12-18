"""Offline audit of a recorded episode (NumPy only, no Isaac startup)."""

import argparse
import json
from pathlib import Path
import numpy as np


def validate(path):
    report = json.loads((path / "report.json").read_text())
    if report["status"] != "SUCCESS":
        raise ValueError(
            f"Not a successful expert episode: {report['status']}: {report.get('error')}"
        )
    if not report["checks"] or not all(report["checks"].values()):
        raise ValueError("Missing or failed acceptance checks")
    if report.get("task"):
        task = report["task"]
        if (
            task["arm"] != report["active_arm"]
            or task["holder_slot"] not in (0, 1)
            or task["outlet"] not in (1, 2, 3, 4)
        ):
            raise ValueError("Invalid randomized task metadata")
        if not all(v["all_bounds_visible"] for v in task["front_visibility"].values()):
            raise ValueError("Manipulated objects outside the front camera")
        if not np.allclose(report["goal_m"], task["goal_position_m"]):
            raise ValueError("Recorded goal differs from selected outlet")
    with np.load(path / "trajectory.npz", allow_pickle=False) as data:
        for key in data.files:
            if data[key].dtype.kind not in "US" and not np.isfinite(data[key]).all():
                raise ValueError("Nonfinite recorded values: " + key)
        if "physics_step" in data and not np.all(np.diff(data["physics_step"]) == 1):
            raise ValueError(
                "Extra or missing simulator steps between recorded samples"
            )
        if "simulation_time_s" in data and not np.allclose(
            np.diff(data["simulation_time_s"]), 1 / 240, atol=1e-7
        ):
            raise ValueError("Simulator time disagrees with the recording cadence")
        dt = np.diff(data["time_s"])
        if not np.allclose(dt, 1 / 240, atol=1e-9):
            raise ValueError("Invalid physics sample cadence")
        names = report["dof_names"]
        side = report.get("active_arm", "LeftArm")
        other = [i for i, n in enumerate(names) if not n.startswith(side + "_")]
        if np.any(data["target_q"][:, other] != 0) or np.any(
            data["residual_effort"][:, other] != 0
        ):
            raise ValueError("Policy commanded an inactive-arm actuator")
        torque_key = (
            "total_active_arm_torque"
            if "total_active_arm_torque" in data
            else "total_left_arm_torque"
        )
        if np.max(np.abs(data[torque_key])) > 100.0001:
            raise ValueError("Arm torque limit exceeded")
        finger = [i for i, n in enumerate(names) if n.endswith(("joint7", "joint8"))]
        if np.any(data["residual_effort"][:, finger] != 0):
            raise ValueError("Policy augmented gripper force")
        phases = list(dict.fromkeys(data["phase"].tolist()))
        expected = [
            "grasp",
            "lift",
            "shallow_insert",
            "release",
            "clear_plug",
            "close_for_press",
            "top_press",
            "withdraw",
            "released_settle",
        ]
        indices = [phases.index(x) for x in expected]
        if indices != sorted(indices):
            raise ValueError("Invalid grasp/release/press order")
        frames = json.loads((path / "frames.json").read_text())
        compact = report.get("storage_format") == "compact-v1"
        if compact:
            import zipfile

            with zipfile.ZipFile(path / "depth.npz") as archive:
                expected = {
                    f"{name}_{i:06d}.npy"
                    for name in ("camera_l", "camera_f", "camera_r")
                    for i in range(len(frames))
                }
                if set(archive.namelist()) != expected or archive.testzip() is not None:
                    raise ValueError("Missing/corrupt compressed depth frames")
            calibration = [
                json.loads(line)
                for line in (path / "calibration.jsonl").read_text().splitlines()
            ]
            if len(calibration) != len(frames):
                raise ValueError("Missing camera calibration")
            for i, row in enumerate(calibration):
                if row["index"] != i or abs(row["time_s"] - frames[i]["time_s"]) > 1e-8:
                    raise ValueError(
                        "Camera calibration timestamps disagree with trajectory"
                    )
                for cameras in row["world_from_usd_camera"].values():
                    for world in cameras.values():
                        if (
                            np.asarray(world).shape != (4, 4)
                            or not np.isfinite(world).all()
                        ):
                            raise ValueError("Invalid actual camera transform")
        if report["cameras"]:
            if len(frames) != len(data["time_s"]) // 8:
                raise ValueError("Missing RGB-D records")
            for f in frames:
                if abs(data["time_s"][f["physics_row"]] - f["time_s"]) > 1e-9:
                    raise ValueError("Camera/state time mismatch")
                for camera in (() if compact else ("camera_l", "camera_f", "camera_r")):
                    prefix = path / "images" / f'{camera}_{f["index"]:06d}'
                    if (
                        not Path(str(prefix) + "_color.png").is_file()
                        or not Path(str(prefix) + "_depth_m.npy").is_file()
                    ):
                        raise ValueError("Missing camera image")
        if "videos" in report:
            from .videos import VIEWS, probe_video

            manifest = json.loads((path / "videos/manifest.json").read_text())
            if (
                manifest["frame_count"] != len(frames)
                or manifest["episode_status"] != "SUCCESS"
            ):
                raise ValueError("Video manifest disagrees with episode")
            for name, size in VIEWS.items():
                info = probe_video(path / "videos" / f"{name}.mp4")
                if (
                    int(info["nb_read_frames"]) != len(frames)
                    or info["r_frame_rate"] != "30/1"
                    or (info["width"], info["height"]) != size
                ):
                    raise ValueError(
                        "Video frame count, resolution or frame rate mismatch: " + name
                    )
    return {
        "status": "PASS",
        "frames": len(frames),
        "phases": phases,
        "high_resistance_verified": report["high_resistance_verified"],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("episode", type=Path)
    print(json.dumps(validate(p.parse_args().episode), indent=2))
