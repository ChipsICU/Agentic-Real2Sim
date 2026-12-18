"""Render saved measured physics states; never drives the physical expert.

The simulation is complete before this process starts. The rendering stage has
physics disabled, and each visual transform comes from the recorded state.
"""

import argparse
import os
import json
import hashlib
import shutil
import time
from pathlib import Path


def render(app, episode, output=None, start=0, end=None, verify_entry=False, diagnostic_failure=False):
    render_started = time.perf_counter()
    import numpy as np
    from scipy.spatial.transform import Rotation
    from pxr import Usd, UsdGeom, Gf
    import omni.usd
    import omni.replicator.core as rep
    from robots.split_aloha.attachments import CableBindings
    from robots.split_aloha.cameras import CameraStreams, camera_path
    from envs.peg_insertion.scene import capture_camera_settings, matrix
    from envs.common.rendering import (
        configure_rendering,
        capture_state,
        CAPTURE_REVISION,
        CAPTURE_SUBFRAMES,
        rendering_info,
    )
    from .compact import CompactCapture

    output = episode if output is None else output
    output.mkdir(parents=True, exist_ok=True)
    report = json.loads((episode / "report.json").read_text())
    original_status = 'SUCCESS' if report['status'] == 'RENDERING' else report['status']
    if diagnostic_failure and not output.resolve().is_relative_to(
        Path(__file__).resolve().parents[3] / 'data/validation'
    ):
        raise ValueError('Failure renders must stay under data/validation')
    if report["status"] not in ("SUCCESS", "RENDERING") and not diagnostic_failure:
        raise ValueError("Only successful physics episodes can be rendered")
    physical = np.load(episode / "trajectory.npz", allow_pickle=False)
    saved = np.load(episode / "render_states.npz", allow_pickle=False)
    paths = saved["link_paths"].tolist()
    poses = saved["link_poses"]
    indices = np.arange(7, len(physical["time_s"]), 8)
    if len(indices) != len(poses):
        raise ValueError("Physics and render-state counts differ")
    end = len(indices) if end is None else min(end, len(indices))
    if not 0 <= start < end:
        raise ValueError("Invalid preview frame range")
    report["status"] = "RENDERING" if original_status == 'SUCCESS' else original_status
    report["render_source"] = (
        "recorded measured PhysX link/object poses; separate rendering process, physics disabled"
    )
    report["temporal_history_policy"] = (
        "reset accumulation after each measured pose; independent of previous screen-space appearance"
    )
    from envs.peg_insertion.paths import PACKAGE

    render_sources = [
        Path(__file__),
        PACKAGE / "envs/peg_insertion/expert/compact.py",
        PACKAGE / "envs/common/rendering.py",
        PACKAGE / "robots/split_aloha/cameras.py",
        PACKAGE / "robots/split_aloha/attachments.py",
        PACKAGE / "robots/common/cable_frames.py",
    ]
    report["render_code_sha256"] = {}
    for source in render_sources:
        name = source.relative_to(PACKAGE)
        target = output / "render_sources" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        report["render_code_sha256"][str(name)] = hashlib.sha256(
            source.read_bytes()
        ).hexdigest()
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    omni.usd.get_context().open_stage(str(episode / "scene.usda"))
    stage = omni.usd.get_context().get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    # Recorded transforms and task dimensions are in metres. Composed layers
    # must not fall back to USD's centimetre default for depth annotators.
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    # Explicitly prevent a renderer graph from simulating or overwriting poses.
    stage.GetPrimAtPath("/World/PhysicsScene").SetActive(False)
    from pxr import UsdPhysics

    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Set(False)
    operations = {}
    for path in paths + ["/World/Task/Plug"]:
        xform = UsdGeom.Xformable(stage.GetPrimAtPath(path))
        xform.ClearXformOpOrder()
        xform.SetResetXformStack(True)
        operations[path] = xform.AddTransformOp(opSuffix="measuredReplay")
    configure_rendering(report.get("config", {}).get("rendering", {}))
    bindings = CableBindings(stage)
    streams = CameraStreams(stage, settings=capture_camera_settings(stage))
    videos = CompactCapture(stage, output, streams)
    frames = []
    max_render_pose_error = 0.0
    max_render_rotation_error = 0.0
    entry_scores = []
    segmentation = None
    if verify_entry:
        segmentation = rep.AnnotatorRegistry.get_annotator(
            "instance_id_segmentation_fast"
        )
        segmentation.attach(streams.products[("camera_f", "color")])
    try:
        for index, source_index in enumerate(range(start, end)):
            row = indices[source_index]
            for path, raw in zip(paths, poses[source_index]):
                world = np.eye(4)
                world[:3, :3] = Rotation.from_quat(raw[3:7]).as_matrix()
                world[:3, 3] = raw[:3]
                operations[path].Set(Gf.Matrix4d(world.T.tolist()))
            world = np.eye(4)
            q = physical["plug_quaternion_wxyz"][row]
            world[:3, :3] = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
            world[:3, 3] = physical["plug_position"][row]
            operations["/World/Task/Plug"].Set(Gf.Matrix4d(world.T.tolist()))
            bindings.update(paths, poses[source_index])
            capture_state()
            if index == 0:
                configure_rendering()
                capture_state()
            if index % 100 == 0:
                for path, raw in zip(paths, poses[source_index]):
                    error = float(np.linalg.norm(matrix(stage, path)[:3, 3] - raw[:3]))
                    max_render_pose_error = max(max_render_pose_error, error)
                    observed_rotation = Rotation.from_matrix(
                        matrix(stage, path)[:3, :3]
                    )
                    expected_rotation = Rotation.from_quat(raw[3:7])
                    rotation_error = float(
                        (observed_rotation * expected_rotation.inv()).magnitude()
                    )
                    max_render_rotation_error = max(
                        max_render_rotation_error, rotation_error
                    )
                    if error > 1e-6:
                        raise RuntimeError(
                            f"Rendered body diverged from physical recording: {path}"
                        )
                    if rotation_error > 1e-6:
                        raise RuntimeError(
                            f"Rendered rotation diverged from physical recording: {path}"
                        )
            when = float(physical["time_s"][row])
            if not streams.sample(when, force=True):
                raise RuntimeError("Missing rendered camera frame")
            videos.camera_poses = {
                name: {
                    stream: matrix(stage, camera_path(stage, name, stream)).tolist()
                    for stream in ("color", "depth")
                }
                for name in ("camera_l", "camera_f", "camera_r")
            }
            videos.capture(index)
            if verify_entry and source_index >= 60 and source_index % 10 == 0:
                from scipy.ndimage import binary_erosion

                observed = streams.latest[("camera_f", "color")][..., :3].copy()
                segmentation_data = segmentation.get_data()
                active_arm = report.get("active_arm", "LeftArm")
                ids = [
                    int(k)
                    for k, v in segmentation_data["info"]["idToLabels"].items()
                    if f"/{active_arm}/" in str(v)
                ]
                mask = np.isin(segmentation_data["data"], ids)
                capture_state(subframes=max(64, rendering_info()["subframes"]), reset=False)
                reference = np.asarray(
                    streams.annotators[("camera_f", "color")].get_data()
                )[..., :3].copy()
                interior = binary_erosion(mask & (reference.max(2) < 75), iterations=2)
                missing = (
                    observed.max(2) > reference.max(2).astype(float) + 40
                ) & interior
                score = dict(
                    frame=source_index,
                    robot_pixels=int(mask.sum()),
                    tested_pixels=int(interior.sum()),
                    missing_pixels=int(missing.sum()),
                    missing_fraction=float(missing.sum() / max(1, interior.sum())),
                )
                entry_scores.append(score)
                from PIL import Image

                evidence = output / "entry_verification"
                evidence.mkdir(exist_ok=True)
                Image.fromarray(observed).save(
                    evidence / f"actual_{source_index:04d}.png"
                )
                Image.fromarray(reference).save(
                    evidence / f"reference_{source_index:04d}.png"
                )
                print("ENTRY", score, flush=True)
                if score["tested_pixels"] > 100 and score["missing_fraction"] > 0.01:
                    raise RuntimeError(
                        f"Incomplete front-camera robot silhouette: {score}"
                    )
            frames.append(
                dict(
                    index=index,
                    time_s=when,
                    physics_row=int(row),
                    phase=str(physical["phase"][row]),
                )
            )
            if index % 100 == 0:
                print(f"RENDER {index}/{end-start}", flush=True)
        preview = start != 0 or end != len(indices)
        report["videos"] = videos.finalize(
            frames, "RENDER_PREVIEW" if preview else original_status
        )
        report.update(
            status=original_status,
            cameras=True,
            camera_frames=len(frames),
            storage_format="compact-v1",
            rendering=configure_rendering(),
            attachments=bindings.report(),
            max_render_pose_error_m=max_render_pose_error,
            max_render_rotation_error_rad=max_render_rotation_error,
            render_capture_revision=CAPTURE_REVISION,
            render_subframes=rendering_info()["subframes"],
            rendered_stage_meters_per_unit=1.0,
            render_wall_seconds=time.perf_counter() - render_started,
        )
        if verify_entry:
            if not any(row["tested_pixels"] > 100 for row in entry_scores):
                raise RuntimeError(
                    "First-entry regression did not include a visible robot"
                )
            report["entry_verification"] = entry_scores
        if preview:
            report.update(status="RENDER_PREVIEW", source_frame_range=[start, end])
        (output / "frames.json").write_text(json.dumps(frames, indent=2) + "\n")
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    finally:
        if segmentation is not None:
            segmentation.detach(streams.products[("camera_f", "color")])
        videos.close()
        streams.close()
    print("RENDER DONE", episode, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("episode", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int)
    p.add_argument('--diagnostic-failure', action='store_true',
                   help='Render a failed trial under data/validation, retaining its failure status')
    p.add_argument(
        "--path-tracing", action="store_true",
        help="Use conveyor-style RTX path tracing for offline export",
    )
    p.add_argument(
        "--verify-entry",
        action="store_true",
        help="Check sequential front-camera entry against settled silhouette references",
    )
    args = p.parse_args()
    from envs.peg_insertion.paths import PACKAGE

    if not args.episode.resolve().is_relative_to(PACKAGE) or (
        args.output and not args.output.resolve().is_relative_to(PACKAGE)
    ):
        p.error("Episode and rendered outputs must remain within this package")
    from isaacsim import SimulationApp

    app = SimulationApp(
        {
            "headless": True,
            "renderer": "PathTracing" if args.path_tracing else json.loads((args.episode / "report.json").read_text()).get("config", {}).get("rendering", {}).get("renderer", "RayTracedLighting"),
            "width": 1280,
            "height": 720,
            "multi_gpu": False,
            "limit_cpu_threads": int(os.environ.get('PIPER_SIM_CPU_THREADS', '4')),
            "extra_args": ["--/app/asyncRendering=false", "--/rtx/post/aa/op=4"],
        }
    )
    try:
        render(
            app,
            args.episode.resolve(),
            args.output.resolve() if args.output else None,
            args.start,
            args.end,
            args.verify_entry,
            args.diagnostic_failure,
        )
    finally:
        app.close(exit_code=1 if __import__("sys").exc_info()[0] else 0)


if __name__ == "__main__":
    main()
