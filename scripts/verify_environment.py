"""Build the local scene and reject unresolved or external USD dependencies."""

import json
from pathlib import Path

from isaacsim import SimulationApp

app = SimulationApp({"headless": True})
try:
    import numpy as np
    from pxr import UsdUtils
    from envs.peg_insertion.paths import PACKAGE, ENVIRONMENTS, CONFIG, ROBOT_XML
    from envs.peg_insertion.scene import build, matrix, ROOT
    from robots.split_aloha.attachments import CableBindings
    from robots.split_aloha.cameras import CAMERA_SETTINGS, camera_path, read_intrinsics
    from envs.peg_insertion.expert.kinematics import ArmIK

    from envs.common.config import load_task_config
    cfg = load_task_config(CONFIG)
    scene = PACKAGE / "data/validation/environment/scene.usda"
    scene.parent.mkdir(parents=True, exist_ok=True)
    stage = build(
        scene,
        CONFIG.parent / cfg["table"],
        CONFIG.parent / cfg["task"],
        cfg["overview"],
        cfg["layout"],
    )
    layers, assets, unresolved = UsdUtils.ComputeAllDependencies(str(scene))
    assert not unresolved, unresolved
    paths = sorted(
        {Path(layer.realPath).resolve() for layer in layers}
        | {Path(asset).resolve() for asset in assets}
    )
    assert all(
        path.is_file() and (path == scene or (path.is_relative_to(ENVIRONMENTS) or path.is_relative_to(PACKAGE / "robots"))) for path in paths
    ), paths
    # Historical successful episodes also remain openable after relocation.
    recorded_scenes = []
    historical = list((PACKAGE / "data/datasets").glob("**/episode_*/scene.usda"))
    historical += list((PACKAGE / "data/datasets/peg_insertion/episodes").glob("episode_*/scene.usda"))
    historical += list((PACKAGE / "data/runs").glob("*/replay.usda"))
    for recorded in sorted(historical):
        episode_layers, episode_assets, missing = UsdUtils.ComputeAllDependencies(
            str(recorded)
        )
        assert not missing, (recorded, missing)
        dependencies = {Path(layer.realPath).resolve() for layer in episode_layers} | {
            Path(asset).resolve() for asset in episode_assets
        }
        assert all(
            p == recorded.resolve() or (p.is_relative_to(ENVIRONMENTS) or p.is_relative_to(PACKAGE / "robots"))
            for p in dependencies
        )
        recorded_scenes.append(str(recorded.relative_to(PACKAGE)))
    base = matrix(stage, ROOT + "/Base")
    assert abs(base[0, 3]) < 1e-7
    np.testing.assert_allclose(base[:3, 0], [0, 1, 0], atol=1e-7)
    for name, settings in CAMERA_SETTINGS.items():
        for stream in ("color", "depth"):
            from pxr import UsdGeom

            camera = UsdGeom.Camera.Get(stage, camera_path(stage, name, stream))
            np.testing.assert_allclose(
                read_intrinsics(camera), settings[stream]["intrinsics"], atol=3e-5
            )
    arm = ArmIK(ROBOT_XML, matrix(stage, ROOT + "/Lift/LeftArm/Piper/base_link"))
    arm.solve(
        matrix(stage, "/World/Task/Plug")[:3, 3] + [0, 0, 0.158],
        np.diag([1.0, -1.0, -1.0]),
    )
    binding = CableBindings(stage)
    binding.update()
    assert binding.report()["max_tie_anchor_error_m"] < 1e-6
    # Camera tilt and room dressing must preserve every supported task reset.
    from envs.peg_insertion.randomization import TaskRequest, apply_randomization
    from pxr import Usd, UsdLux, UsdPhysics

    room_checks = {}
    if cfg["layout"].get("reference_room", True):
        assert not stage.GetPrimAtPath("/World/Objects/Room").IsActive()
        assert stage.GetPrimAtPath("/World/Lab").IsActive()
        lights = [p for p in stage.Traverse() if p.HasAPI(UsdLux.LightAPI)]
        assert len(lights) == 15
        assert all(str(p.GetPath()).startswith("/World/Lab/") for p in lights)
        assert not any(
            p.HasAPI(UsdPhysics.CollisionAPI) or p.HasAPI(UsdPhysics.RigidBodyAPI)
            for p in Usd.PrimRange(stage.GetPrimAtPath("/World/Lab"))
        )
        room_checks["active_lights"] = len(lights)
        from envs.common.lab_room import REVISION
        assert stage.GetRootLayer().customLayerData['referenceRoomRevision'] == REVISION
        # Full-height windows must retain the lower glass and safety guardrails.
        assert not stage.GetPrimAtPath('/World/Lab/Windows/LowerWall')
        for i in range(6):
            glass = UsdGeom.Mesh.Get(stage, f'/World/Lab/Windows/Glass_{i}')
            heights = [p[2] for p in glass.GetPointsAttr().Get()]
            assert min(heights) <= .11 and max(heights) >= 2.9
            assert stage.GetPrimAtPath(f'/World/Lab/Windows/Blind_{i}')
        room_checks['revision'] = REVISION
        room_checks['full_height_window_bays'] = 6
        # Lighting revisions must preserve the user-approved UI viewpoint.
        if 'world_from_usd_camera' in cfg['overview']:
            np.testing.assert_allclose(
                matrix(stage, '/World/Overview').T,
                cfg['overview']['world_from_usd_camera'], atol=1e-12,
            )
            room_checks['overview_pose_max_error'] = float(np.max(np.abs(
                matrix(stage, '/World/Overview').T - np.asarray(cfg['overview']['world_from_usd_camera'])
            )))
        from envs.common.lab_room import LIGHTING_DEFAULTS
        lighting = json.loads(stage.GetRootLayer().customLayerData['referenceRoomLighting'])
        assert lighting == {**LIGHTING_DEFAULTS, **cfg['layout'].get('lighting', {})}
        room_checks['lighting'] = lighting
    stage.SetEditTarget(stage.GetSessionLayer())
    from envs.peg_insertion.power_cable import PATH as CABLE_PATH, RADIUS

    cable_checks = []
    layout_checks = []
    for side in ("LeftArm", "RightArm"):
        for slot in (0, 1):
            for outlet in (1, 2, 3, 4):
                task = apply_randomization(stage, TaskRequest(42, side, slot, outlet))
                if side == "LeftArm" and cfg["layout"].get("task"):
                    reference = cfg["layout"]["task"]
                    holder = matrix(stage, "/World/Task/Holder")
                    socket = matrix(stage, "/World/Task/Socket")
                    for actual, key in [(holder, "holder_translation_m"), (socket, "socket_translation_m")]:
                        assert np.max(np.abs(actual[:3, 3] - reference[key])) <= .003 + 1e-9
                    np.testing.assert_allclose(socket[:3, :3], np.eye(3), atol=1e-12)
                    # Both holder slots require the same initial blade direction.
                    np.testing.assert_allclose(matrix(stage, "/World/Task/Plug")[:3, :3], np.diag([-1, -1, 1]), atol=1e-12)
                    layout_checks.append(task)
                cable = UsdGeom.BasisCurves.Get(stage, CABLE_PATH)
                points = np.asarray(cable.GetPointsAttr().Get())
                anchor = (np.array([.103, .010, -.017, 1.0]) @ matrix(stage, '/World/Task/Socket').T)[:3]
                np.testing.assert_allclose(points[0], anchor, atol=1e-6)
                length = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
                assert length > 1.8
                assert points[:, 2].min() >= RADIUS
                assert not cable.GetPrim().HasAPI(UsdPhysics.CollisionAPI)
                cable_checks.append(length)
    room_checks["visible_reachable_task_combinations"] = 16
    report = dict(
        status="PASS",
        dependencies=[str(path.relative_to(PACKAGE)) for path in paths],
        unresolved=[],
        recorded_scenes=recorded_scenes,
        attachments=binding.report(),
        socket_cable=dict(length_range_m=[min(cable_checks), max(cable_checks)],
                          connected_layouts=len(cable_checks), added_collision=False),
        reference_room=room_checks,
        reference_layout=layout_checks,
    )
    output = PACKAGE / "data/validation/environment/report.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"PASS: {len(paths)} local USD dependencies; intrinsics, layout, IK and cable anchors checked.",
        flush=True,
    )
except BaseException:
    import traceback

    traceback.print_exc()
    raise
finally:
    app.close(exit_code=1 if __import__("sys").exc_info()[0] else 0)
