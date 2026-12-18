"""Closed-loop physical expert. All object observations are read-only."""

from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import omni.usd
from isaacsim.core.experimental.prims import Articulation, RigidPrim
from isaacsim.core.experimental.utils.backend import use_backend
from isaacsim.core.simulation_manager import SimulationManager as SM
from isaacsim.core.rendering_manager import RenderingManager as RM
import isaacsim.core.experimental.utils.app as app_utils
from envs.peg_insertion.scene import build, matrix, ROOT, PLUG
from envs.peg_insertion.paths import ROBOT_ASSETS, ROBOT_XML
from .kinematics import ArmIK
from .recorder import Recorder, hashes
from envs.common.physics.insertion import InsertionResistance
from envs.common.rendering import CAPTURE_SUBFRAMES
from .controller import ArmOnlyController


class ExpertFailure(RuntimeError):
    pass


def run_episode(app, cfg, out, args):
    roots = [ROBOT_ASSETS, Path(cfg["table"]), Path(cfg["task"])]
    before = hashes(roots)
    rec = Recorder(out, cfg, before)
    streams = None
    bindings = None
    videos = None
    try:
        build(
            out / "scene.usda",
            Path(cfg["table"]),
            Path(cfg["task"]),
            cfg.get("overview"),
            cfg.get("layout"),
        )
        omni.usd.get_context().open_stage(str(out / "scene.usda"))
        stage = omni.usd.get_context().get_stage()
        task = None
        if cfg.get("task_request"):
            from envs.peg_insertion.randomization import apply_randomization, TaskRequest

            task = apply_randomization(stage, TaskRequest(**cfg["task_request"]))
            stage.GetRootLayer().Save()
        side = task["arm"] if task else "LeftArm"
        link = (
            ROOT + f"/Lift/{side}/Piper/base_link/link1/link2/link3/link4/link5/link6"
        )
        rec.report.update(
            active_arm=side,
            task=task,
            recording_consumed=False,
            policy_kind='scene_state',
            source=None,
            policy=f"{side} and original gripper actuators only",
        )
        from envs.peg_insertion.view import activate_overview

        activate_overview()
        ik = ArmIK(ROBOT_XML, matrix(stage, ROOT + f"/Lift/{side}/Piper/base_link"))
        plug_initial = matrix(stage, PLUG)[:3, 3]
        goal = matrix(
            stage, f"/World/Task/Socket/Outlet{task['outlet'] if task else 1}"
        )[:3, 3]
        plug_R = matrix(stage, PLUG)[:3, :3]
        physical = cfg['physics']['parameters']
        from pxr import UsdPhysics
        UsdPhysics.MassAPI.Apply(stage.GetPrimAtPath(PLUG)).CreateMassAttr(physical['mass_kg'])
        stage.GetRootLayer().Save()
        load = InsertionResistance(goal, physical['resistance_n'],
                                   physical['mass_kg'], physical['entry_gap_m'], cfg['physics_hz'])
        from envs.common.physics.profiles import calibration_status
        rec.report['physics_model'] = calibration_status(cfg)
        grip_R = (
            np.asarray(task["grip_rotation"]) if task else np.diag([1.0, -1.0, -1.0])
        )
        pickup_R = np.asarray(task.get("pickup_rotation", grip_R)) if task else grip_R
        grasp_offset = np.array([0.0, 0.0, 0.048])
        approach = plug_initial + grasp_offset + [0, 0, 0.11]
        ready = ik.solve(approach, pickup_R)
        # Preflight every essential pose before any policy command.
        for pos, offset, rotation in [
            (plug_initial + grasp_offset, None, pickup_R),
            (goal + grasp_offset + [0, 0, 0.1], None, grip_R),
            (goal + [0, 0, 0.04], [0, 0, 0.13503], grip_R),
            (
                goal
                + [
                    0,
                    0,
                    0.04 + cfg["shallow_gap_m"] + cfg.get("withdraw_height_m", 0.07),
                ],
                [0, 0, 0.13503],
                grip_R,
            ),
        ]:
            ik.solve(pos, rotation, offset)
        robot = Articulation(ROOT)
        filters = [
            "/World/Task/Socket",
            link + "/link7",
            link + "/link8",
            "/World/Task/Holder",
        ]
        plug = RigidPrim(PLUG, contact_filter_paths=filters, max_contact_count=4096)
        plug.set_enabled_contact_tracking(True)
        SM.enable_fabric(True)
        SM.set_physics_dt(1 / 240)
        app_utils.play(commit=True)
        for _ in range(4):
            app.update()
        names = list(robot.dof_names)
        if "lifting_joint" in names or len(names) != 16:
            raise ExpertFailure(
                f"Expected 16 arm/gripper DOFs with fixed lift, got {names}"
            )
        arm_indices = [names.index(f"{side}_joint{j}") for j in range(1, 7)]
        fingers = [names.index(f"{side}_joint7"), names.index(f"{side}_joint8")]
        controller = ArmOnlyController(robot, ik, names, side, cfg['expert'])
        sim_view = SM.get_physics_simulation_view().create_articulation_view(
            robot.paths
        )
        links = list(sim_view.link_paths[0])
        rec.link_paths = links
        from robots.split_aloha.attachments import CableBindings

        bindings = CableBindings(stage)
        link_index = links.index(link)
        base_index = links.index(ROOT + "/Base")
        lift_index = links.index(ROOT + "/Lift")
        rec.report.update(
            dof_names=names,
            contact_filters=filters,
            goal_m=goal.tolist(),
            source_gripper_force_limit_per_finger_n=15,
            insertion_load={
                "model": "optional uncalibrated axial friction",
                "force_n": load.limit,
                "agent_controllable": False,
            },
            action_columns=f"target_q (rad/m), residual_effort (Nm/N); only {side} entries vary",
            camera_note="Bundled camera intrinsics; top RGB/depth mount aimed at table in task layer",
            layout=cfg.get("layout", {}),
            render_subframes=cfg.get("render_subframes", CAPTURE_SUBFRAMES),
        )
        from envs.common.rendering import configure_rendering, rendering_info

        rec.report["rendering"] = configure_rendering()
        rec.report["render_subframes"] = rendering_info()["subframes"]
        with use_backend("tensor", raise_on_fallback=True):
            # Episode reset only. No object pose setters are used, including here.
            robot.set_dof_positions(np.zeros((1, 16)))
            robot.set_dof_velocities(np.zeros((1, 16)))
            robot.set_dof_position_targets(np.zeros((1, 16)))
        command = np.zeros(16)
        phase = "initialize"
        ticks = 0
        base_ref = None
        lift_ref = None
        max_base_drift = max_lift_drift = 0.0
        max_press = 0.0
        push_contact = False
        contact_force = np.zeros((4, 3))
        latest = None
        capture_enabled = not args.no_cameras
        if capture_enabled:
            from robots.split_aloha.cameras import CameraStreams
            from envs.peg_insertion.scene import capture_camera_settings

            streams = CameraStreams(stage, settings=capture_camera_settings(stage))
            rec.report["cameras"] = True
            if not args.preview:
                if getattr(args, "compact", False):
                    from .compact import CompactCapture

                    videos = CompactCapture(stage, out, streams)
                    rec.report["storage_format"] = "compact-v1"
                else:
                    from .videos import VideoCapture

                    videos = VideoCapture(stage, out)
            for _ in range(3):
                RM.render()
        rec.save_report()

        def state():
            with use_backend("tensor", raise_on_fallback=True):
                q = robot.get_dof_positions().numpy()[0].copy()
                dq = robot.get_dof_velocities().numpy()[0].copy()
                p, quat = plug.get_world_poses()
                v, w = plug.get_velocities()
                cf = plug.get_contact_force_matrix(dt=1 / 240).numpy()[0].copy()
            raw = sim_view.get_link_transforms().numpy()[0].copy()
            return (
                q,
                dq,
                p.numpy()[0].copy(),
                quat.numpy()[0].copy(),
                v.numpy()[0].copy(),
                w.numpy()[0].copy(),
                cf,
                raw,
            )

        def tick():
            nonlocal ticks, latest, contact_force, base_ref, lift_ref, max_base_drift, max_lift_drift, max_press, push_contact
            if not app.is_running():
                raise KeyboardInterrupt("Simulation window closed")
            for _ in range(8):
                q, dq, pos, quat, vel, angvel, cf, raw = state()
                effort, total = controller.apply(command, q, dq)
                upright = (
                    Rotation.from_matrix(plug_R)
                    * Rotation.from_quat(quat[[1, 2, 3, 0]]).inv()
                ).magnitude() < 0.10
                with use_backend("tensor", raise_on_fallback=True):
                    resistance = load.apply(plug, pos, vel, cf, upright)
                SM.step(update_fabric=True)
                latest = state()
                q, dq, pos, quat, vel, angvel, cf, raw = latest
                if not np.isfinite(np.r_[q, dq, pos, quat, vel, angvel]).all():
                    raise ExpertFailure("Nonfinite physics state")
                if base_ref is None:
                    base_ref, lift_ref = raw[base_index].copy(), raw[lift_index].copy()
                max_base_drift = max(
                    max_base_drift,
                    float(np.linalg.norm(raw[base_index, :3] - base_ref[:3])),
                )
                max_lift_drift = max(
                    max_lift_drift,
                    float(np.linalg.norm(raw[lift_index, :3] - lift_ref[:3])),
                )
                if max_base_drift > 0.001 or max_lift_drift > 0.001:
                    raise ExpertFailure("Base or fixed lift moved")
                contact_force = cf
                downward = max(0.0, -float(cf[1:3, 2].sum()))
                if phase == "top_press":
                    max_press = max(max_press, downward)
                    push_contact |= downward > 0.15
                    if downward > cfg["max_press_force_n"]:
                        raise ExpertFailure(
                            f"Press force limit exceeded: {downward:.2f} N"
                        )
                rec.rows.append(
                    dict(
                        physics_step=SM.get_num_physics_steps(),
                        simulation_time_s=SM.get_simulation_time(),
                        time_s=(ticks + 1) / 240,
                        phase=phase,
                        q=q,
                        dq=dq,
                        plug_position=pos,
                        plug_quaternion_wxyz=quat,
                        plug_velocity=vel,
                        plug_angular_velocity=angvel,
                        contact_force=cf,
                        target_q=command.copy(),
                        residual_effort=effort,
                        environment_resistance_n=resistance,
                        total_active_arm_torque=total,
                        tcp_link_pose=raw[link_index],
                    )
                )
                ticks += 1
            # Accessories follow measured bodies before RGB-D or viewport render.
            if streams or not args.headless:
                bindings.update(links, latest[7])
            if getattr(args, "capture_states", False):
                rec.render_states.append(latest[7].copy())
            if streams:
                # Render without stepping physics a second time. Physics is owned by SM.step.
                from envs.common.rendering import reset_history

                reset_history()
                for _ in range(rendering_info()["subframes"]):
                    RM.render()
                if not streams.sample(ticks / 240, force=True):
                    raise ExpertFailure(
                        "Camera frame missing; refusing misaligned dataset"
                    )
                index = len(rec.frames)
                if rec.report.get("storage_format") != "compact-v1":
                    streams.save_snapshot(out / "images", index)
                else:
                    # Record actual camera extrinsics from measured body poses.
                    from robots.split_aloha.cameras import camera_path
                    from scipy.spatial.transform import Rotation as Rot

                    raw_world = {}
                    for path, transform in zip(links, latest[7]):
                        pose = np.eye(4)
                        pose[:3, :3] = Rot.from_quat(transform[3:7]).as_matrix()
                        pose[:3, 3] = transform[:3]
                        raw_world[path] = pose
                    poses = {}
                    for name in ("camera_l", "camera_f", "camera_r"):
                        poses[name] = {}
                        for stream in ("color", "depth"):
                            path = camera_path(stage, name, stream)
                            nominal = matrix(stage, path)
                            parent = next(
                                (
                                    p
                                    for p in sorted(raw_world, key=len, reverse=True)
                                    if path.startswith(p + "/")
                                ),
                                None,
                            )
                            actual = (
                                raw_world[parent]
                                @ np.linalg.inv(matrix(stage, parent))
                                @ nominal
                                if parent
                                else nominal
                            )
                            poses[name][stream] = actual.tolist()
                    videos.camera_poses = poses
                if videos:
                    videos.capture(index)
                rec.frames.append(
                    dict(
                        index=index,
                        time_s=ticks / 240,
                        physics_row=len(rec.rows) - 1,
                        phase=phase,
                    )
                )
            elif not args.headless:
                # Keep the GUI responsive even when RGB-D recording is disabled.
                # RenderingManager updates the app without adding physics steps.
                RM.render()

        def event(label):
            row = dict(
                phase=label, time_s=ticks / 240, plug_position_m=latest[2].tolist()
            )
            rec.events.append(row)
            print("EXPERT", label, np.round(latest[2], 6).tolist(), flush=True)

        def hold(label, duration):
            nonlocal phase
            phase = label
            for _ in range(round(duration * 30)):
                tick()
            event(label)

        def joint_move(target, jaw, label, duration):
            nonlocal phase
            phase = label
            start = command.copy()
            end = command.copy()
            end[arm_indices] = target
            end[fingers] = [jaw, -jaw]
            for i in range(round(duration * 30)):
                t = (i + 1) / round(duration * 30)
                s = t * t * (3 - 2 * t)
                command[:] = start + s * (end - start)
                tick()
            event(label)

        def move(
            position, label, duration, jaw=None, offset=None, rotation=None, turn=False
        ):
            nonlocal phase
            phase = label
            start_pose = ik.fk(command[arm_indices], offset)
            start = start_pose[:3, 3]
            end_R = grip_R if rotation is None else rotation
            delta_R = Rotation.from_matrix(end_R @ start_pose[:3, :3].T).as_rotvec()
            old_jaw = command[fingers[0]]
            for i in range(round(duration * 30)):
                t = (i + 1) / round(duration * 30)
                s = t * t * (3 - 2 * t)
                current_R = (
                    Rotation.from_rotvec(s * delta_R).as_matrix() @ start_pose[:3, :3]
                    if turn else end_R
                )
                command[arm_indices] = ik.solve(
                    start + s * (np.asarray(position) - start), current_R, offset
                )
                if jaw is not None:
                    command[fingers] = [
                        old_jaw + s * (jaw - old_jaw),
                        -(old_jaw + s * (jaw - old_jaw)),
                    ]
                tick()
            event(label)

        hold("settle", 0.5)
        if np.linalg.norm(latest[2] - plug_initial) > 0.003:
            raise ExpertFailure("Plug not stably supported by the original holder")
        if args.preview:
            rec.report["attachments"] = bindings.report()
            rec.finish("PREVIEW", {"ik_reachable": True})
            return True
        joint_move(ready, cfg["open_jaw_m"], "prepare", 3.0)
        move(plug_initial + grasp_offset, "approach", 2.0, rotation=pickup_R)
        move(
            plug_initial + grasp_offset, "grasp", 1.0,
            jaw=cfg["grasp_jaw_m"], rotation=pickup_R,
        )
        move(
            plug_initial + grasp_offset + [0, 0, 0.10], "lift", 2.0,
            rotation=pickup_R,
        )
        if latest[2][2] < plug_initial[2] + 0.07:
            raise ExpertFailure("Friction grasp failed to lift the plug")
        # Estimate the actual grasp transform from physical link/object state.
        raw = latest[7][link_index]
        link_R = Rotation.from_quat(raw[3:7]).as_matrix()
        tcp = raw[:3] + link_R @ ik.offset
        grasp_offset = tcp - latest[2]
        turn = not np.allclose(pickup_R, grip_R)
        if turn:
            # Rotate the measured grasp offset with the hand during transfer.
            grasp_offset = grip_R @ pickup_R.T @ grasp_offset
            plug_R = grip_R @ pickup_R.T @ plug_R
        move(goal + grasp_offset + [0, 0, 0.10], "transfer", 3.0, turn=turn)
        move(goal + grasp_offset + [0, 0, 0.020], "align", 2.0)
        move(goal + grasp_offset + [0, 0, cfg["shallow_gap_m"]], "shallow_insert", 3.0)
        if (
            np.linalg.norm(latest[2][:2] - goal[:2]) > 0.0025
            or not 0.004 < latest[2][2] - goal[2] < 0.014
        ):
            raise ExpertFailure("Shallow insertion pose invalid; refusing to release")
        shallow_z = float(latest[2][2])
        move(ik.fk(command[arm_indices])[:3, 3], "release", 1.0, jaw=cfg["open_jaw_m"])
        move(ik.fk(command[arm_indices])[:3, 3] + [0, 0, 0.10], "clear_plug", 2.0)
        joint_move(command[arm_indices], 0.0, "close_for_press", 1.0)
        # Closed fingertip ends at tool-local z=.13503. Use original collision geometry.
        tip_offset = np.array([0, 0, 0.13503])
        top = latest[2] + [0, 0, 0.04]
        move(top + [0, 0, 0.035], "above_top", 1.5, offset=tip_offset)
        move(top + [0, 0, 0.002], "touch_top", 2.0, offset=tip_offset)
        phase = "top_press"
        start = ik.fk(command[arm_indices], tip_offset)[:3, 3].copy()
        seated = 0
        travel = 0.0
        for i in range(round(cfg["press_timeout_s"] * 30)):
            # Stop advancing on overload, bounded axial travel, no lateral search in contact.
            # Hold the achieved pose while confirming seating, rather than
            # continuing to compress a seated plug during the stability window.
            current_force = max(0.0, -float(latest[6][1:3, 2].sum()))
            if current_force > 42.0:
                # Relieve compression instead of holding an overloaded position.
                # Limit retreat to the same speed as the insertion approach.
                travel = max(0.0, travel - min(
                    cfg["press_speed_m_s"] / 30, (current_force - 42.0) * 0.00001))
            elif seated == 0:
                travel = min(
                    cfg["press_travel_m"], travel + cfg["press_speed_m_s"] / 30
                )
            press_target = start - [0, 0, travel]
            if task:
                # Keep the closed fingertip centered on the observed plug top.
                # Only the arm target changes; no object pose is written.
                if current_force < 2.0:
                    start[:2] += np.clip(latest[2][:2] - start[:2], -0.00005, 0.00005)
                press_target[:2] = start[:2]
            command[arm_indices] = ik.solve(press_target, grip_R, tip_offset)
            tick()
            delta = latest[2] - goal
            angle = (
                Rotation.from_matrix(plug_R)
                * Rotation.from_quat(latest[3][[1, 2, 3, 0]]).inv()
            ).magnitude()
            if np.linalg.norm(delta[:2]) > 0.003 or angle > 0.15:
                raise ExpertFailure("Plug slipped sideways or tilted during top press")
            # Depth alone can be reached by passive settling after release.
            # Require measured finger contact (and the configured high load)
            # before ending a successful top press.
            contact_verified = push_contact and (load.limit <= 30.0 or max_press > 30.0)
            # Leave margin for small elastic rebound after removing the hand;
            # stop only once the plug is seated and straight while loaded.
            position_ready = abs(delta[2]) < min(
                0.0003 if task else 0.0005, cfg["position_tolerance_m"] * 0.5
            )
            angle_ready = angle < cfg["angle_tolerance_rad"] * 0.9
            seated = (
                seated + 1 if position_ready and angle_ready and contact_verified else 0
            )
            if seated >= 10:
                break
        else:
            raise ExpertFailure(
                "Insertion jam/timeout: no full seating within allowed stroke"
            )
        event("top_press")
        move(
            ik.fk(command[arm_indices], tip_offset)[:3, 3]
            + [0, 0, cfg.get("withdraw_height_m", 0.07)],
            "withdraw",
            2.0,
            offset=tip_offset,
        )
        hold("released_settle", 1.0)
        stable = rec.rows[-240:]
        final_delta = latest[2] - goal
        angle = (
            Rotation.from_matrix(plug_R)
            * Rotation.from_quat(latest[3][[1, 2, 3, 0]]).inv()
        ).magnitude()
        checks = dict(
            high_load=bool(load.limit <= 30.0 or max_press > 30.0),
            grasp_lifted=True,
            shallow_inserted=True,
            pressed_after_release=push_contact,
            press_caused_insertion=shallow_z - latest[2][2] > 0.004,
            position=bool(
                np.linalg.norm(final_delta[:2]) < cfg["position_tolerance_m"]
                and abs(final_delta[2]) < cfg["position_tolerance_m"]
            ),
            angle=bool(angle < cfg["angle_tolerance_rad"]),
            released_stable=all(
                np.linalg.norm(r["plug_velocity"]) < cfg["speed_tolerance_m_s"]
                and abs(r["plug_position"][2] - goal[2]) < cfg["position_tolerance_m"]
                for r in stable
            ),
            base_fixed=max_base_drift < 0.001,
            lift_fixed=max_lift_drift < 0.001,
            source_assets_unchanged=before == hashes(roots),
        )
        rec.report.update(
            max_press_force_n=max_press,
            final_delta_m=final_delta.tolist(),
            final_rotation_error_rad=float(angle),
            max_lift_drift_m=max_lift_drift,
            max_base_drift_m=max_base_drift,
            high_resistance_verified=bool(max_press > 30.0 and load.limit > 30.0),
        )
        rec.report["attachments"] = bindings.report()
        status = "SUCCESS" if all(checks.values()) else "FAILED"
        rec.finish("FINALIZING" if videos else status, checks)
        if videos:
            rec.report["videos"] = videos.finalize(rec.frames, status)
            rec.report["status"] = status
            rec.save_report()
        return all(checks.values())
    except BaseException as exc:
        import traceback

        traceback.print_exc()
        rec.report["source_assets_unchanged"] = before == hashes(roots)
        rec.finish(
            "ABORTED" if isinstance(exc, KeyboardInterrupt) else "FAILED",
            error=str(exc),
        )
        if videos and rec.frames and not videos.finalization_attempted:
            try:
                rec.report["videos"] = videos.finalize(rec.frames, rec.report["status"])
            except Exception as video_error:
                rec.report["video_error"] = str(video_error)
            rec.save_report()
        return False
    finally:
        if videos:
            videos.close()
        if streams:
            streams.close()
        app_utils.stop(commit=True)
        if bindings is not None:
            bindings.update()
