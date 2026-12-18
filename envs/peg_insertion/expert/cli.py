"""Run a physical grasp -> shallow insert -> release -> top press expert."""

import argparse
import json
import random
from pathlib import Path
from envs.peg_insertion.paths import PACKAGE, ENVIRONMENTS, CONFIG
from envs.common.rendering import CAPTURE_SUBFRAMES, MAX_SUBFRAMES

HERE = PACKAGE


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=CONFIG)
    p.add_argument("--output", type=Path, default=HERE / "data/datasets/peg_insertion/episodes")
    p.add_argument("--headless", action="store_true")
    p.add_argument(
        "--no-cameras",
        action="store_true",
        help="Physics validation only; no RGB-D dataset",
    )
    p.add_argument(
        "--preview",
        action="store_true",
        help="Compose, check IK and render the initial state",
    )
    p.add_argument(
        "--view",
        action="store_true",
        help="Open the initial scene and keep the window open; no collection",
    )
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--randomized", action="store_true", default=True)
    p.add_argument(
        "--fixed-task",
        action="store_false",
        dest="randomized",
        help="Use the configured deterministic left-arm layout without jitter",
    )
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--arm", choices=["LeftArm", "RightArm"], default=None)
    p.add_argument("--holder-slot", type=int, choices=[0, 1], default=None)
    p.add_argument("--outlet", type=int, choices=[1, 2, 3, 4], default=None)
    p.add_argument(
        "--compact",
        action="store_true",
        help="Stream MP4 and losslessly compressed depth instead of repeated RGB PNGs",
    )
    p.add_argument(
        "--capture-states",
        action="store_true",
        help="Save measured link poses for separate rendering",
    )
    p.add_argument('--diagnostic', action='store_true', help='Unvalidated physics run under data/validation only')
    args = p.parse_args()
    if args.seed is None:
        args.seed = random.SystemRandom().randrange(2**31)

    def task_request(index):
        rng = random.Random(args.seed + index)
        return dict(
            seed=args.seed + index,
            arm=args.arm or (
                "LeftArm" if cfg.get("layout", {}).get("task")
                else rng.choice(["LeftArm", "RightArm"])
            ),
            holder_slot=(
                args.holder_slot if args.holder_slot is not None else rng.randrange(2)
            ),
            outlet=args.outlet if args.outlet is not None else rng.randrange(1, 5),
            jitter_m=cfg.get("randomization_jitter_m", 0.003),
        )

    if args.episodes < 1:
        p.error("--episodes must be positive")
    if args.view and (args.headless or args.preview):
        p.error(
            "--view requires a window and cannot be combined with --headless or --preview"
        )
    args.output = args.output.resolve()
    if not args.output.is_relative_to(HERE):
        p.error("All generated outputs must be under the repository")
    if args.output.is_relative_to(PACKAGE / 'data/runs'):
        p.error('Existing runs are protected; use data/validation or data/datasets')
    from envs.peg_insertion.config import load_config as load_task_config
    try:
        cfg = load_task_config(args.config)
    except (OSError, ValueError) as error:
        p.error(str(error))
    if not (args.view or args.preview):
        from envs.common.physics.profiles import require_calibration
        if args.diagnostic:
            if not args.output.is_relative_to(PACKAGE/'data/validation'):
                p.error('Diagnostic output must stay under data/validation/')
        else:
            require_calibration(cfg)
    if cfg.get("physics_hz") != 240 or cfg.get("control_hz") != 30:
        p.error("This controller requires physics_hz=240 and control_hz=30")
    if (
        type(cfg.get("render_subframes", CAPTURE_SUBFRAMES)) is not int
        or not 1 <= cfg.get("render_subframes", CAPTURE_SUBFRAMES) <= MAX_SUBFRAMES
    ):
        p.error(f"render_subframes must be an integer between 1 and {MAX_SUBFRAMES}")
    for key in (
        "max_press_force_n",
        "press_speed_m_s",
        "press_travel_m",
        "press_timeout_s",
        "position_tolerance_m",
        "angle_tolerance_rad",
        "speed_tolerance_m_s",
    ):
        if not isinstance(cfg.get(key), (int, float)) or not 0 < cfg[key] < float(
            "inf"
        ):
            p.error(f"{key} must be positive and finite")
    if not 0.04 <= cfg.get("withdraw_height_m", 0.07) <= 0.10:
        p.error("withdraw_height_m must be between .04 and .10 m")
    if not 0 < cfg["shallow_gap_m"] < 0.016:
        p.error("shallow_gap_m must leave the 16 mm blades engaged")
    if not 0 <= cfg["grasp_jaw_m"] < cfg["open_jaw_m"] <= 0.035:
        p.error("Jaw travel must satisfy 0 <= grasp < open <= .035 m")
    if not 0 <= cfg['physics']['parameters']['resistance_n'] < cfg["max_press_force_n"]:
        p.error(
            "physics.parameters.resistance_n must be nonnegative and below max_press_force_n"
        )
    from isaacsim import SimulationApp

    app = SimulationApp(
        {
            "headless": args.headless,
            "renderer": cfg.get("rendering", {}).get("renderer", "RayTracedLighting"),
            "width": 1280,
            "height": 720,
            "multi_gpu": False,
            "extra_args": [
                "--/app/asyncRendering=false",
                "--/rtx-transient/dlssg/enabled=false",
                "--/rtx/post/aa/op=4",
            ],
        }
    )
    exit_code = 1
    try:
        from envs.common.rendering import configure_rendering

        configure_rendering(cfg.get("rendering", {}), quality="interactive" if args.view else "offline")
        from envs.peg_insertion.view import keep_window_open

        if args.view:
            import omni.usd
            from envs.peg_insertion.scene import build
            from envs.peg_insertion.view import activate_overview

            scene_path = PACKAGE / "data/validation/previews/peg_insertion_view/scene.usda"
            scene_path.parent.mkdir(parents=True, exist_ok=True)
            stage = build(
                scene_path,
                Path(cfg["table"]),
                Path(cfg["task"]),
                cfg.get("overview"),
                cfg.get("layout"),
            )
            if args.randomized:
                from envs.peg_insertion.randomization import TaskRequest, apply_randomization

                task = apply_randomization(stage, TaskRequest(**task_request(0)))
                stage.GetRootLayer().Save()
                print("Random task:", task, flush=True)
            omni.usd.get_context().open_stage(str(scene_path))
            activate_overview()
            # Stage/viewport initialization can restore renderer preferences.
            # Pump the stopped scene, then apply the task's native-resolution AA.
            for _ in range(3):
                app.update()
            configure_rendering()
            from robots.split_aloha.attachments import CableBindings

            bindings = CableBindings(omni.usd.get_context().get_stage())
            keep_window_open(app, bindings)
            exit_code = 0
            return 0
        from envs.peg_insertion.config import EXPERT

        success = True
        next_episode = 0
        for episode in range(args.episodes):
            if args.randomized:
                cfg["task_request"] = task_request(episode)
            while (args.output / f"episode_{next_episode:04d}").exists():
                next_episode += 1
            out = args.output / f"episode_{next_episode:04d}"
            out.mkdir(parents=True, exist_ok=False)
            print(f"Episode output: {out}", flush=True)
            success = EXPERT.run_episode(app, cfg, out, args)
            if not success:
                break
        if not args.headless and app.is_running():
            keep_window_open(app)
        exit_code = 0 if success else 1
        return exit_code
    finally:
        app.close(exit_code=1 if __import__("sys").exc_info()[0] else exit_code)


if __name__ == "__main__":
    raise SystemExit(main())
