"""Resumable balanced collection; only validated successes count toward the quota."""

import argparse
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import time
import fcntl
from envs.peg_insertion.paths import PACKAGE, CONFIG
from .validate import validate


def atomic_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def make_plan(count, seed):
    rng = random.Random(seed)
    plan = []
    for arm in ("LeftArm", "RightArm"):
        combos = [(i % 2, 1 + (i // 2) % 4) for i in range(count // 2)]
        rng.shuffle(combos)
        for hole, slot in combos:
            plan.append(
                dict(arm=arm, holder_slot=hole, outlet=slot, seed=rng.randrange(2**31))
            )
    rng.shuffle(plan)
    return plan


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=CONFIG)
    p.add_argument("--output", type=Path, default=PACKAGE / "data/datasets/peg_insertion/default")
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--seed", type=int, default=20261129)
    p.add_argument("--max-attempts", type=int, default=64)
    p.add_argument("--physics-only", action="store_true")
    p.add_argument("--diagnostic", action="store_true")
    args = p.parse_args()
    from envs.peg_insertion.config import load_config
    from envs.common.physics.profiles import require_calibration
    if args.diagnostic:
        if not args.output.resolve().is_relative_to(PACKAGE/'data/validation'):
            p.error('Diagnostic collection must stay under data/validation/')
    else:
        require_calibration(load_config(args.config))
    out = args.output.resolve()
    if out.is_relative_to(PACKAGE / 'data/runs'):
        p.error('Existing runs are protected; use data/validation or data/datasets')
    if not out.is_relative_to(PACKAGE) or args.episodes < 2 or args.episodes % 2:
        p.error(
            "Output must be in this package; episode count must be positive and even"
        )
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / ".collection.lock").open("a+")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("A collector is already running for this dataset")
    lock.seek(0)
    lock.truncate()
    lock.write(str(os.getpid()))
    lock.flush()
    plan = make_plan(args.episodes, args.seed)
    plan_path = out / "plan.json"
    if plan_path.exists():
        old = json.loads(plan_path.read_text())
        if (
            old["seed"] != args.seed
            or len(old["episodes"]) != args.episodes
            or old.get("physics_only") != args.physics_only
            or old.get("scene_config") != json.loads(args.config.read_text())
        ):
            raise ValueError("Existing dataset has a different plan")
        plan = old["episodes"]
    else:
        atomic_json(
            plan_path,
            dict(seed=args.seed, episodes=plan, physics_only=args.physics_only,
                 scene_config=json.loads(args.config.read_text())),
        )
    (out / "episodes").mkdir(exist_ok=True)
    (out / "failed_attempts").mkdir(exist_ok=True)
    (out / "work").mkdir(exist_ok=True)
    stats = dict(
        status="RUNNING",
        target=args.episodes,
        successes=0,
        arms={"LeftArm": 0, "RightArm": 0},
        failures=len(list((out / "failed_attempts").glob("episode_*"))),
        episodes=[],
    )
    start = time.time()
    atomic_json(out / "summary.json", stats)
    for index, task in enumerate(plan):
        destination = out / "episodes" / f"episode_{index:04d}"
        if destination.exists():
            validate(destination)
            from envs.common.rendering import CAPTURE_REVISION

            if (
                not args.physics_only
                and json.loads((destination / "report.json").read_text()).get(
                    "render_capture_revision"
                )
                != CAPTURE_REVISION
            ):
                raise RuntimeError(
                    "Existing episode uses a different rendering version; choose a new output directory"
                )
        else:
            for attempt in range(args.max_attempts):
                failed = (
                    out
                    / "failed_attempts"
                    / f"episode_{index:04d}_attempt_{attempt:02d}"
                )
                if failed.exists():
                    continue
                work = out / "work" / f"job_{index:04d}_{attempt:02d}"
                episode = work / "episode_0000"
                recovered = None
                if (episode / "report.json").exists() and (
                    episode / "render_states.npz"
                ).exists():
                    candidate = json.loads((episode / "report.json").read_text())
                    if candidate.get("checks") and all(candidate["checks"].values()):
                        recovered = candidate
                if work.exists() and recovered is None:
                    shutil.rmtree(work)
                work.mkdir(exist_ok=True)
                seed = task["seed"] + attempt * 100003
                log = work / "process.log"
                cmd = [
                    str(PACKAGE / "scripts/peg_insertion.sh"),
                    "--config",
                    str(args.config.resolve()),
                    "--headless",
                    "--randomized",
                    "--arm",
                    task["arm"],
                    "--holder-slot",
                    str(task["holder_slot"]),
                    "--outlet",
                    str(task["outlet"]),
                    "--seed",
                    str(seed),
                    "--output",
                    str(work),
                ]
                cmd += ["--no-cameras", "--capture-states"]
                if args.diagnostic:
                    cmd.append('--diagnostic')
                print(
                    f"COLLECT {index+1}/{args.episodes} {task} attempt={attempt+1}",
                    flush=True,
                )
                if recovered is None:
                    with log.open("w") as stream:
                        result = subprocess.run(
                            cmd, stdout=stream, stderr=subprocess.STDOUT
                        )
                try:
                    if recovered and recovered["status"] == "RENDERING":
                        recovered["status"] = "SUCCESS"
                        recovered["cameras"] = False
                        recovered.pop("videos", None)
                        recovered.pop("storage_format", None)
                        atomic_json(episode / "report.json", recovered)
                    # When rendering was interrupted, use its validated physics
                    # state and rebuild video outputs from the first frame.
                    completed_videos = (
                        (episode / "videos/manifest.json").exists()
                        and recovered
                        and recovered.get("cameras")
                    )
                    if not completed_videos:
                        validate(episode)
                    if not args.physics_only:
                        if not completed_videos:
                            if (episode / "videos").exists():
                                shutil.rmtree(episode / "videos")
                            with log.open("a") as stream:
                                render_result = subprocess.run(
                                    [
                                        str(PACKAGE / "scripts/python.sh"),
                                        "-m",
                                        "envs.peg_insertion.expert.render_episode",
                                        str(episode),
                                    ],
                                    stdout=stream,
                                    stderr=subprocess.STDOUT,
                                )
                            if render_result.returncode:
                                raise RuntimeError(
                                    "Rendering process failed; see process.log"
                                )
                        validate(episode)
                        for name in ("overview", "camera_f", "camera_l", "camera_r"):
                            subprocess.run(
                                [
                                    "ffmpeg",
                                    "-v",
                                    "error",
                                    "-i",
                                    str(episode / "videos" / f"{name}.mp4"),
                                    "-f",
                                    "null",
                                    "-",
                                ],
                                check=True,
                                stdout=subprocess.DEVNULL,
                                stderr=subprocess.PIPE,
                            )
                except Exception as error:
                    stats["failures"] += 1
                    # Failed attempts are diagnostics, not training episodes.
                    # Retain videos/reports/trajectory; discard bulky failed depth.
                    if (episode / "depth.npz").exists():
                        (episode / "depth.npz").unlink()
                    shutil.move(str(work), failed)
                    print("RETRY", str(error), flush=True)
                    atomic_json(out / "summary.json", stats)
                    continue
                # Both work and final episode scenes sit two folders below out;
                # correct references by re-anchoring their existing local paths.
                scene = episode / "scene.usda"
                import re

                text = scene.read_text()

                def relocate(match):
                    path = (episode / match.group(1)).resolve()
                    return (
                        "@" + Path(os.path.relpath(path, destination)).as_posix() + "@"
                    )

                scene.write_text(re.sub(r"@([^@]+)@", relocate, text))
                shutil.move(str(episode), destination)
                shutil.copy2(log, destination / "process.log")
                shutil.rmtree(work)
                break
            else:
                stats.update(
                    status="INCOMPLETE",
                    blocked_index=index,
                    elapsed_s=time.time() - start,
                )
                atomic_json(out / "summary.json", stats)
                raise RuntimeError(
                    f"Could not collect {task} after {args.max_attempts} attempts"
                )
        report = json.loads((destination / "report.json").read_text())
        stats["successes"] += 1
        stats["arms"][task["arm"]] += 1
        stats["episodes"].append(
            dict(
                path=str(destination.relative_to(out)),
                arm=task["arm"],
                holder_slot=task["holder_slot"],
                outlet=task["outlet"],
                seed=report["task"]["seed"],
            )
        )
        stats["elapsed_s"] = time.time() - start
        atomic_json(out / "summary.json", stats)
        print(f'SAVED {stats["successes"]}/{args.episodes} {stats["arms"]}', flush=True)
    stats["status"] = "SUCCESS"
    atomic_json(out / "summary.json", stats)


if __name__ == "__main__":
    main()
