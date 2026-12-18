"""Check complete balanced datasets, including depth CRCs and decoded videos."""

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
from .validate import validate


def audit(directory):
    plan_data = json.loads((directory / "plan.json").read_text())
    plan = plan_data["episodes"]
    physics_only = plan_data.get("physics_only", False)
    rows = []
    for index, request in enumerate(plan):
        episode = directory / "episodes" / f"episode_{index:04d}"
        validation = validate(episode)
        report = json.loads((episode / "report.json").read_text())
        from envs.common.rendering import CAPTURE_REVISION

        if not physics_only and report.get("render_capture_revision") != CAPTURE_REVISION:
            raise ValueError(
                f"{episode}: outdated render capture; rerender recorded states"
            )
        actual = report["task"]
        for field in ("arm", "holder_slot", "outlet"):
            if actual[field] != request[field]:
                raise ValueError(f"Quota mismatch {index} {field}")
        if report.get("max_render_pose_error_m", 0) > 1e-6:
            raise ValueError("Rendered state mismatch")
        for name in (() if physics_only else ("overview", "camera_f", "camera_l", "camera_r")):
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
        rows.append(
            dict(
                index=index,
                arm=actual["arm"],
                holder_slot=actual["holder_slot"],
                outlet=actual["outlet"],
                frames=validation["frames"],
            )
        )
        print(f"AUDIT {index+1}/{len(plan)}", flush=True)
    arms = Counter(row["arm"] for row in rows)
    if arms["LeftArm"] != arms["RightArm"]:
        raise ValueError("Unbalanced arm counts")
    result = dict(
        status="PASS",
        episodes=len(rows),
        arms=dict(arms),
        holder_slots=dict(Counter(row["holder_slot"] for row in rows)),
        outlets=dict(Counter(row["outlet"] for row in rows)),
        videos=0 if physics_only else len(rows) * 4,
        rows=rows,
    )
    (directory / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path)
    args = p.parse_args()
    print(json.dumps(audit(args.dataset), indent=2))
