"""Print saved dataset progress without starting or resuming any jobs."""

import argparse
from collections import Counter
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dataset",
        nargs="?",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data/datasets/peg_insertion/randomized",
    )
    dataset = parser.parse_args().dataset
    repair = dataset / "render_repair.json"
    if repair.exists():
        state = json.loads(repair.read_text())
        print(
            f"Render repair: {state['status']} "
            f"{state['completed']}/{state['total']} ({state['revision']})"
        )
        if state.get("current"):
            label = "Pending" if state["status"] == "PAUSED" else "Repairing"
            print(f"{label}:", state["current"])
    summary = dataset / "summary.json"
    if summary.exists():
        state = json.loads(summary.read_text())
        print(
            f"Collection: {state['status']} "
            f"{state['successes']}/{state['target']} published"
        )
        print("Arms:", state["arms"], "Failed attempts:", state["failures"])
    versions = Counter()
    for path in sorted((dataset / "episodes").glob("episode_*/report.json")):
        report = json.loads(path.read_text())
        versions[report.get("render_capture_revision", "unversioned")] += 1
    if versions:
        print("Published render versions:", dict(versions))
    for path in sorted((dataset / "work").glob("job_*/episode_0000/report.json")):
        report = json.loads(path.read_text())
        task = report.get("task") or report.get("config", {}).get("task_request", {})
        print(
            "Unpublished:",
            path.parent.parent.name,
            report["status"],
            task.get("arm"),
            "holder",
            task.get("holder_slot"),
            "outlet",
            task.get("outlet"),
        )


if __name__ == "__main__":
    main()
