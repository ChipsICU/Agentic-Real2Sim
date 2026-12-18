"""Standalone command-line interface; never imports Isaac into the parent process."""
import argparse
import json

from . import workflow


def main():
    parser = argparse.ArgumentParser(description="Agent-only object generation from images, physics and task requirements")
    subs = parser.add_subparsers(dest="action", required=True)
    prep = subs.add_parser("prepare", help="inventory photos and record explicitly named dimensions")
    prep.add_argument("--images", required=True)
    prep.add_argument("--description", required=True)
    prep.add_argument("--output", required=True)
    prep.add_argument("--dimensions", nargs=3, type=float, help="millimetres; requires --dimension-order")
    prep.add_argument("--dimension-order", nargs=3, choices=("width", "height", "depth"))
    prep.add_argument("--remove-green-spill", action="store_true")
    delivery = subs.add_parser("export", help="package an accepted revision and its verification evidence")
    delivery.add_argument("--run", required=True)
    init = subs.add_parser("init", help="copy inputs and request an Agent-generated object")
    init.add_argument("--input", required=True)
    init.add_argument("--run", required=True)
    init.add_argument("--max-revisions", type=int, default=4)
    init.add_argument("--runtime", help="single-environment runtime and Agent configuration")
    submit = subs.add_parser("submit", help="validate and execute a real Agent response")
    submit.add_argument("--run", required=True)
    submit.add_argument("--response", required=True)
    status = subs.add_parser("status")
    status.add_argument("--run", required=True)
    sim = subs.add_parser("simulate", help="launch isolated Isaac RTX and PhysX checks")
    sim.add_argument("--run", required=True)
    sim.add_argument("--launcher", help="Isaac python.sh; defaults to the single configured runtime")
    sim.add_argument("--gui", action="store_true", help="keep the actual Isaac scene open after checks")
    sim.add_argument("--reopen", help="validation ID to independently reopen and recheck")
    revise = subs.add_parser("revise", help="request a new candidate, retaining prior revisions")
    revise.add_argument("--run", required=True)
    revise.add_argument("--reason", required=True)
    auto = subs.add_parser("auto", help="Agent generation -> actual render -> Critic -> bounded retry")
    auto.add_argument("--run", required=True)
    doctor = subs.add_parser("doctor", help="check model imports in the single configured runtime")
    doctor.add_argument("--runtime", required=True)
    search = subs.add_parser("search", help="search public national standards or configured web catalog")
    search.add_argument("--run", required=True)
    search.add_argument("--query", required=True)
    search.add_argument("--catalog", choices=("national_standards", "web"), default="national_standards")
    fetch = subs.add_parser("fetch", help="read and snapshot a public reference document")
    fetch.add_argument("--run", required=True)
    fetch.add_argument("--url", required=True)
    args = vars(parser.parse_args())
    action = args.pop("action")
    if action == "init":
        args["source"] = args.pop("input")
        action = "start"
    try:
        if action == "prepare":
            from .photo import prepare_input
            result = prepare_input(**args)
        elif action == "export":
            from .delivery import export
            result = export(**args)
        elif action == "doctor":
            from .runtime import doctor as check
            result = check(args["runtime"])
        else:
            result = getattr(workflow, action)(**args)
    except (ValueError, OSError) as exc:
        parser.exit(2, str(exc) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
