"""Submit the bundled synthetic program, honestly labelled as an offline fixture.

Run from any directory; this is a protocol/compiler demo, not model inference.
"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from object_builder.io_utils import read, write
from object_builder.workflow import start, submit

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--run", type=Path, required=True)
args = parser.parse_args()
state = start(Path(__file__).with_name("input.json"), args.run)
request = read(args.run / state["pending"]["path"])
response = {"request_id": request["request_id"], "request_sha256": request["request_sha256"],
            "producer": {"kind": "fixture", "name": "bundled synthetic hinged-panel program"},
            "result": read(Path(__file__).with_name("object.json"))}
write(args.run / "fixture-response.json", response)
state = submit(args.run, args.run / "fixture-response.json")
print(state["status"], state["pending"]["path"])
