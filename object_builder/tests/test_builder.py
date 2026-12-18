"""Offline checks. These fixtures never claim simulator or model execution."""
from copy import deepcopy
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from object_builder import contracts as c, workflow as w
from object_builder.geometry import mesh
from object_builder.io_utils import read, write, verify

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class BuilderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = read(EXAMPLES / "input.json")
        self.spec = read(EXAMPLES / "object.json")
        self.input = self.root / "input.json"
        write(self.input, self.source)
        self.run = self.root / "run"

    def begin(self, budget=4):
        return w.start(self.input, self.run, budget)

    def reply(self, result, state=None):
        state = state or w.status(self.run)
        request = read(self.run / state["pending"]["path"])
        path = self.root / "response.json"
        write(path, {"request_id": request["request_id"], "request_sha256": request["request_sha256"],
                     "producer": {"kind": "fixture", "name": "unit test"}, "result": result})
        return path

    def candidate(self, budget=4):
        self.begin(budget)
        return w.submit(self.run, self.reply(self.spec))

    def review(self, decision="revise", status="UNKNOWN"):
        return {"decision": decision, "checks": [{"requirement": "open_lid", "status": status,
                "evidence": ["candidate:static-report.json"], "reason": "No actual simulator evidence"}],
                "reason": "fixture", "instructions": ["Change explicit assumption"]}

    def test_standalone_copy_import_and_cli_without_site_packages(self):
        copy = self.root / "object_builder"
        shutil.copytree(Path(__file__).resolve().parents[1], copy, ignore=shutil.ignore_patterns("__pycache__"))
        result = subprocess.run([sys.executable, "-I", "-S", str(copy), "--help"], cwd=self.root, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("simulate", result.stdout)
        # Execute the copied package's full generation outside this repository.
        result = subprocess.run([sys.executable, "-I", "-S", str(copy / "examples/fixture.py"),
                                 "--run", str(self.root / "copied-run")], cwd=self.root, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        verify(self.root / "copied-run/revisions/r0001")

    def test_compiles_real_geometry_and_manifest(self):
        state = self.candidate()
        candidate = self.run / "revisions" / state["current"]
        verify(candidate)
        self.assertIn("v ", (candidate / "object.obj").read_text())
        self.assertEqual(read(candidate / "static-report.json")["simulation"], "NOT_EVALUATED")

    def test_source_mass_cannot_be_silently_changed(self):
        self.spec["properties"][0]["value"] = 3.
        with self.assertRaisesRegex(ValueError, "input property changed"):
            c.validate_spec(self.spec, self.source)

    def test_invalid_graph_cycle_and_missing_link_rejected(self):
        self.spec["joints"][0]["parent"] = "lid"
        with self.assertRaisesRegex(ValueError, "cyclic"):
            c.validate_spec(self.spec, self.source)

    def test_invalid_units_and_unknown_properties(self):
        self.spec["properties"][0]["unit"] = "g"
        with self.assertRaises(ValueError):
            c.validate_spec(self.spec, self.source)
        self.spec = read(EXAMPLES / "object.json")
        self.spec["properties"][0]["origin"] = "unknown"
        with self.assertRaisesRegex(ValueError, "null"):
            c.validate_spec(self.spec, self.source)

    def test_fabricated_measurement_and_circular_evidence_rejected(self):
        prop = {"id": "new_mass", "value": .2, "unit": "kg", "origin": "user_measurement",
                "evidence": ["input:description"]}
        self.spec["properties"].append(prop)
        with self.assertRaisesRegex(ValueError, "must come from input"):
            c.validate_spec(self.spec, self.source)
        prop.update(origin="agent_estimate", evidence=["property:new_mass"])
        with self.assertRaisesRegex(ValueError, "cyclic property"):
            c.validate_spec(self.spec, self.source)

    def test_sphere_and_cylinder_have_closed_outward_triangles(self):
        for kind in ("sphere", "cylinder", "box"):
            shape = {"kind": kind, "id": kind, "radius_m": .1, "height_m": .3,
                     "size_m": [.2,.3,.4], "rpy_rad": [0,0,0], "center_m": [0,0,0]}
            vertices, faces = mesh(shape)
            edges = {}
            volume6 = 0
            for face in faces:
                a,b,c = [vertices[i] for i in face]
                volume6 += a[0]*(b[1]*c[2]-b[2]*c[1])+a[1]*(b[2]*c[0]-b[0]*c[2])+a[2]*(b[0]*c[1]-b[1]*c[0])
                for i,j in zip(face, face[1:]+face[:1]):
                    edges[i,j] = edges.get((i,j),0)+1
            self.assertGreater(volume6, 0)
            self.assertTrue(all(count == 1 and edges.get((j,i)) == 1 for (i,j), count in edges.items()))

    def test_input_photo_is_copied_and_unknown_mass_is_not_filled(self):
        # File transport fixture only: no claim that this tiny signature is a decoded photo.
        photo = self.root / "photo.png"; photo.write_bytes(b"\x89PNG\r\n\x1a\n")
        self.source["images"] = [{"id": "front", "path": "photo.png", "description": "transport fixture"}]
        self.source["properties"][0].update(value=None, origin="unknown")
        self.spec["properties"] = deepcopy(self.source["properties"])
        write(self.input, self.source)
        self.candidate()
        self.assertEqual(read(self.run / "input.json")["images"][0]["path"], "inputs/front.png")
        self.assertIsNone(read(self.run / "revisions/r0001/object.json")["properties"][0]["value"])

    def test_stale_and_tampered_request_rejected(self):
        state = self.begin()
        response = self.reply(self.spec)
        payload = read(response); payload["request_sha256"] = "wrong"; write(response, payload)
        with self.assertRaisesRegex(ValueError, "stale"):
            w.submit(self.run, response)
        response = self.reply(self.spec)
        with (self.run / state["pending"]["path"]).open("a") as file:
            file.write(" ")
        with self.assertRaisesRegex(ValueError, "request changed"):
            w.submit(self.run, response)

    def test_tampered_input_and_candidate_rejected(self):
        self.candidate()
        with (self.run / "revisions/r0001/object.obj").open("a") as file:
            file.write("tampered")
        with self.assertRaisesRegex(ValueError, "evidence changed"):
            w.submit(self.run, self.reply(self.review()))
        with (self.run / "input.json").open("a") as file:
            file.write(" ")
        with self.assertRaisesRegex(ValueError, "immutable input"):
            w.status(self.run)

    def test_no_physical_pass_from_static_geometry(self):
        self.candidate()
        with self.assertRaisesRegex(ValueError, "simulator probe"):
            w.submit(self.run, self.reply(self.review("accept", "PASS")))

    def test_unknown_required_condition_blocks_acceptance(self):
        self.candidate()
        with self.assertRaisesRegex(ValueError, "unsatisfied"):
            w.submit(self.run, self.reply(self.review("accept")))

    def test_revisions_preserve_old_candidate_and_budget(self):
        self.candidate(budget=2)
        state = w.submit(self.run, self.reply(self.review()))
        revised = deepcopy(self.spec); revised["description"] = "second candidate"
        state = w.submit(self.run, self.reply(revised, state))
        self.assertEqual(state["current"], "r0002")
        verify(self.run / "revisions/r0001")
        state = w.submit(self.run, self.reply(self.review(), state))
        self.assertEqual(state["status"], "BUDGET_EXHAUSTED")

    def test_bad_mesh_and_external_geometry_not_accepted(self):
        self.spec["links"][0]["shapes"][0]["path"] = "../../asset.obj"
        with self.assertRaisesRegex(ValueError, "extra"):
            c.validate_spec(self.spec, self.source)
        shape = {"id": "bad", "kind": "mesh", "vertices_m": [[0,0,0],[1,0,0],[2,0,0],[3,0,0]],
                 "triangles": [[0,1,2]], "rpy_rad": [0,0,0], "center_m": [0,0,0]}
        with self.assertRaisesRegex(ValueError, "degenerate"):
            mesh(shape)

    def test_missing_worker_stays_failed(self):
        self.candidate()
        state = w.simulate(self.run, str(self.root / "missing-python"))
        record = read(self.run / state["validations"][0]["path"] / "report.json")
        self.assertEqual(record["status"], "FAIL")
        self.assertEqual(state["status"], "WAITING_FOR_AGENT")


if __name__ == "__main__":
    unittest.main()
