from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from object_builder import contracts as c
from object_builder.agent import result_from_message
from object_builder.geometry import build, tube
from object_builder.io_utils import read

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class InspectionGeometryTests(unittest.TestCase):
    def setUp(self):
        self.spec = read(EXAMPLES / "object.json")
        self.source = read(EXAMPLES / "input.json")

    def test_independent_object_has_no_fabricated_attachment(self):
        self.spec["joints"] = []
        self.spec["probes"] = []
        with self.assertRaisesRegex(ValueError, "disconnected"):
            c.validate_spec(self.spec, self.source)
        self.spec["free_roots"] = ["lid"]
        c.validate_spec(self.spec, self.source)
        self.spec["free_roots"] = ["lid", "lid"]
        with self.assertRaisesRegex(ValueError, "distinct"):
            c.validate_spec(self.spec, self.source)

    def test_detail_camera_parallel_up_rejected(self):
        self.spec["views"] = [{"id":"part", "center_m":[0,0,0], "size_m":[.1,.1,.1],
                               "direction":[0,0,2], "source":["input:description"]}]
        with self.assertRaisesRegex(ValueError, "parallel"):
            c.validate_spec(self.spec, self.source)

    def test_inspection_pose_rejects_unknown_duplicate_and_out_of_range_joints(self):
        joint = self.spec["joints"][0]
        pose = {"joint": joint["id"], "position": joint["limits"][0]}
        view = {"id":"opened", "center_m":[0,0,0], "size_m":[.2,.2,.2],
                "direction":[1,-1,1], "source":["input:description"], "joint_positions":[pose]}
        self.spec["views"] = [view]
        c.validate_spec(self.spec, self.source)
        pose["position"] = joint["limits"][1] + .1
        with self.assertRaisesRegex(ValueError, "outside limits"):
            c.validate_spec(self.spec, self.source)
        pose["position"] = joint["limits"][0]
        view["joint_positions"].append(dict(pose))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            c.validate_spec(self.spec, self.source)
        view["joint_positions"] = [{"joint":"missing", "position":0}]
        with self.assertRaisesRegex(ValueError, "known movable"):
            c.validate_spec(self.spec, self.source)

    def test_dielectric_requires_physical_units_and_valid_transmission(self):
        material = self.spec["materials"][0]
        optical = {"ior":1.49, "transmission_color":[.98,.99,1.],
                   "attenuation_distance_m":.1, "thin_walled":True}
        material["dielectric"] = optical
        c.validate_spec(self.spec, self.source)
        optical["attenuation_distance_m"] = 0
        with self.assertRaises(ValueError):
            c.validate_spec(self.spec, self.source)
        optical["attenuation_distance_m"] = .1
        optical["transmission_color"] = [1.,1.,1.1]
        with self.assertRaises(ValueError):
            c.validate_spec(self.spec, self.source)

    def test_tube_is_closed_and_reports_actual_centerline(self):
        path = [[0,0,0],[0,0,.3],[.4,0,.3]]
        vertices, faces = tube(path, .005)
        edges = {}
        for face in faces:
            for a,b in zip(face, face[1:]+face[:1]):
                edges[a,b] = edges.get((a,b),0)+1
        self.assertTrue(all(n==1 and edges.get((b,a))==1 for (a,b),n in edges.items()))
        self.assertEqual(len(vertices), 50)
        shape = self.spec["links"][0]["shapes"][0]
        del shape["size_m"]
        shape.update(kind="tube", path_m=path, radius_m=.005, collision="none")
        with tempfile.TemporaryDirectory() as root:
            report = build(self.spec, self.source, Path(root))
        self.assertAlmostEqual(report["tube_centerline_lengths_m"][shape["id"]], .7)
        shape["collision"] = "convex"
        with self.assertRaisesRegex(ValueError, "whole-cable"):
            c.validate_spec(self.spec, self.source)

    def test_repeated_colliders_remain_distinct(self):
        shape = self.spec["links"][0]["shapes"][0]
        shape["repeat_offsets_m"] = [[0,0,0],[.4,0,0]]
        with tempfile.TemporaryDirectory() as root:
            build(self.spec,self.source,Path(root))
            meshes = read(Path(root)/"geometry.json")["meshes"]
        self.assertNotEqual(meshes[0]["id"],meshes[1]["id"])
        self.assertAlmostEqual(meshes[1]["vertices_m"][0][0]-meshes[0]["vertices_m"][0][0],.4)

    def test_label_is_portable_texture_and_cannot_be_collider(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("optional Pillow unavailable")
        shape = self.spec["links"][0]["shapes"][0]
        shape.update(kind="label",text="Port 8",collision="none")
        with tempfile.TemporaryDirectory() as root:
            build(self.spec,self.source,Path(root))
            record=read(Path(root)/"geometry.json")["meshes"][0]
            self.assertFalse(Path(record["texture_file"]).is_absolute())
            with Image.open(Path(root)/record["texture_file"]) as texture:
                self.assertEqual(texture.mode,"RGBA")
                self.assertGreater(texture.getchannel("A").getextrema()[1],0)
        shape["collision"]="convex"
        with self.assertRaisesRegex(ValueError,"label geometry"):
            c.validate_spec(self.spec,self.source)

    def test_group_bounds_exclude_unrelated_parts_and_include_instance_offsets(self):
        shape = self.spec["links"][0]["shapes"][0]
        shape.update(bounds_group="shell", repeat_offsets_m=[[0,0,0],[.4,0,0]])
        with tempfile.TemporaryDirectory() as root:
            report=build(self.spec,self.source,Path(root))
        bounds=report["group_bounds_m"]["shell"]
        self.assertEqual(len(bounds["meshes"]),2)
        self.assertAlmostEqual(bounds["size"][0],shape["size_m"][0]+.4)
        self.assertAlmostEqual(bounds["size"][2],shape["size_m"][2])

    def test_multiline_label_metadata_tracks_font_and_pixels(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("optional Pillow unavailable")
        shape=self.spec["links"][0]["shapes"][0]
        shape.update(kind="label",text="TP-LINK\\nPort 8",collision="none")
        with tempfile.TemporaryDirectory() as root:
            build(self.spec,self.source,Path(root))
            record=read(Path(root)/"labels"/(shape["id"]+".json"))
        self.assertEqual(record["text"],"TP-LINK\nPort 8")
        self.assertGreater(record["size_px"][1],100)
        self.assertEqual(len(record["texture_sha256"]),64)

    def test_envelope_identity_checked_before_unwrapping(self):
        request = {"request_id":"q1","request_sha256":"sha"}
        result = {"decision":"stop"}
        envelope = {**request,"producer":{"kind":"agent","name":"model"},"result":result}
        self.assertEqual(result_from_message(result,request),result)
        self.assertEqual(result_from_message(envelope,request),result)
        envelope["request_id"] = "q2"
        with self.assertRaisesRegex(ValueError,"stale"):
            result_from_message(envelope,request)
