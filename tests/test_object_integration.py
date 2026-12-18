"""Asset handoff, native config and immutable source payload regression tests."""
import json
from pathlib import Path
import tempfile
import unittest

from envs.common.asset_package import copy_payload, digest, install_builder_asset
from envs.common.config import REPO
from envs.common.object_scene import load_config


class ObjectIntegrationTests(unittest.TestCase):
    def test_each_preparation_uses_native_task_assets(self):
        from envs.common.expert.interface import TASK_CONFIGS
        for task in ('toolbox', 'computer', 'computer_plug'):
            cfg = load_config(REPO / 'env_cfg' / f'{task}.json')
            self.assertEqual(Path(cfg['task']), REPO / 'assets/tasks' / task)
            self.assertEqual(Path(cfg['table']), REPO / 'assets/environments/workbench')
            self.assertEqual(cfg['robot'], 'split_aloha')
            self.assertEqual(task in TASK_CONFIGS, task != 'computer')
        with self.assertRaises(ValueError):
            load_config(REPO / 'env_cfg/laptop.json')

    def test_builder_handoff_normalizes_references_preserving_source(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder);bundle = root / 'bundle';bundle.mkdir()
            (bundle / 'object.usda').write_text('#usda 1.0\n( defaultPrim = "Object" )\ndef Xform "Object" { asset inputs:file = @rough-map.bin@ }\n')
            (bundle / 'rough-map.bin').write_bytes(b'unchanged texture bytes')
            (bundle / 'package-validation.json').write_text(json.dumps({'status': 'PASS', 'checks': {'independently_reopened_asset_bytes': True}, 'scope': 'unit fixture'}))
            (bundle / 'manifest.json').write_text(json.dumps({'files': {
                p.name: digest(p) for p in bundle.iterdir()}}))
            before = {p.name: digest(p) for p in bundle.iterdir()}
            asset = install_builder_asset(bundle, root / 'assets/example', 'example', 'fixture')
            self.assertEqual((asset / 'model/rough_map.bin').read_bytes(), b'unchanged texture bytes')
            self.assertIn('@rough_map.bin@', (asset / 'model/scene.usda').read_text())
            manifest = json.loads((asset / 'metadata/provenance.json').read_text())
            self.assertFalse(manifest['robot_task_validated'])
            self.assertEqual(manifest['entrypoint'], 'model/scene.usda')
            self.assertEqual(before, {p.name: digest(p) for p in bundle.iterdir()})
            with self.assertRaises(ValueError):
                install_builder_asset(bundle, asset, 'example', 'fixture')
            (bundle / 'rough-map.bin').write_bytes(b'corrupt')
            with self.assertRaises(ValueError):
                install_builder_asset(bundle, root / 'assets/other', 'other', 'fixture')

    def test_dependency_escape_and_normalization_collisions_fail(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder);bundle = root / 'bundle';bundle.mkdir()
            (root / 'outside.bin').write_bytes(b'outside')
            (bundle / 'object.usda').write_text('@../outside.bin@')
            with self.assertRaises(ValueError):
                copy_payload(bundle / 'object.usda', root / 'out')
            for name in ('a-b.bin', 'a_b.bin'):
                (bundle / name).write_bytes(b'data')
            (bundle / 'object.usda').write_text('@a-b.bin@ @a_b.bin@')
            with self.assertRaises(ValueError):
                copy_payload(bundle / 'object.usda', root / 'out')

    def test_no_root_level_payload_or_script_dispatch(self):
        for name in ('toolbox', 'computer'):
            self.assertFalse((REPO / name).exists())
        self.assertFalse((REPO / 'envs/common/imported_task.py').exists())
