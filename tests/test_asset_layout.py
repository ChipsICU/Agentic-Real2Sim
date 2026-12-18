"""Shared asset layout and complete, nonempty local manifests."""
import hashlib
import json
from pathlib import Path
import unittest


class AssetLayoutTests(unittest.TestCase):
    def test_task_and_environment_assets_share_layout(self):
        root = Path(__file__).resolve().parents[1] / 'assets'
        for category in ('tasks', 'environments'):
            for asset in (root / category).iterdir():
                with self.subTest(asset=asset.name):
                    self.assertEqual({p.name for p in asset.iterdir()},
                                     {'README.md', 'model', 'metadata'})
                    manifest_path = asset / 'metadata/provenance.json'
                    manifest = json.loads(manifest_path.read_text())
                    self.assertEqual(manifest['schema_version'], 1)
                    actual = {str(p.relative_to(asset)) for p in asset.rglob('*')
                              if p.is_file() and p != manifest_path}
                    self.assertTrue(manifest['files_sha256'])
                    self.assertEqual(set(manifest['files_sha256']), actual)
                    for name, expected in manifest['files_sha256'].items():
                        path = asset / name
                        if path.name != 'README.md' and 'nvidia' not in path.parts:
                            self.assertRegex(path.name, r'^[a-z0-9_]+\.[a-z0-9]+$')
                        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected)
                    if ':' not in manifest['entrypoint']:
                        self.assertTrue((asset / manifest['entrypoint']).is_file())


if __name__ == '__main__':
    unittest.main()
