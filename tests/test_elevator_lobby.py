"""Check portability of the two elevator environments without starting Isaac."""
import hashlib
import json
from pathlib import Path
import re
import unittest


ASSET = Path(__file__).resolve().parents[1] / 'assets/environments/elevator_lobby'


class ElevatorLobbyTest(unittest.TestCase):
    def test_sources(self):
        provenance = json.loads((ASSET / 'metadata/provenance.json').read_text())
        for record in provenance['files']:
            path = ASSET / record['path']
            with self.subTest(path=path):
                self.assertEqual(path.stat().st_size, record['bytes'])
                with path.open('rb') as stream:
                    digest = hashlib.sha256()
                    for chunk in iter(lambda: stream.read(1 << 20), b''):
                        digest.update(chunk)
                self.assertEqual(digest.hexdigest(), record['sha256'])

    def test_local_references(self):
        model = ASSET / 'model'
        paths = []
        for variant in ('agent', 'gaussian'):
            usd = (model / (variant + '.usda')).read_text()
            self.assertIn('@./shared.usdc@', usd)
            self.assertEqual('gaussians/' in usd, variant == 'gaussian')
            paths.extend((model, asset) for asset in re.findall(r'@([^@]+)@', usd))
        for base, path in paths:
            with self.subTest(path=path):
                self.assertFalse(Path(path).is_absolute())
                self.assertTrue((base / path).is_file())
                self.assertTrue((base / path).resolve().is_relative_to(model))
