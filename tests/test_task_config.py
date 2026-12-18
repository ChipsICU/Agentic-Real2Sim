"""Task overrides must not mutate shared robot/environment assets or defaults."""
import json
from pathlib import Path
import tempfile
import unittest
from envs.common.config import load_task_config
from envs.peg_insertion.paths import CONFIG, PACKAGE, ROBOT_USD, ROBOT_XML


class TaskConfigTest(unittest.TestCase):
    def test_shared_assets_and_independent_overrides(self):
        original = CONFIG.read_bytes()
        defaults = load_task_config(CONFIG)
        cfg = json.loads(original)
        cfg['environment']['room'] = None
        cfg['lighting']['ceiling_intensity'] = 9000
        cfg['rendering']['iso'] = 320
        cfg['rendering']['subframes'] = 4
        cfg['layout']['task']['socket_translation_m'][0] += .002
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', dir=CONFIG.parent) as f:
            json.dump(cfg, f); f.flush()
            custom = load_task_config(f.name)
        self.assertFalse(custom['layout']['reference_room'])
        self.assertEqual(custom['layout']['lighting']['ceiling_intensity'], 9000)
        self.assertEqual(custom['render_subframes'], 4)
        self.assertEqual(defaults['rendering']['iso'], 600)
        self.assertEqual(CONFIG.read_bytes(), original)
        self.assertTrue(ROBOT_USD.is_relative_to(PACKAGE / 'robots/split_aloha'))
        self.assertTrue(ROBOT_XML.is_relative_to(PACKAGE / 'robots/split_aloha/assets/piper'))
        self.assertEqual(Path(custom['table']), PACKAGE / 'assets/environments/workbench')


if __name__ == '__main__':
    unittest.main()
