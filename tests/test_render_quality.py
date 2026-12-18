"""Old episode configs must not restore noisy offline capture defaults."""
import unittest
from unittest.mock import patch
from envs.common import rendering


class RenderQualityTest(unittest.TestCase):
    def test_old_configs_keep_exposure_and_upgrade_offline_sampling(self):
        options = rendering.render_options(dict(iso=320, subframes=2,
            path_tracing_spp=16, path_tracing_total_spp=64,
            direct_samples=32, reflection_samples=32))
        self.assertEqual(options['iso'], 320)
        self.assertEqual(options['subframes'], 32)
        self.assertEqual(options['direct_samples'], 8)
        self.assertEqual(options['reflection_samples'], 8)
        self.assertEqual(options['path_tracing_total_spp'], 256)

    def test_explicit_diagnostic_override(self):
        self.assertEqual(rendering.render_options(subframes=2)['subframes'], 2)
        self.assertEqual(rendering.render_options({'subframes': 64})['subframes'], 64)

    def test_live_view_does_not_inherit_offline_cost(self):
        options = rendering.render_options({'subframes': 32, 'iso': 200}, 'interactive')
        self.assertEqual(options['subframes'], rendering.LIVE_SUBFRAMES)
        self.assertEqual(options['iso'], 200)

    def test_invalid_settings_are_rejected_before_startup(self):
        for options in ({'subframes': True}, {'subframes': 1.5}, {'subframes': 257},
                        {'iso': float('nan')}, {'reflection_samples': 1.5},
                        {'unknown': 1}, {'renderer': 'bad'}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                rendering.render_options(options)

    def test_repeat_configuration_keeps_explicit_capture_override(self):
        import sys
        import types
        values = {}
        settings = types.SimpleNamespace(set=values.__setitem__, get=values.get)
        carb = types.ModuleType('carb')
        carb.settings = types.SimpleNamespace(get_settings=lambda: settings)
        with patch.dict(sys.modules, {'carb': carb}), \
             patch.object(rendering, '_ACTIVE_OVERRIDES', {}), \
             patch.object(rendering, '_ACTIVE_QUALITY', 'offline'):
            rendering.configure_rendering({'iso': 320}, subframes=2)
            rendering.configure_rendering()
            self.assertEqual(rendering.rendering_info()['subframes'], 2)
            self.assertEqual(values['/rtx/post/aa/op'], 4)
            self.assertFalse(values['/rtx/post/motionblur/enabled'])
            self.assertFalse(values['/rtx-transient/dlssg/enabled'])


if __name__ == '__main__':
    unittest.main()
