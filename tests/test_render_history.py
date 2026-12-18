"""Capture must invalidate pose history without advancing the simulation."""

import sys
import types
import unittest
from unittest.mock import patch
from envs.common.rendering import capture_state, CAPTURE_SUBFRAMES


class RenderHistoryTest(unittest.TestCase):
    def setUp(self):
        self.active = patch('envs.common.rendering._ACTIVE_OVERRIDES', {})
        self.active.start()
        self.addCleanup(self.active.stop)

    def test_each_capture_resets_history_before_rendering_same_physics_time(self):
        calls = []
        dispatcher = types.ModuleType("carb.eventdispatcher")
        dispatcher.get_eventdispatcher = lambda: types.SimpleNamespace(
            dispatch_event=lambda name: calls.append(("reset", name))
        )
        carb = types.ModuleType("carb")
        carb.eventdispatcher = dispatcher
        rep = types.ModuleType("omni.replicator.core")
        rep.orchestrator = types.SimpleNamespace(
            step=lambda **kw: calls.append(("render", kw))
        )
        omni = types.ModuleType("omni")
        replicator = types.ModuleType("omni.replicator")
        omni.replicator = replicator
        replicator.core = rep
        with patch.dict(
            sys.modules,
            {
                "carb": carb,
                "carb.eventdispatcher": dispatcher,
                "omni": omni,
                "omni.replicator": replicator,
                "omni.replicator.core": rep,
            },
        ):
            capture_state()
            capture_state(subframes=64)
            capture_state(subframes=4, reset=False, pause_timeline=False)
        self.assertEqual([c[0] for c in calls], ["reset", "render", "reset", "render", "render"])
        self.assertEqual(calls[0][1], "omni.rtx.ForceResetAccumulation")
        rendered = [options for kind, options in calls if kind == 'render']
        self.assertEqual([options['rt_subframes'] for options in rendered], [CAPTURE_SUBFRAMES, 64, 4])
        for options in rendered:
            self.assertEqual(options["delta_time"], 0.0)
            self.assertTrue(options["wait_for_render"])
        self.assertTrue(rendered[0]['pause_timeline'])
        self.assertFalse(rendered[-1]['pause_timeline'])


if __name__ == "__main__":
    unittest.main()
