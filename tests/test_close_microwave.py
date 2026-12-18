"""Task-specific angle conventions, source fidelity and passive closure."""
import hashlib
import json
import math
import copy
import tempfile
import unittest
import numpy as np
from envs.close_microwave.config import CONFIG, ROOT, load_config, asset_dir
from envs.close_microwave.mechanism import (DoorState, door_passive, load_profile, hook_insertion,
                                          latch_resistance, entry_angle, mesh_plane_entry_angle,
                                          closing_speed, ClosingController)
from envs.close_microwave.replay import door_angles, load_recording, playback_schedule
from envs.common.recorded_motion import body_poses


class MicrowaveTests(unittest.TestCase):
    def test_elastic_closed_stop_is_bounded_and_keeps_zero_rest_angle(self):
        raw = json.loads(CONFIG.read_text())
        for compression in (-.1, .6, float('nan')):
            cfg=copy.deepcopy(raw)
            cfg['door']['closed_stop_compression_deg']=compression
            with tempfile.NamedTemporaryFile(mode='w',suffix='.json',dir=CONFIG.parent) as f:
                json.dump(cfg,f);f.flush()
                with self.assertRaisesRegex(ValueError,'Closed stop compression'):
                    load_config(f.name)
        cfg=load_config();cfg['door']['closed_stop_compression_deg']=.5
        profile=load_profile(cfg)
        self.assertEqual(profile['door']['closed_stop_compression_deg'],.5)
        self.assertEqual(door_passive(0.,0.,True,profile),0.)
        self.assertGreater(door_passive(math.radians(-.25),0.,True,profile),0.)

    def test_invalid_camera_and_export_settings_are_rejected(self):
        raw = json.loads(CONFIG.read_text())
        for section, key, value in [('front_camera', 'rpy_deg', [float('nan'), 0, 0]),
                                    ('front_camera', 'rpy_deg', [0, 0]),
                                    ('export_quality', 'supersample', .5),
                                    ('export_quality', 'crf', 52)]:
            cfg = copy.deepcopy(raw)
            cfg[section][key] = value
            with tempfile.NamedTemporaryFile(mode='w', suffix='.json', dir=CONFIG.parent) as f:
                json.dump(cfg, f)
                f.flush()
                with self.assertRaises(ValueError):
                    load_config(f.name)

    def test_asset_bytes_match_import_provenance(self):
        root = ROOT / 'assets/tasks/close_microwave'
        provenance = json.loads((root / 'metadata/provenance.json').read_text())
        self.assertEqual(provenance['asset_id'], 'microwave_oven')
        self.assertEqual(asset_dir(load_config()), root)
        for name, digest in provenance['files_sha256'].items():
            self.assertEqual(hashlib.sha256((root / name).read_bytes()).hexdigest(), digest)

    def test_demonstration_angles_stay_inside_physical_range(self):
        cfg = load_config()
        self.assertEqual(cfg['door']['upper_deg'], 105)
        self.assertEqual(cfg['door']['initial_deg'], 90)
        angles = door_angles(cfg, 600)
        self.assertEqual(angles[0], 90)
        self.assertEqual(angles[-1], 0)
        self.assertTrue(np.all(np.diff(angles) <= 1e-10))
        self.assertTrue(np.all((angles >= 0) & (angles <= 105)))
        with self.assertRaises(ValueError):
            door_angles(cfg, 601)

    def test_latch_and_continuous_success_hold(self):
        cfg = load_config()
        state = DoorState(cfg)
        self.assertFalse(state.latched)
        state.update(math.radians(1), 0, .5)
        self.assertFalse(state.success)  # Near closed without latching is insufficient.
        state.update(0, -.001, .1)
        self.assertTrue(state.latched)
        self.assertFalse(state.success)
        state.update(0, 0, .2)
        self.assertTrue(state.success)
        state.update(.1, 0, .01)
        self.assertFalse(state.success)

    def test_peak_near_latch_and_no_constant_closing_force(self):
        cfg = load_config()
        profile = load_profile(cfg)
        original = json.loads((asset_dir(cfg) / 'metadata/mechanism_profile.json').read_text())
        self.assertAlmostEqual(profile['door']['max_angle_rad'], math.radians(105))
        self.assertAlmostEqual(original['door']['max_angle_rad'], math.radians(110))
        self.assertAlmostEqual(door_passive(0, -1e-9, False, profile), 9.6 * .352, places=7)
        self.assertAlmostEqual(door_passive(math.pi / 2, 0, False, profile), 0)

    def test_recorded_arrays_and_forward_kinematics(self):
        source = ROOT / 'data/real/close_microwave/data/episode_0.hdf5'
        if not source.exists():
            self.skipTest('Local demonstration is not distributed in Git')
        recorded, images = load_recording(source)
        self.assertEqual(recorded['qpos'].shape, (600, 14))
        self.assertEqual(images['cam_high'], [600, 480, 640, 3])
        self.assertTrue(np.all(recorded['qpos'][:, 7:] == recorded['qpos'][0, 7:]))
        names, poses = body_poses(recorded['qpos'][::100, :7])
        from envs.peg_insertion.real_replay.reconstruct import kinematics
        expected = kinematics(recorded['qpos'][:, :7], 30)
        self.assertEqual(names, expected['body_names'])
        np.testing.assert_allclose(poses, expected['poses'][::100], atol=1e-12)

    def test_hook_depth_and_resistance_follow_geometry(self):
        profile = load_profile(load_config())
        angle = entry_angle(profile)
        self.assertAlmostEqual(math.degrees(angle), 2.65, places=6)
        self.assertAlmostEqual(math.degrees(mesh_plane_entry_angle(profile)), 2.83447144, places=6)
        self.assertAlmostEqual(hook_insertion(angle, profile)[0], 0, places=12)
        self.assertAlmostEqual(hook_insertion(0, profile)[0], .017, places=9)
        self.assertEqual(latch_resistance(angle + .01, -.01, profile), 0)
        self.assertEqual(latch_resistance(0, .01, profile), 0)
        torques = [latch_resistance(x, -.008, profile) for x in np.linspace(angle, 0, 50)]
        self.assertTrue(np.all(np.diff(torques) >= 0))
        self.assertAlmostEqual(torques[-1] / .352, 9.6)

    def test_engagement_boundary_and_compression_derivative(self):
        cfg = load_config()
        profile = load_profile(cfg)
        for degrees in (2.65, 2.66, 10, 12, 90, 105):
            self.assertEqual(hook_insertion(math.radians(degrees), profile)[0], 0.)
            self.assertEqual(latch_resistance(math.radians(degrees), -.01, profile), 0.)
        self.assertGreater(latch_resistance(math.radians(2.64), -.01, profile), 0.)
        for degrees in (1, 2, 2.5):
            angle, eps = math.radians(degrees), 1e-6
            depth, arm = hook_insertion(angle, profile)
            derivative = (hook_insertion(angle - eps, profile)[0]
                          - hook_insertion(angle + eps, profile)[0]) / (2 * eps)
            self.assertGreater(depth, 0.)
            self.assertAlmostEqual(arm, derivative, places=8)
            self.assertAlmostEqual(closing_speed(angle, profile) * .352, .003)
        self.assertAlmostEqual(closing_speed(math.radians(12), profile), .35)

    def test_controller_builds_bounded_force_and_does_not_cancel_load(self):
        profile = load_profile(load_config())
        controller = ClosingController(profile)
        # A stopped, obstructed hook causes force to rise up to the cap.
        efforts = [controller.effort(.02, 0, .001) for _ in range(2000)]
        self.assertLess(efforts[-1], efforts[0])
        self.assertAlmostEqual(min(efforts), -9.6 * .352)
        self.assertEqual(controller.effort(0, 0, .001, latched=True), 0)

    def test_time_warp_slows_hook_insertion_and_keeps_source_order(self):
        cfg = load_config()
        cfg['replay']['slow_close'] = True
        raw = door_angles(cfg, 600)
        mapping, angles = playback_schedule(cfg, raw, 30)
        self.assertGreater(len(mapping), 600)
        self.assertEqual(mapping[0], 0)
        self.assertEqual(mapping[-1], 599)
        self.assertTrue(np.all(np.diff(mapping) >= 0))
        np.testing.assert_allclose(mapping[:185], np.arange(185), atol=1e-10)
        mask = (angles[:-1] < math.degrees(entry_angle(load_profile(cfg)))) & (angles[:-1] > .1)
        speed = np.abs(np.diff(np.radians(angles))) * 30 * .352
        self.assertLessEqual(speed[mask].max(), .00301)
        cfg['replay']['slow_close'] = False
        mapping, angles = playback_schedule(cfg, raw, 30)
        np.testing.assert_allclose(mapping, np.arange(600), atol=1e-8)

    def test_default_replay_preserves_30hz_source_timing(self):
        cfg = load_config()
        self.assertFalse(cfg['replay']['slow_close'])
        self.assertEqual(cfg['replay']['fps'], 30)
        source = ROOT / 'data/real/close_microwave/data/episode_0.hdf5'
        if not source.exists():
            self.skipTest('Local demonstration is not distributed in Git')
        recorded, _ = load_recording(source)
        raw = door_angles(cfg, len(recorded['qpos']))
        mapping, angles = playback_schedule(cfg, raw, cfg['replay']['fps'])
        np.testing.assert_array_equal(mapping, np.arange(len(recorded['qpos'])))
        np.testing.assert_array_equal(angles, raw)
        self.assertEqual(len(mapping) / cfg['replay']['fps'], 20)

    def test_third_view_gap_is_preserved_until_final_press(self):
        from envs.close_microwave.third_view import reference_indices
        cfg = load_config()
        angles = door_angles(cfg, 600)
        ref = reference_indices(600, cfg['third_view_comparison']['offset_frames'], 740)
        focus = (ref >= 11 * 30) & (ref < 15 * 30)
        self.assertEqual(int(focus.sum()), 120)
        self.assertTrue(np.all(angles[focus] > 0))
        self.assertLessEqual(float(angles[focus].max()), 2.5)
        self.assertLess(float(angles[focus][-1]), float(angles[focus][0]))
        self.assertEqual(angles[364], 0)
        self.assertTrue(np.all(angles[364:] == 0))
        np.testing.assert_array_equal(ref, np.arange(600) + 101)
        with self.assertRaises(ValueError):
            reference_indices(600, 141, 740)


if __name__ == '__main__':
    unittest.main()
