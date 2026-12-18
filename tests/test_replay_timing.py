"""HDF5 clock is authoritative; rough visual estimates remain diagnostic."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from envs.common.recording import recording_times
from envs.common.replay.observations import compare


class ReplayTimingTests(unittest.TestCase):
    def test_missing_timestamps_use_declared_cadence_and_mismatch_is_rejected(self):
        rec = {'qpos': np.zeros((3, 14))}
        np.testing.assert_allclose(recording_times(rec, 30), [0, 1/30, 2/30])
        rec['time_s'] = np.array([0., .1, .2])
        with self.assertRaisesRegex(ValueError, 'timestamps disagree'):
            recording_times(rec, 30)

    def evaluate(self, change=None):
        times = np.arange(17)/240
        names = [f'{side}_joint{j}' for side in ('LeftArm','RightArm') for j in range(1,9)]
        arrays = dict(time_s=times, object_angle_rad=np.ones(17), q=np.zeros((17,16)),
                      reference_frame=times*30, robot_contact_force_world_n=np.zeros((17,3)))
        cfg = dict(expert={}, replay={})
        report = dict(config=cfg, physics_hz=240, fps=30, robot_joint_names=names)
        if change:
            change(arrays, report)
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            np.savez(out/'observations.npz', time_s=np.arange(3)/30,
                     angle_rad=np.zeros(3), qpos_recorded=np.zeros((3,14)))
            np.savez(out/'trajectory.npz', **arrays)
            with patch('envs.common.replay.projection.compare_images',return_value={'status':'FAIL'}):
                return compare(out,report)

    def test_rough_video_mismatch_does_not_fail_recorded_timing(self):
        result=self.evaluate()
        self.assertEqual(result['status'],'PASS')
        self.assertFalse(result['diagnostics']['object_motion_agreement'])
        self.assertFalse(result['diagnostics']['image_alignment'])

    def test_wrong_reference_time_fails(self):
        self.assertEqual(self.evaluate(lambda a,r:a['reference_frame'].__iadd__(1))['status'],'FAIL')

    def test_wrong_recorded_robot_motion_fails(self):
        self.assertEqual(self.evaluate(lambda a,r:a['q'].__setitem__((slice(None),0),.4))['status'],'FAIL')

    def test_explicit_measured_visual_protocol_still_checks_visuals(self):
        result=self.evaluate(lambda a,r:r['config']['replay'].update(validation_protocol='measured_visual_track'))
        self.assertEqual(result['status'],'FAIL')

    def test_force_peak_remains_mandatory(self):
        def force(a,r):
            r['config'].update(control_hz=30)
            r['config']['replay']['force_calibration']=dict(peak_n=9.6, window_frames=[0,2])
            a['robot_contact_force_world_n'][:,2]=-13
        self.assertEqual(self.evaluate(force)['status'],'FAIL')


if __name__=='__main__':
    unittest.main()
