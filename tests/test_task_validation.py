"""Task audits must reject partial motion and an unlatched final door."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from scripts.validate_tasks import inspect_trial, summarize


class TaskValidationTests(unittest.TestCase):
    def test_physics_only_run_does_not_claim_or_require_rgbd(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            trial=dict(name='physics',task='close_laptop',mode='expert',output=str(root/'episode'),
                physics_process={'returncode':0},validation={'status':'PASS'})
            (root/'summary.json').write_text(json.dumps(dict(physics_only=True,trials=[trial])))
            (root/'plan.json').write_text(json.dumps({'cases':[1]}))
            (root/'runs_before.json').write_text('{}')
            audit=dict(status='SUCCESS',checks={'complete_horizon':True})
            with patch('scripts.validate_tasks.inventory',return_value={}), \
                 patch('scripts.validate_tasks.inspect_trial',return_value=audit), \
                 patch('scripts.validate_tasks.audit_capture') as capture:
                result=summarize(root)
            self.assertEqual(result['status'],'PASS')
            self.assertEqual(result['validation_scope'],'physics_only')
            self.assertEqual(result['capture_passes'],0)
            self.assertEqual(result['trials'][0]['capture_validation']['status'],'NOT_REQUESTED')
            capture.assert_not_called()

    def test_failure_before_rollout_is_reported_without_hiding_other_trials(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            trial=dict(name='preflight_failure',task='close_laptop',mode='replay',
                output=str(root/'missing_trial'),physics_process={'returncode':1},
                identification_status='FAIL',diagnostic_error='contact reconstruction failed',
                validation={'status':'FAIL'})
            (root/'summary.json').write_text(json.dumps({'trials':[trial]}))
            (root/'plan.json').write_text(json.dumps({'cases':[1]}))
            (root/'runs_before.json').write_text('{}')
            with patch('scripts.validate_tasks.inventory',return_value={}):
                result=summarize(root)
            self.assertEqual(result['status'],'FAIL')
            self.assertEqual(result['attempted_trials'],1)
            self.assertEqual(result['reported_trials'],0)
            self.assertFalse(result['trials'][0]['task_passed'])
            self.assertIn('contact reconstruction failed',(root/'RESULTS.md').read_text())

    def test_closed_but_unlatched_door_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'report.json').write_text(json.dumps(dict(status='SUCCESS',
                planned_physics_steps=240, maximum_closed_hold_s=1.,
                checks=dict(full_reference=True), config=dict(expert=dict(success_hold_s=.3)))))
            np.savez(root/'trajectory.npz',time_s=np.arange(240)/240,
                object_angle_rad=np.zeros(240), object_velocity_rad_s=np.zeros(240),
                object_latched=np.zeros(240,dtype=bool),contact_force_world_n=np.ones((240,3)))
            audit=inspect_trial(root,'close_microwave','expert')
            self.assertTrue(audit['checks']['final_closed_and_stationary'])
            self.assertFalse(audit['checks']['final_latched'])

    def test_reported_success_cannot_hide_truncated_horizon(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'report.json').write_text(json.dumps(dict(status='SUCCESS',
                planned_physics_steps=100, checks=dict(full_reference=True))))
            np.savez(root/'trajectory.npz',time_s=np.arange(10)/240,
                contact_force_world_n=np.ones((10,3)))
            audit=inspect_trial(root,'peg_insertion','replay')
            self.assertTrue(audit['checks']['physics_cadence'])
            self.assertFalse(audit['checks']['complete_horizon'])


if __name__=='__main__': unittest.main()
