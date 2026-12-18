"""Import-safe expert contracts and independent acceptance of recorded dynamics."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from envs.common.expert.interface import task_config, task_interface
from envs.common.physics.profiles import model_fingerprint
from envs.common.expert.validate import validate


class ManipulationExpertTests(unittest.TestCase):
    def test_new_experts_use_shared_embodiment_and_physical_models(self):
        for task in ('toolbox', 'computer_plug'):
            cfg = task_config(task)
            self.assertEqual(cfg['robot'], 'split_aloha')
            self.assertEqual(task_interface(task).collector_module, 'envs.common.expert.collect')
            changed = copy.deepcopy(cfg)
            changed['physics']['parameters']['gripper_friction'] += .1
            self.assertNotEqual(model_fingerprint(cfg), model_fingerprint(changed))

    def test_runtime_refuses_recorded_and_partial_experts_before_simulation(self):
        from envs.common.expert.manipulation_runtime import run_episode
        for kwargs in ({'source': 'recording.npz'}, {'max_steps': 10}, {'mode': 'replay'}):
            with self.assertRaises(ValueError):
                run_episode(None, task_config('toolbox'), Path('unused'), **kwargs)

    def test_success_report_cannot_hide_missing_physical_travel(self):
        # A plausible report with no drawer motion must fail independent checks.
        cfg = task_config('toolbox'); n = cfg['physics_hz'] * 2
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            report = dict(task='toolbox', status='SUCCESS', checks={'success': True},
                config=cfg, physics_hz=cfg['physics_hz'], fps=cfg['control_hz'],
                mode='dynamic_expert', simulation_driven=True, state_resets_after_initialization=0,
                physical_parameters={'present': True}, physics_model={'fingerprint': 'test'},
                recording_consumed=False, policy_kind='scene_state')
            (out/'report.json').write_text(json.dumps(report))
            times = np.arange(n) / cfg['physics_hz']
            def save(coordinate):
                np.savez(out/'trajectory.npz', time_s=times, reference_frame=np.full(n,-1),
                    object_coordinate_m=coordinate, object_speed_m_s=np.zeros(n),
                    finger_contact_force_n=np.ones((n,2)), joint_tracking_error_rad=np.zeros(n),
                    phase=np.full(n,'settle'))
            save(np.zeros(n))
            sampled = times[::cfg['physics_hz']//cfg['control_hz']]
            np.savez(out/'visual_states.npz', time_s=sampled,
                     link_world=np.repeat(np.eye(4)[None,None],len(sampled),axis=0))
            with self.assertRaises(ValueError): validate(out, require_success=True)
            coordinate = np.zeros(n); coordinate[n//4] = -.075
            save(coordinate)
            self.assertEqual(validate(out, require_success=True)['status'], 'PASS')


if __name__ == '__main__': unittest.main()
