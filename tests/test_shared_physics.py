"""Cross-task physical contracts, identification and dataset release boundaries."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np

from envs.common.expert.interface import TASK_CONFIGS, task_config, task_interface
from envs.common.expert.policy import joint_targets, ReferenceExpert
from envs.common.physics.profiles import model_fingerprint, calibration_status
from envs.common.physics.runtime import contact_wrench
from envs.common.physics.identify import fit
from envs.common.physics.laptop import load_profile


class SharedPhysicsTests(unittest.TestCase):
    def test_every_task_has_configured_model_and_callable_interface(self):
        for name in TASK_CONFIGS:
            interface=task_interface(name); cfg=task_config(name)
            self.assertEqual(interface.task_name,name)
            self.assertTrue(interface.runner.endswith(':run_episode'))
            self.assertEqual(len(model_fingerprint(cfg)),64)
            self.assertFalse(calibration_status(cfg)['ready'])

    def test_dynamics_change_invalidates_fingerprint(self):
        cfg=task_config('close_laptop'); changed=copy.deepcopy(cfg)
        changed['physics']['parameters']={'effective_odd_resistance_nm':{'nominal':1.1}}
        self.assertNotEqual(model_fingerprint(cfg),model_fingerprint(changed))
        changed=copy.deepcopy(cfg);changed['layout']['laptop_translation_m'][0]+=.01
        self.assertNotEqual(model_fingerprint(cfg),model_fingerprint(changed))

    def test_independent_evidence_required_and_checked_by_content(self):
        import hashlib
        cfg=task_config('close_laptop')
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); evidence=root/'observations.json';evidence.write_text('independent observations')
            cfg['physics']['validation_manifest']=str(root/'validation.json')
            manifest={'model_fingerprint':model_fingerprint(cfg),
                'checks':dict(dynamic_robot_contact=True,held_out_force_validation=True,visual_alignment=True),
                'evidence':[dict(path='observations.json',sha256=hashlib.sha256(evidence.read_bytes()).hexdigest())]}
            (root/'validation.json').write_text(json.dumps(manifest))
            self.assertTrue(calibration_status(cfg)['ready'])
            evidence.write_text('changed observations')
            self.assertFalse(calibration_status(cfg)['ready'])

    def test_contact_force_moment_includes_tangential_load(self):
        f,t=contact_wrench(np.array([[4.],[9.]]),np.array([[2.,0,0],[0,1.,0]]),
            np.array([[0,1.,0],[0,0,1.]]),np.array([[1]]),np.array([[0]]),np.zeros(3),
            friction=(np.array([[0,0,3.]]),np.array([[2.,0,0]]),np.array([[1]]),np.array([[0]])))
        np.testing.assert_allclose(f,[0,4,3]);np.testing.assert_allclose(t,[0,-6,8])

    def test_recording_policy_cannot_be_used_as_an_expert(self):
        with self.assertRaises(ValueError):
            ReferenceExpert(np.array([[0.],[1.]]),30,.1,mode='expert')
        policy=ReferenceExpert(np.array([[0.],[1.]]),30,.1)
        policy.command(np.array([10.]),1/30)
        self.assertEqual(policy.frame,1)

    def test_robot_contact_excludes_support_filters(self):
        forces=np.array([[2.],[5.]])
        points=np.zeros((2,3));normals=np.array([[1.,0,0],[0,0,1.]])
        counts=np.array([[1,1]]);starts=np.array([[0,1]])
        total,_=contact_wrench(forces,points,normals,counts,starts,np.zeros(3))
        robot,_=contact_wrench(forces,points,normals,counts[...,:1],starts[...,:1],np.zeros(3))
        np.testing.assert_allclose(total,[2,0,5])
        np.testing.assert_allclose(robot,[2,0,0])

    def test_named_joint_mapping_preserves_gripper_convention(self):
        names=[f'{side}_joint{j}' for side in ('RightArm','LeftArm') for j in range(8,0,-1)]
        q=np.arange(14,dtype=float)[None];out=joint_targets(q,names)
        self.assertEqual(out[0,names.index('LeftArm_joint1')],0)
        self.assertEqual(out[0,names.index('RightArm_joint7')],6.5)
        self.assertEqual(out[0,names.index('RightArm_joint8')],-6.5)

    def test_fit_recovers_load_from_distinct_trials_and_rejects_reused_trial(self):
        cfg=task_config('close_laptop');parameters=load_profile(cfg)
        velocity=np.tile([.2,-.2],30);acceleration=np.linspace(-1,1,60)
        training=dict(trial_id='trial1',observation_source='measured',velocity_rad_s=velocity,
            acceleration_rad_s2=acceleration,observed=.006*acceleration+.4+.95*np.sign(velocity))
        validation=dict(training,trial_id='trial2')
        result=fit('dry_friction_hinge',parameters,training,validation,
                   {'hinge_inertia_kg_m2':[.001,.02],'effective_even_load_nm.nominal':[0.,1.],
                    'effective_odd_resistance_nm.nominal':[.5,1.5]})
        self.assertTrue(result['identifiable']);self.assertLess(result['held_out_rmse'],1e-6)
        self.assertFalse(result['calibration_complete'])
        with self.assertRaises(ValueError):
            fit('dry_friction_hinge',parameters,training,training,{'hinge_inertia_kg_m2':[.001,.02]})


if __name__=='__main__': unittest.main()
