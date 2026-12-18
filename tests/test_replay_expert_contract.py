import copy
import json
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stderr
from io import StringIO
from unittest.mock import patch
import numpy as np
from envs.common.physics.trajectory import trajectory_loss, candidates
from envs.common.expert.interface import task_config
from envs.common.expert.hinge import HingeExpert
from envs.common.expert.interface import resolve_replay_output
from envs.common.replay.projection import image_matches


class FakeIK:
    def __init__(self): self.position=None
    def fk(self,*args): return np.eye(4)
    def solve_position(self,position,rotation,offset):
        self.position=np.array(position)
        return np.zeros(6)


class ReplayExpertContractTests(unittest.TestCase):
    def test_all_expert_entry_points_reject_source_and_truncation_before_startup(self):
        from envs.common.expert.episode import main
        for task in ('peg_insertion','close_microwave','close_laptop'):
            for option in (['--source','unused.hdf5'],['--max-steps','1']):
                with self.subTest(task=task,option=option), tempfile.TemporaryDirectory() as directory:
                    output=Path(__file__).resolve().parents[1]/'data/validation'/Path(directory).name
                    argv=['episode','--task',task,'--mode','expert','--output',str(output),*option]
                    with patch('sys.argv',argv), redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
                        main()
                    self.assertEqual(error.exception.code,2)
                    self.assertFalse(output.exists())

    def test_entry_point_rejects_protected_output_before_mkdir(self):
        from envs.common.expert.episode import main
        output=Path(__file__).resolve().parents[1]/'data/runs/forbidden_contract_test'
        with patch('sys.argv',['episode','--task','close_laptop','--output',str(output)]), redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
            main()
        self.assertEqual(error.exception.code,2)
        self.assertFalse(output.exists())

    def test_failed_identification_resolves_diagnostics_without_promoting_them(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);trial=root/'trial_0';trial.mkdir()
            (trial/'report.json').write_text(json.dumps(dict(simulation_driven=True,status='FAILED')))
            (root/'identification.json').write_text(json.dumps(dict(status='FAIL',diagnostic_trial='trial_0')))
            self.assertEqual(resolve_replay_output(root),trial)
            self.assertEqual(json.loads((root/'identification.json').read_text())['status'],'FAIL')
            (root/'identification.json').write_text(json.dumps(dict(selected_trial='../escape')))
            with self.assertRaises(ValueError):resolve_replay_output(root)

    def test_peg_pixels_have_explicit_frames_and_tool_scope(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/'layout_estimate.json').write_text(json.dumps(dict(camera=dict(annotations=[[250,88,238]]))))
            matches,scope=image_matches(root,dict(task='peg_insertion'))
            self.assertEqual(matches[0]['frame'],250)
            self.assertEqual(matches[0]['image_points'],[[88,238]])
            self.assertIn('tool',scope)
    def test_incomplete_replay_cannot_win_fitting(self):
        t=np.arange(20.)
        self.assertEqual(trajectory_loss(t[:10],t[:10],t,t),float('inf'))
        self.assertEqual(trajectory_loss(t,t,t,t),0.)
        self.assertEqual(trajectory_loss(t,t+2,t,t,True),2.)

    def test_resistance_candidates_preserve_unidentified_mass(self):
        cfg=task_config('peg_insertion');original=copy.deepcopy(cfg)
        path,bounds,cs=candidates(cfg)
        self.assertEqual(cfg,original)
        self.assertEqual(path,['resistance_n'])
        for value,candidate in cs:
            self.assertEqual(candidate['physics']['parameters']['mass_kg'],.06)
            self.assertLessEqual(bounds[0],value);self.assertLessEqual(value,bounds[1])

    def test_expert_replans_contact_from_observed_hinge_state(self):
        cfg=task_config('close_laptop',variant='left');ik=FakeIK()
        names=[f'{arm}_joint{i}' for arm in ('LeftArm','RightArm') for i in range(1,9)]
        q=np.zeros(16);p=HingeExpert(cfg,ik,names,q,np.zeros(3),[1,0,0],np.eye(3))
        p.command(q,1.,0.,np.zeros(3),False,1/30);one=ik.position.copy()
        p.command(q,.5,0.,np.zeros(3),False,1/30)
        self.assertGreater(np.linalg.norm(ik.position-one),.05)
        self.assertFalse(hasattr(p,'targets'))

if __name__=='__main__': unittest.main()
