"""Concurrency, reconstruction reuse, and measured peak fitting contracts."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from envs.common.parallel import completed_jobs, run_process
from envs.common.expert.interface import task_config
from envs.common.replay.force import peak_constraint
from envs.common.replay.preparation import save_preparation, load_preparation
from envs.common.replay.identify import run as identify
from envs.common.replay.preparation import portable_config
from envs.common.config import REPO
from types import SimpleNamespace
import json


class ParallelReplayTests(unittest.TestCase):
    def test_real_child_processes_overlap_and_keep_separate_logs(self):
        # Both children must reach a barrier before either can exit successfully.
        code = '''import pathlib,sys,time
root=pathlib.Path(sys.argv[1]); name=sys.argv[2]
(root/name).touch()
deadline=time.monotonic()+10
while len(list(root.glob('ready_*')))<2:
    if time.monotonic()>deadline: sys.exit(3)
    time.sleep(.01)
print(name,flush=True)
'''
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            def job(index):
                return run_process([sys.executable, '-c', code, str(root), f'ready_{index}'],
                                   root/f'{index}.log', cwd=root, cpu_threads=2)
            results = dict(completed_jobs(job, [0, 1], 2))
            self.assertTrue(all(row['returncode'] == 0 for row in results.values()))
            self.assertLess(max(row['started_at_unix_s'] for row in results.values()),
                            min(row['finished_at_unix_s'] for row in results.values()))
            for i in (0, 1):
                self.assertEqual((root/f'{i}.log').read_text().strip(), f'ready_{i}')

    def test_failed_child_does_not_discard_other_results(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            def job(code):
                return run_process([sys.executable, '-c', f'raise SystemExit({code})'],
                                   root/f'{code}.log', cwd=root)
            results = dict(completed_jobs(job, [1, 0], 2))
            self.assertEqual([results[i]['returncode'] for i in (0, 1)], [1, 0])

    def test_identification_prepares_once_and_saves_selected_frozen_configuration(self):
        cfg = task_config('close_microwave')
        cfg['replay'].pop('force_calibration', None)
        cfg['replay']['validation_protocol'] = 'measured_visual_track'
        validation = REPO / 'data/validation'
        validation.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=validation) as directory:
            output = Path(directory)
            prepared_calls = []
            def process(command, log, **kwargs):
                target = Path(command[command.index('--output')+1]); target.mkdir()
                if '--prepare-only' in command:
                    prepared_calls.append(target)
                    (target/'prepared_config.json').write_text(json.dumps(portable_config(cfg)))
                else:
                    index = int(target.name.rsplit('_', 1)[1])
                    error = [.02, .001, .01][index]
                    times = np.arange(10)/30
                    np.savez(target/'observations.npz', time_s=times, angle_rad=times)
                    np.savez(target/'trajectory.npz', time_s=times, object_angle_rad=times+error)
                    (target/'report.json').write_text(json.dumps(dict(status='SUCCESS',
                        completed_physics_steps=10, replay_validation={'status':'PASS'})))
                return {'returncode':0}
            args = SimpleNamespace(output=output, task='close_microwave', config=None,
                                   variant=None, source=None, max_steps=None, workers=2, cpu_threads=4)
            with patch('envs.common.replay.identify.run_process', side_effect=process), \
                 patch('envs.common.replay.identify.task_config', return_value=cfg):
                result = identify(args)
            self.assertEqual(len(prepared_calls), 1)
            self.assertEqual(result['status'], 'PASS')
            self.assertEqual(result['selected_trial'], 'trial_1')
            self.assertEqual([t['index'] for t in result['trials']], [0, 1, 2])
            profile = json.loads((output/'fitted_config.json').read_text())
            self.assertTrue(profile['replay']['frozen'])
            self.assertEqual(profile['replay']['prepared_observations'], str(output/'preparation'))
            self.assertEqual(profile['physics']['parameters']['door']['closing_peak_n'], 4.8)

    def test_preparation_reuses_geometry_but_allows_new_physics(self):
        cfg = task_config('close_microwave')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); prepared = root/'prepared'; prepared.mkdir()
            source = root/'recording'; source.write_bytes(b'original robot observations')
            cfg['replay']['source'] = str(source)
            q = np.zeros((3, 14))
            np.savez(prepared/'observations.npz', qpos_reconstructed=q)
            save_preparation(cfg, source, prepared)
            # Round trip through the real config loader, as each child does.
            loaded = task_config('close_microwave', prepared/'prepared_config.json')
            loaded['replay']['prepared_observations'] = str(prepared)
            loaded['replay']['frozen'] = True
            loaded['physics']['parameters'].setdefault('door', {})['closing_peak_n'] = 5.
            out = root/'trial'; out.mkdir()
            np.testing.assert_array_equal(load_preparation(loaded, source, out), q)
            loaded['layout']['microwave_translation_m'][0] += .01
            with self.assertRaisesRegex(ValueError, 'Layout'):
                load_preparation(loaded, source, out)

    def test_preparation_rejects_changed_source_and_artifacts(self):
        cfg = task_config('close_laptop', variant='right')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); source = root/'source'; source.write_bytes(b'original')
            cfg['source'] = str(source)
            np.savez(root/'observations.npz', qpos_reconstructed=np.zeros((3, 14)))
            save_preparation(cfg, source, root)
            cfg = task_config('close_laptop', root/'prepared_config.json', 'right')
            cfg.setdefault('replay', {})['prepared_observations'] = str(root)
            out = root/'trial'; out.mkdir()
            source.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'recording'):
                load_preparation(cfg, source, out)
            source.write_bytes(b'original')
            (root/'observations.npz').write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'artifact'):
                load_preparation(cfg, source, out)

    def test_door_peak_uses_closing_torque_and_edge_lever(self):
        cfg = task_config('close_microwave')
        t = np.arange(600)/30
        force = np.zeros((600, 3))
        torque = np.zeros_like(force)
        torque[250, 2] = 9.6*.352
        torque[100, 2] = 100.
        torque[300, 2] = -100.
        result = peak_constraint(cfg, t, force, torque)
        self.assertEqual(result['status'], 'PASS')
        self.assertAlmostEqual(result['simulated_peak_n'], 9.6)
        # Contact continues after the annotated zero-angle frame (364).
        # A latch-loading peak must not disappear outside a cropped window.
        torque[372, 2] = 43*.352
        self.assertEqual(peak_constraint(cfg, t, force, torque)['status'], 'FAIL')
        torque[372, 2] = 0.
        torque[250, 2] = 12*.352
        self.assertEqual(peak_constraint(cfg, t, force, torque)['status'], 'FAIL')

    def test_peak_uses_recorded_press_window_and_axial_force(self):
        cfg = task_config('peg_insertion')
        times = np.arange(1500)/30
        forces = np.zeros((1500, 3)); forces[900] = [100., 0., -41.7]
        forces[100] = [0., 0., -200.]
        result = peak_constraint(cfg, times, forces)
        self.assertEqual(result['full_trajectory_peak_n'], 200.)
        self.assertEqual(result['outside_window_peak_n'], 200.)
        self.assertAlmostEqual(result['full_trajectory_peak_time_s'], 100/30)
        self.assertEqual(result['status'], 'PASS')
        self.assertEqual(result['simulated_peak_n'], 41.7)
        self.assertFalse(result['independent_force_validated'])
        result = peak_constraint(cfg, times[:1000], forces[:1000])
        self.assertEqual(result['status'], 'FAIL')
        self.assertFalse(result['complete_window'])
        forces[900, 2] = -60
        self.assertEqual(peak_constraint(cfg, times, forces)['status'], 'FAIL')


if __name__ == '__main__':
    unittest.main()
