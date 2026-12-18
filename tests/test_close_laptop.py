"""Task timing, independent table placement and passive hinge regression tests."""
import json
import tempfile
import unittest
import numpy as np
from envs.close_laptop.config import CONFIG, load_config
from envs.close_laptop.replay import angles
from envs.close_laptop.forces import load_profile, gravity_torque, passive_torque
from envs.close_laptop.contact import Surface, LOWER, UPPER
from envs.common.perception.geometry import ConvexSurface


class LaptopTests(unittest.TestCase):
    def test_finite_lid_detects_crossing_without_inside_vertices(self):
        # A thin prism crosses both y edges; no vertex lies in the lid footprint.
        vertices=np.array([[x,y,z] for x in (-.01,.01)
                           for y in (-.3,.1) for z in (.002,.008)])
        surface=Surface(vertices)
        gap,point=surface.support(vertices)
        self.assertAlmostEqual(gap,.002-UPPER[2])
        self.assertTrue(np.all(point[:2]>=LOWER[:2]))
        self.assertTrue(np.all(point[:2]<=UPPER[:2]))
        self.assertGreater(surface.overlap(vertices),0.)

    def test_separation_handles_top_and_edge_contact(self):
        for offset in ([0.,0.,.001],[.001,0.,0.]):
            # Offset a box away from the top face or the right edge, respectively.
            if offset[2]:
                low=np.array([-.01,-.1,UPPER[2]])+offset
            else:
                low=np.array([UPPER[0],-.1,.001])+offset
            vertices=np.array([low+[x,y,z] for x in (0,.01)
                               for y in (0,.01) for z in (0,.002)])
            surface=Surface(vertices)
            self.assertAlmostEqual(surface.overlap(vertices),-.001,places=7)
        # On the far side of a finite lid there is no plane-based false contact.
        outside=vertices+[.5,0,0]
        self.assertTrue(np.isinf(surface.support(outside)[0]))

    def test_exterior_distance_includes_rim_and_excludes_screen_back(self):
        make = lambda low: np.array([np.array(low)+[x,y,z] for x in (0,.01)
            for y in (0,.01) for z in (0,.002)])
        for low in ([-.01,-.1,UPPER[2]+.001], [-.01,LOWER[1]-.011,.001]):
            vertices = make(low)
            shape = Surface(vertices)
            self.assertAlmostEqual(ConvexSurface.overlap(shape, vertices, LOWER, UPPER,
                                                       exterior_axis=2), -.001, places=7)
        vertices = make([-.01,-.1,-.004])
        shape = Surface(vertices)
        self.assertLess(shape.overlap(vertices), 0)
        self.assertGreater(ConvexSurface.overlap(shape, vertices, LOWER, UPPER,
                                                exterior_axis=2), 0)

    def test_episode_table_poses_are_independent(self):
        left, right = load_config(episode='left'), load_config(episode='right')
        self.assertNotEqual(left['layout']['table_translation_m'], right['layout']['table_translation_m'])
        raw = json.loads(CONFIG.read_text())
        # Rotating/translating the robot moves its relative table coherently.
        raw['layout']['robot_translation_m'] = [1., 2., 0.]
        raw['layout']['robot_yaw_deg'] = 0.
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', dir=CONFIG.parent) as f:
            json.dump(raw, f); f.flush()
            custom = load_config(f.name, 'left')
        offset = left['environment']['table_pose_in_robot']['translation_m']
        np.testing.assert_allclose(custom['layout']['table_translation_m'], np.array(offset)+[1, 2, 0])
        self.assertAlmostEqual(custom['layout']['table_yaw_deg'], left['environment']['table_pose_in_robot']['yaw_deg'])
        np.testing.assert_array_equal(left['layout']['robot_translation_m'], [0, -.85, 0])

    def test_invalid_or_ambiguous_relative_pose_rejected(self):
        for override in ({'table_translation_m': [0, 0, 0]},
                         {'table_pose_in_robot': {'translation_m': [0, float('nan'), 0], 'yaw_deg': 0}}):
            raw = json.loads(CONFIG.read_text())
            raw['episodes']['left']['environment'].update(override)
            with tempfile.NamedTemporaryFile(mode='w', suffix='.json', dir=CONFIG.parent) as f:
                json.dump(raw, f); f.flush()
                with self.assertRaises(ValueError): load_config(f.name, 'left')

    def test_angle_timing_and_limits(self):
        for side in ('left', 'right'):
            cfg = load_config(episode=side)
            result = angles(cfg, 500)
            self.assertEqual(len(result), 500)
            self.assertEqual(cfg['control_hz'], 30)
            self.assertEqual(result[0], cfg['lid']['initial_deg'])
            self.assertAlmostEqual(result[-1], 0.)
            self.assertTrue(np.all(np.diff(result) <= 1e-10))
            with self.assertRaises(ValueError): angles(cfg, 499)

    def test_friction_stiction_and_energy_balance(self):
        profile = load_profile(load_config())
        dt=.002; inertia=profile['hinge_inertia_kg_m2']
        # An unloaded hinge stays at rest despite native gravity; no creep.
        for q in (0., .4, 1.5):
            passive=passive_torque(q, 0., 0., dt, profile)
            self.assertAlmostEqual(passive+gravity_torque(q, profile), 0., places=10)
        # Supplied quasi-static forces balance during both motion directions.
        for velocity, force in ((.1, 6.), (-.1, -2.5)):
            tau=force*profile['force_lever_arm_m'];q=.8
            net=tau+gravity_torque(q, profile)+passive_torque(q, velocity, tau, dt, profile)
            self.assertAlmostEqual(net/inertia, 0., places=8)

    def test_native_gravity_can_assist_physical_hinge_closing(self):
        import copy
        effective=load_profile(load_config())
        physical=copy.deepcopy(effective)
        physical['gravity_compensation_fraction']=0.
        # Changing this calibration retains friction and exposes exactly the
        # modeled gravitational torque, rather than an extra closing actuator.
        for angle in (.1,.6,1.4):
            change=passive_torque(angle,-.1,-.7,.002,physical)-passive_torque(angle,-.1,-.7,.002,effective)
            self.assertAlmostEqual(change,gravity_torque(angle,effective))
            self.assertAlmostEqual(passive_torque(angle,0.,0.,.002,physical)+gravity_torque(angle,physical),0.)


if __name__ == '__main__': unittest.main()
