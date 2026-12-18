"""Numeric tests for the environment resistance, separate from policy control."""

import unittest
import numpy as np
from envs.peg_insertion.resistance import InsertionResistance


class LoadTests(unittest.TestCase):
    def test_active_only_in_aligned_insertion_region(self):
        load = InsertionResistance([0, 0, 0], 35)
        for p in ([0, 0, 0.02], [0.01, 0, 0.008], [0, 0, -0.01]):
            np.testing.assert_array_equal(
                load.force(np.array(p), np.zeros(3), np.zeros((4, 3))), 0
            )
        np.testing.assert_array_equal(
            load.force(np.array([0, 0, 0.008]), np.zeros(3), np.zeros((4, 3)), False), 0
        )

    def test_resists_and_saturates_under_downward_load(self):
        load = InsertionResistance([0, 0, 0], 35)
        contacts = np.array([[0, 0, 0], [0, 0, -50], [0, 0, 0], [0, 0, 0]])
        f = load.force(np.array([0, 0, 0.008]), np.array([0, 0, -0.001]), contacts)
        np.testing.assert_allclose(f, [0, 0, 35])
        self.assertLess(float(f @ np.array([0, 0, -0.001])), 0)

    def test_zero_disables_extra_resistance(self):
        load = InsertionResistance([0, 0, 0], 0)
        np.testing.assert_array_equal(
            load.force(np.array([0, 0, 0.008]), np.array([0, 0, -1]), np.zeros((4, 3))),
            0,
        )

    def test_resistance_cannot_power_slow_extraction(self):
        load = InsertionResistance([0, 0, 0], 35)
        for speed in (1e-6, .001, .009, .02):
            velocity = np.array([0., 0., speed])
            force = load.force(np.array([0., 0., .005]), velocity,
                               np.array([[0., 0., -40.]]))
            self.assertLessEqual(float(force @ velocity), 0.)

    def test_implicit_friction_holds_and_dissipates_at_updated_velocity(self):
        load=InsertionResistance([0,0,0],35,mass_kg=.06,implicit_static=True)
        for speed,contact in ((0.,0.),(.001,-40.),(-.01,-10.),(.3,0.)):
            velocity=np.array([0.,0.,speed]);contacts=np.array([[0.,0.,contact]])
            force=load.force(np.array([0.,0.,.005]),velocity,contacts)
            next_velocity=speed+(contact-.06*9.81+force[2])/(.06*240)
            self.assertLessEqual(force[2]*next_velocity,1e-10)
            if abs(contact)<35 and speed==0:
                self.assertAlmostEqual(next_velocity,0.)

    def test_depth_dependent_unloading_is_still_passive(self):
        load = InsertionResistance([0, 0, 0], 35, mass_kg=.06, implicit_static=True,
                                   gap_profile=[[0, 0], [.004, 1], [.01, 1]])
        for gap, expected in ((0., 0.), (.002, 17.5), (.008, 35.)):
            velocity = np.array([0., 0., -.01])
            contacts = np.array([[0., 0., -50.]])
            force = load.force(np.array([0., 0., gap]), velocity, contacts)
            self.assertAlmostEqual(force[2], expected)
            next_velocity = velocity[2] + (contacts[0, 2] - .06*9.81 + force[2])/(.06*240)
            self.assertLessEqual(force[2]*next_velocity, 0.)
        for profile in ([[.01, 1], [0, 0]], [[0, -1]], [[0, float('nan')]]):
            with self.assertRaises(ValueError):
                InsertionResistance([0, 0, 0], 35, gap_profile=profile)


if __name__ == "__main__":
    unittest.main()
