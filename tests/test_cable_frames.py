import unittest
import numpy as np
from robots.common.cable_frames import braid_points


class CableFrameTest(unittest.TestCase):
    def test_small_motion_across_old_axis_threshold_is_continuous(self):
        def line(z):
            return np.linspace([0, 0, 0], [0.3, np.sqrt(1 - z * z - 0.09), z], 100)

        first, second = line(0.91999), line(0.92001)
        a, b = braid_points(first, 0.002), braid_points(second, 0.002)
        for name in a:
            self.assertLess(np.linalg.norm(a[name] - b[name], axis=1).max(), 0.0001)

    def test_sleeve_stays_on_cable_radius(self):
        t = np.linspace(0, 1.5, 100)
        main = np.c_[0.1 * np.sin(t), 0.2 * t, 0.1 * np.cos(t)]
        u = np.linspace(0, len(main) - 1, 400)
        center = np.column_stack(
            [np.interp(u, np.arange(len(main)), main[:, i]) for i in range(3)]
        )
        for points in braid_points(main, 0.002).values():
            np.testing.assert_allclose(
                np.linalg.norm(points - center, axis=1), 0.002, atol=1e-10
            )


if __name__ == "__main__":
    unittest.main()
