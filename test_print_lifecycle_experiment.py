import unittest

import numpy as np

from image_simulation import estimator_camera
from print_lifecycle_experiment import CONDITIONS, assess, deform_cycle, distribution, fit
from print_target_experiment import N, NOMINAL, geometry_work
from ruler_experiment import cameras_at_tilt


class PrintLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.board = np.column_stack((NOMINAL, np.zeros(len(NOMINAL))))
        self.cameras = cameras_at_tilt(1)
        self.models = tuple(estimator_camera(c, 1) for c in self.cameras)
        self.noise = np.zeros((2, 5, N, 2))
        self.fixed = self.noise[:, :1]
        self.saved = fit(self.cameras, self.models, self.board, NOMINAL, self.noise)

    def test_opposite_scale_preserves_centers_but_changes_pitch(self):
        moved = deform_cycle(self.board, 0, (500, -500)).reshape(2, N, 3)
        old = self.board.reshape(2, N, 3)
        np.testing.assert_allclose(moved.mean(axis=1), old.mean(axis=1), atol=1e-12)
        np.testing.assert_allclose(np.ptp(moved[:, :, 0], axis=1), [150.075, 149.925])

    def test_cycle_only_changes_mapping_on_recalibration(self):
        work = geometry_work(self.cameras, self.models, np.random.default_rng(12))
        def assess_case(key):
            return assess(self.cameras, self.models, CONDITIONS[key], self.board,
                          self.noise, self.fixed, work, self.saved)

        _, initial = assess_case("service_start")
        for step in ("frozen", "return_ideal"):
            _, current = assess_case(f"cycle_1000_{step}")
            np.testing.assert_array_equal(current, initial)
        changed, current = assess_case("cycle_1000_peak")
        self.assertAlmostEqual(changed["center_span_change_mm"], 1.790)
        np.testing.assert_allclose(current, initial/1.001, atol=1e-6)

    def test_absolute_distribution_retains_observed_tail(self):
        stats = distribution([0, .1, .2, 2])
        self.assertAlmostEqual(stats["mean"], .575)
        self.assertGreater(stats["p99"], stats["p95"])
        self.assertGreater(stats["max"], stats["p999"])


if __name__ == "__main__":
    unittest.main()
