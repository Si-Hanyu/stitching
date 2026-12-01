import unittest
from dataclasses import replace

import numpy as np

from image_simulation import estimator_camera
from paper_board_experiment import (
    NOMINAL, REFERENCE, fit_maps, geometric, layout, measures, projected,
    restore, validation_objects,
)
from ruler_experiment import cameras_at_tilt


class PaperBoardTests(unittest.TestCase):
    def test_validation_lengths_and_differential(self):
        data = measures(validation_objects(0)[..., :2])
        np.testing.assert_allclose(data[:9, :2], 1900)
        np.testing.assert_allclose(data[:9, 4:], 100)
        self.assertAlmostEqual(data[-1, 0] - data[-2, 0], 130)

    def project_without_noise(self, spec, reference, workpiece_z):
        cameras = cameras_at_tilt(1)
        models = tuple(estimator_camera(c, 1) for c in cameras)
        actual, _ = layout(spec, np.random.default_rng(12))
        projected_boards = [
            projected(c, m, p, np.zeros((6, 2)))[None]
            for c, m, p in zip(cameras, models, actual.reshape(2, 6, 3))
        ]
        maps, rms = fit_maps(projected_boards, actual if reference == "surveyed" else NOMINAL)
        truth = validation_objects(workpiece_z)
        observations = [
            projected(c, m, truth[:, 2*i:2*i+2], np.zeros((len(truth), 2, 2)))
            for i, (c, m) in enumerate(zip(cameras, models))
        ]
        return restore(maps, observations), truth[..., :2], rms

    def test_print_scale_is_invisible_in_residual_but_biases_size(self):
        spec = replace(REFERENCE, global_ppm=500, deterministic=True)
        recovered, truth, rms = self.project_without_noise(spec, "nominal", 0)
        self.assertLess(rms, 1e-6)
        np.testing.assert_allclose(measures(recovered), measures(truth)/1.0005, atol=1e-6)

    def test_survey_removes_flat_patch_misregistration(self):
        spec = replace(REFERENCE, patch_x_mm=.7, patch_y_mm=.5, patch_deg=.3,
                       local_ppm=1000, marker_mm=.08, height_mm=.2)
        recovered, truth, rms = self.project_without_noise(spec, "surveyed", .2)
        self.assertLess(rms, 1e-6)
        np.testing.assert_allclose(recovered, truth, atol=1e-6)

    def test_parallel_offset_is_a_bias_even_when_repeatability_is_good(self):
        spec = replace(REFERENCE, height_mm=1)
        cameras = cameras_at_tilt(0)
        models = tuple(estimator_camera(c, 1) for c in cameras)
        result = geometric(spec, cameras, models, 113)
        self.assertLess(result["residual_mm"], .05)
        self.assertLess(result["repeat_sigma_mm"], .06)
        self.assertGreater(result["long_mm"], .24)
        self.assertLess(geometric(replace(spec, match_height=True), cameras, models, 113)["long_mm"],
                        .13)


if __name__ == "__main__":
    unittest.main()
