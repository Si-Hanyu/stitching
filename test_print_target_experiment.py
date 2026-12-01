import unittest
from dataclasses import replace

import numpy as np

from image_simulation import estimator_camera
from print_target_experiment import (
    BASE, GRID, NOMINAL, canonical, detect, geometry, physical, render,
)
from ruler_experiment import cameras_at_tilt


class PrintTargetTests(unittest.TestCase):
    def test_common_grid_orientation(self):
        original = GRID * [1, -1]
        self.assertTrue(np.array_equal(canonical(original[::-1]), original))

    def test_same_board_renders_and_detects_both_grids(self):
        seed = 812
        deform = physical(BASE, seed)
        for c, f in zip(cameras_at_tilt(1), deform):
            target = c.project(f(GRID))
            for name in ("dots", "checker"):
                with self.subTest(camera=c.name, pattern=name):
                    image = render(name, c, BASE, f, np.random.default_rng(seed))
                    points = detect(name, image)
                    self.assertLess(np.max(np.linalg.norm(points-target, axis=1)), .7)

    def test_print_scale_stays_with_more_points_and_survey_fixes_it(self):
        spec = replace(BASE, scale_x_ppm=1000, scale_y_ppm=-500)
        physical_xy = np.vstack([f(GRID) for f in physical(spec, 23)])[:, :2]
        np.testing.assert_allclose(physical_xy, NOMINAL * [1.001, .9995])
        cameras = cameras_at_tilt(1)
        models = tuple(estimator_camera(c, 1) for c in cameras)
        raw = geometry(spec, cameras, models, 37)
        fixed = geometry(replace(spec, span_survey=True), cameras, models, 37)
        for count in ("6", "42"):
            self.assertGreater(raw[count]["long_mm"], 1.85)
            self.assertLess(fixed[count]["long_mm"], .30)
            self.assertLess(raw[count]["residual_mm"], .03)


if __name__ == "__main__":
    unittest.main()
