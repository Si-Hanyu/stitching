import unittest
from dataclasses import replace
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np

from frontal_experiment import cameras_at_angle
from image_simulation import Imaging, image_trial, plane_pixels, undistort_pixels
from main import Fixture
from realistic_experiment import correction_model, grid_points, render_grid, resolve_algorithm, statistics


class RealisticExperimentTests(unittest.TestCase):
    def test_external_algorithm_paths_are_explicit_and_portable(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "calibration.py"
            path.write_text("value = 1\n", encoding="utf-8")
            self.assertEqual(resolve_algorithm(path), path.resolve())
            with patch.dict(os.environ, {"DISTORTION_ALGORITHM": str(path)}):
                self.assertEqual(resolve_algorithm(), path.resolve())
            with self.assertRaises(FileNotFoundError):
                resolve_algorithm(path.with_name("missing.py"))

    def test_pixel_coefficients_are_converted_exactly(self):
        camera = cameras_at_angle(0)[0]
        coefficients = (-4.5e-9, 5e-17, 7e-8, -5e-8)
        principal = (1215.0, 1031.0)
        model = correction_model(camera, coefficients, principal)
        pixels = np.array([[200, 300], [2200, 1900], [1300, 800]], dtype=float)
        dx, dy = (pixels - principal).T
        r2 = dx*dx + dy*dy
        k1, k2, p1, p2 = coefficients
        expected = np.column_stack((
            principal[0] + dx * (1+k1*r2+k2*r2*r2) + 2*p1*dx*dy + p2*(r2+2*dx*dx),
            principal[1] + dy * (1+k1*r2+k2*r2*r2) + p1*(r2+2*dy*dy) + 2*p2*dx*dy,
        ))
        predicted = model.distort((pixels-model.principal)/model.focal_px) * model.focal_px + model.principal
        np.testing.assert_allclose(predicted, expected, atol=1e-10)
        np.testing.assert_allclose(undistort_pixels(model, expected), pixels, atol=1e-6)
        self.assertNotEqual(model.focal_px, camera.focal_px)
        self.assertEqual(model.principal_point, principal)

    def test_plane_intersection_height(self):
        camera = cameras_at_angle(0)[0]
        world = np.array([[-900, 200, 1]], dtype=float)
        pixels = camera.project(world)
        recovered = plane_pixels(camera, pixels, 1)
        np.testing.assert_allclose(recovered, world, atol=1e-6)
        wrong = plane_pixels(camera, pixels)
        self.assertGreater(np.linalg.norm(wrong-world), 1)

    def test_rendered_grid_uses_image_noise(self):
        camera = cameras_at_angle(0)[0]
        points = grid_points(camera, 330, 250, 6)
        self.assertEqual(points.shape, (35, 3))
        image = render_grid(camera, points, np.random.default_rng(42))
        self.assertEqual(image.shape, (2048, 2448))
        self.assertEqual(image.dtype, np.uint8)
        self.assertLess(image.min(), 40)
        self.assertGreater(image.max(), 230)

    def test_wrong_height_and_scale_change_measurements(self):
        cameras = cameras_at_angle(0)
        fixture = Fixture(6, 0.25, 40)
        baseline = image_trial(fixture, 90000, Imaging(), cameras=cameras)
        scaled = image_trial(fixture, 90000, Imaging(), cameras=cameras, reference_scale=1.0001)
        elevated = image_trial(fixture, 90000, Imaging(), cameras=cameras, workpiece_height_mm=1)
        for name in baseline["truth_dimensions"]:
            before = baseline["scenarios"][0]["measured_dimensions"][name]
            after = scaled["scenarios"][0]["measured_dimensions"][name]
            self.assertAlmostEqual(after/before, 1.0001, places=7)
        self.assertGreater(abs(elevated["scenarios"][0]["errors_mm"]["lower_length_mm"]), 0.2)

    def test_empty_failure_statistics(self):
        rows = statistics([{"condition": "wide", "status": "failed"}])
        self.assertEqual(len(rows), 8)
        self.assertTrue(all(r["failed"] == 1 and r["p95_abs_mm"] is None for r in rows))


if __name__ == "__main__":
    unittest.main()
