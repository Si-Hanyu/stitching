import tempfile
import unittest
import contextlib
import io
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from image_simulation import (
    Imaging, VisionError, candidate_fixtures, codebook, detect_markers,
    detect_workpiece, export_fixture, image_plane_map, image_trial, panel_dimensions,
    render_fixture, render_workpiece, decoding_metrics, run,
)
from main import (
    Fixture, default_cameras, estimator_camera, standard_points,
    tilt_camera, transform_points, workpiece_points,
)


class ImagePipelineTests(unittest.TestCase):
    def test_codebook_separation(self):
        words = codebook()
        self.assertEqual(words.shape, (12, 16))
        for i, word in enumerate(words):
            self.assertGreaterEqual(
                min(np.count_nonzero(word != np.roll(word, k)) for k in range(1, 16)), 4,
            )
            self.assertGreaterEqual(
                min(np.count_nonzero(word != np.roll(word[::-1], k)) for k in range(16)), 4,
            )
            for other in words[:i]:
                self.assertGreaterEqual(
                    min(np.count_nonzero(word != np.roll(v, k))
                        for v in (other, other[::-1]) for k in range(16)), 4,
                )

    def test_image_decoding_rotation_and_tilt(self):
        fixture = Fixture(6, 0.35, 60)
        for angle in (0, 30, 45):
            with self.subTest(angle=angle):
                image = render_fixture(tilt_camera(angle), fixture, np.random.default_rng(42),
                                       Imaging(), rotation_deg=37)
                markers, rejected = detect_markers(image)
                self.assertEqual([m.identifier for m in markers], list(range(1, 7)), rejected)

    def test_blank_and_non_code_rejected(self):
        blank = np.full((300, 300), 230, dtype=np.uint8)
        with self.assertRaisesRegex(VisionError, "No circular"):
            detect_markers(blank)
        cv2.circle(blank, (150, 150), 65, 25, 6)
        with self.assertRaisesRegex(VisionError, "No unambiguous"):
            detect_markers(blank)

    def test_one_missing_marker_comes_from_pixels(self):
        fixture = Fixture(6, 0.35, 60)
        camera = default_cameras()[0]
        image = render_fixture(camera, fixture, np.random.default_rng(1),
                               Imaging(), missing=(3,))
        markers, _ = detect_markers(image)
        self.assertEqual([m.identifier for m in markers], [1, 2, 4, 5, 6])
        ids, points = standard_points(fixture)
        mapping = image_plane_map(estimator_camera(camera, 1), markers,
                                  dict(zip(ids.tolist(), points)), 60)
        self.assertEqual(len(mapping.ids), 5)
        metrics = decoding_metrics(markers, camera, fixture)
        self.assertEqual(metrics["correct_count"], 5)
        self.assertEqual(metrics["wrong_id_count"], 0)
        swapped = [replace(markers[0], identifier=markers[1].identifier),
                   replace(markers[1], identifier=markers[0].identifier), *markers[2:]]
        metrics = decoding_metrics(swapped, camera, fixture)
        self.assertEqual(metrics["correct_count"], 3)
        self.assertEqual(metrics["wrong_id_count"], 2)

    def test_unknown_reference_and_insufficient_observations(self):
        fixture = Fixture(6, 0.35, 60)
        camera = default_cameras()[0]
        image = render_fixture(camera, fixture, np.random.default_rng(1), Imaging())
        markers, _ = detect_markers(image)
        with self.assertRaisesRegex(VisionError, "absent"):
            image_plane_map(estimator_camera(camera, 1), markers, {}, 60)
        with self.assertRaisesRegex(VisionError, "at least 4"):
            image_plane_map(estimator_camera(camera, 1), markers[:3], {}, 60)

    def test_workpiece_is_detected_from_image(self):
        points = workpiece_points()
        for index, camera in enumerate(default_cameras()):
            image = render_workpiece(camera, points, np.random.default_rng(12), Imaging())
            corners = detect_workpiece(image, estimator_camera(camera, 1))
            expected = camera.undistort(camera.project(points[index*2:index*2+2]))
            self.assertLess(float(np.linalg.norm(corners - expected, axis=1).max()), 0.5)
        with self.assertRaisesRegex(VisionError, "No workpiece"):
            detect_workpiece(np.full_like(image, 220), estimator_camera(camera, 1))

    def test_image_driven_dimensions_and_single_loss(self):
        result = image_trial(Fixture(6, 0.65, 80), 10000, Imaging())
        self.assertEqual(len(result["scenarios"]), 13)
        self.assertEqual(len(result["diagnostics"]), 2)
        self.assertLess(result["max_abs_error_mm"], 0.3)
        self.assertEqual(len(result["scenarios"][0]["measured_dimensions"]), 4)

    def test_projective_center_bias_is_corrected(self):
        fixture = Fixture(6, 0.5, 80)
        camera = tilt_camera(45)
        image = render_fixture(camera, fixture, np.random.default_rng(42),
                               Imaging(), rotation_deg=37)
        markers, _ = detect_markers(image)
        ids, points = standard_points(fixture)
        reference = dict(zip(ids.tolist(), points))
        mapping = image_plane_map(estimator_camera(camera, 1), markers, reference, 80)
        true_centers = camera.undistort(camera.project(
            np.array([reference[m.identifier] for m in markers]),
        ))
        ellipse_centers = camera.undistort(np.array([m.ellipse_center for m in markers]))
        corrected = transform_points(
            np.linalg.inv(mapping.matrix),
            np.array([reference[m.identifier][:2] for m in markers]),
        )
        raw_error = np.linalg.norm(ellipse_centers - true_centers, axis=1).max()
        corrected_error = np.linalg.norm(corrected - true_centers, axis=1).max()
        self.assertGreater(raw_error, 0.5)
        self.assertLess(corrected_error, 0.1)
        self.assertLess(corrected_error, raw_error / 5)

    def test_failure_is_persisted_not_reported_as_success(self):
        for result, status in (
            (VisionError("Ambiguous code"), "rejected_vision_failure"),
            ({"max_abs_error_mm": 1.0}, "rejected_search_error"),
        ):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as directory:
                options = {"side_effect": result} if isinstance(result, Exception) else {"return_value": result}
                with patch("image_simulation.candidate_fixtures", return_value=[Fixture(6, 0.25, 40)]), \
                        patch("image_simulation.image_trial", **options), \
                        contextlib.redirect_stdout(io.StringIO()), \
                        self.assertRaisesRegex(VisionError, "No fixture met"):
                    run(Path(directory), trials=1, validation_trials=1)
                report = json.loads((Path(directory) / "image_report.json").read_text())
                self.assertIsNone(report["selected_fixture"])
                self.assertEqual(report["candidate_results"][0]["status"], status)
                self.assertTrue((Path(directory) / "manufacturing_search.csv").exists())

    def test_manufacturing_grid_and_export(self):
        candidates = candidate_fixtures()
        self.assertEqual(len(candidates), 15)
        areas = [panel_dimensions(f)["panel_area_mm2"] for f in candidates]
        self.assertEqual(areas, sorted(areas))
        fixture = Fixture(6, 0.35, 60)
        panel = panel_dimensions(fixture)
        self.assertEqual(panel["panel_width_mm"], 360)
        self.assertEqual(panel["panel_height_mm"], 290)
        self.assertEqual(panel["overall_span_mm"], 1860)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            export_fixture(output, fixture)
            self.assertEqual(len((output / "fixture_coordinates.csv").read_text().splitlines()), 13)
            self.assertIn('width="360.0mm"', (output / "panel_A.svg").read_text())

    def test_invalid_imaging_settings(self):
        for kwargs in ({"blur_px": -1}, {"noise_gray": float("nan")}, {"supersample": 1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Imaging(**kwargs)


if __name__ == "__main__":
    unittest.main()
