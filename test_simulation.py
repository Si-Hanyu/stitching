import unittest
from dataclasses import replace

import numpy as np

from main import (
    calibrate, calibrate_scene, default_cameras, dimensions, fit_homography,
    recover_features, standard_points, transform_points, workpiece_points,
    verify_independent_bars,
    Fixture, layout_comparison, marker_geometry, make_camera, ring_contour,
    tilt_analysis, tilt_camera,
)


class GeometryTests(unittest.TestCase):
    def test_distortion_round_trip(self):
        for camera in default_cameras():
            pixels = np.array([[0, 0], [2447, 2047], [100, 1500], [1224, 1024]], dtype=float)
            corrected = camera.undistort(pixels)
            restored = camera.distort(
                (corrected - camera.principal) / camera.focal_px,
            ) * camera.focal_px + camera.principal
            np.testing.assert_allclose(restored, pixels, atol=1e-8)

    def test_four_point_homography(self):
        points = np.array([[0, 0], [100, 0], [0, 100], [100, 100]], dtype=float)
        matrix = np.array([[2, 0.1, 30], [-0.2, 1.5, 60], [0.001, 0.002, 1]])
        pixels = transform_points(matrix, points)
        recovered = transform_points(fit_homography(pixels, points), pixels)
        np.testing.assert_allclose(recovered, points, atol=1e-9)

    def test_collinear_points_rejected(self):
        points = np.column_stack((np.arange(5), np.zeros(5)))
        with self.assertRaisesRegex(ValueError, "collinear"):
            fit_homography(points, points)

    def test_insufficient_points_rejected(self):
        with self.assertRaisesRegex(ValueError, "four"):
            fit_homography(np.eye(3, 2), np.eye(3, 2))

    def test_ideal_measurement_and_no_shared_ids(self):
        rng = np.random.default_rng(42)
        cameras, maps = calibrate_scene(rng, 0)
        self.assertEqual(np.intersect1d(maps[0].ids, maps[1].ids).size, 0)
        self.assertEqual([len(m.ids) for m in maps], [6, 6])
        points = workpiece_points()
        recovered = recover_features(cameras, maps, points, rng, 0)
        np.testing.assert_allclose(recovered, points[:, :2], atol=1e-7)
        self.assertAlmostEqual(dimensions(recovered)["lower_length_mm"], 2000, places=7)

    def test_seed_reproducibility(self):
        first = calibrate_scene(np.random.default_rng(7), 0.1)[1]
        second = calibrate_scene(np.random.default_rng(7), 0.1)[1]
        np.testing.assert_array_equal(first[0].matrix, second[0].matrix)

    def test_independent_bar_placements(self):
        rng = np.random.default_rng(42)
        cameras, maps = calibrate_scene(rng, 0)
        checks = verify_independent_bars(cameras, maps, rng, 0)
        self.assertEqual(len(checks), 9)
        self.assertLess(max(abs(row["error_mm"]) for row in checks), 1e-7)

    def test_large_mismatch_rejected(self):
        ids, points = standard_points()
        camera = default_cameras()[0]
        pixels = camera.project(points[:6])
        pixels[0] += [100, 100]
        with self.assertRaisesRegex(ValueError, "RMS"):
            calibrate(camera, ids[:6], pixels, dict(zip(ids.tolist(), points)))

    def test_height_and_drift_cause_error(self):
        rng = np.random.default_rng(42)
        cameras, maps = calibrate_scene(rng, 0)
        raised = recover_features(cameras, maps, workpiece_points(5), rng, 0)
        self.assertGreater(abs(dimensions(raised)["lower_length_mm"] - 2000), 0.1)
        moved = replace(cameras[1], center=cameras[1].center + [1, 0, 0])
        shifted = recover_features((cameras[0], moved), maps, workpiece_points(), rng, 0)
        self.assertGreater(abs(dimensions(shifted)["lower_length_mm"] - 2000), 0.5)

    def test_invalid_ids_rejected(self):
        ids, points = standard_points()
        camera = default_cameras()[0]
        pixels = camera.project(points[:5])
        reference = dict(zip(ids.tolist(), points))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            calibrate(camera, np.ones(5, dtype=int), pixels, reference)
        with self.assertRaisesRegex(ValueError, "Unknown"):
            calibrate(camera, np.arange(100, 105), pixels, reference)

    def test_out_of_view_measurement_rejected(self):
        rng = np.random.default_rng(42)
        cameras, maps = calibrate_scene(rng, 0)
        points = workpiece_points()
        points[0, 0] = 10000
        with self.assertRaisesRegex(ValueError, "field of view"):
            recover_features(cameras, maps, points, rng, 0)

    def test_layouts_recover_ideal_dimensions(self):
        for count in (4, 6, 8, 25):
            for coverage in (1, 0.5):
                with self.subTest(count=count, coverage=coverage):
                    fixture = Fixture(count, coverage, 50)
                    rng = np.random.default_rng(42)
                    cameras, maps = calibrate_scene(rng, 0, fixture=fixture)
                    self.assertEqual([len(m.ids) for m in maps], [count, count])
                    recovered = recover_features(cameras, maps, workpiece_points(), rng, 0)
                    np.testing.assert_allclose(recovered, workpiece_points()[:, :2], atol=1e-7)

    def test_single_id_loss(self):
        for count in (4, 6, 8):
            fixture = Fixture(count)
            for missing in range(1, 2 * count + 1):
                with self.subTest(count=count, missing=missing):
                    rng = np.random.default_rng(42)
                    if count == 4:
                        with self.assertRaisesRegex(ValueError, "four"):
                            calibrate_scene(rng, 0, fixture=fixture, missing_ids=(missing,))
                    else:
                        cameras, maps = calibrate_scene(
                            rng, 0, fixture=fixture, missing_ids=(missing,),
                        )
                        self.assertEqual(sum(len(m.ids) for m in maps), 2 * count - 1)
                        recovered = recover_features(cameras, maps, workpiece_points(), rng, 0)
                        np.testing.assert_allclose(
                            recovered, workpiece_points()[:, :2], atol=1e-7,
                        )

    def test_invalid_fixture(self):
        for kwargs in (
            {"markers_per_side": 5}, {"coverage_scale": 0},
            {"diameter_mm": float("nan")}, {"diameter_mm": 500},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Fixture(**kwargs)

    def test_physical_projection_size_and_tilt(self):
        center = np.array([-750.0, 0, 0])
        camera = replace(tilt_camera(0), distortion=(0, 0, 0, 0))
        frontal = marker_geometry(camera, center, 80)
        expected = camera.focal_px * 80 / 1800
        self.assertAlmostEqual(frontal["approx_minor_diameter_px"], expected, places=7)
        tilted = marker_geometry(tilt_camera(60), center, 80)
        self.assertLess(tilted["approx_minor_diameter_px"],
                        frontal["approx_minor_diameter_px"] * 0.6)
        self.assertLess(tilted["min_feature_px"], frontal["min_feature_px"])
        self.assertTrue(frontal["full_visible"])
        self.assertEqual(frontal["view_angle_deg"], 0)
        self.assertLess(frontal["min_code_gap_px"], frontal["min_code_band_px"])
        self.assertEqual(frontal["min_feature_px"], frontal["min_code_gap_px"])

    def test_clipped_ring_not_just_center(self):
        camera = make_camera("test", [0, 0, 1800], [0, 0, 0])
        center = np.array([510, 0, 0], dtype=float)
        self.assertTrue(camera.visible(camera.project(center[None]))[0])
        self.assertFalse(marker_geometry(camera, center, 80)["full_visible"])
        contour = ring_contour(center, 40)
        np.testing.assert_allclose(np.linalg.norm(contour - center, axis=1), 40)

    def test_comparison_records_expected_failures(self):
        rows = layout_comparison(2, 42, 80, 0)
        self.assertEqual(len(rows), 78)
        failed = [row for row in rows if row["failed_trials"]]
        self.assertEqual(len(failed), 16)
        self.assertTrue(all(row["length_p95_abs_mm"] is None for row in failed))
        self.assertTrue(all(row["failure_reason"] for row in failed))
        self.assertLess(
            max(row["length_p95_abs_mm"] for row in rows if not row["failed_trials"]),
            1e-7,
        )

    def test_sampling_screen_is_not_decode_result(self):
        rows = tilt_analysis(Fixture(), 10000)
        self.assertEqual(len(rows), 30)
        self.assertTrue(all(not row["sampling_screen_pass"] for row in rows))
        self.assertTrue(any(row["full_visible"] for row in rows))


if __name__ == "__main__":
    unittest.main()
