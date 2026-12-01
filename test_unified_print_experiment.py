import unittest
from dataclasses import replace

import numpy as np

from image_simulation import estimator_camera
from paper_board_experiment import measures, validation_objects
from print_target_experiment import NOMINAL, N
from ruler_experiment import cameras_at_tilt
from unified_print_experiment import (
    FULL, Budget, board_states, calibration_maps, geometric_trial, new_camera,
    score, work_truth,
)


class UnifiedPrintTests(unittest.TestCase):
    def test_camera_changes_only_at_active_stage(self):
        camera = cameras_at_tilt(1)[0]
        unchanged = new_camera(camera, np.random.default_rng(4), FULL, 0)
        np.testing.assert_array_equal(unchanged.center, camera.center)
        np.testing.assert_array_equal(unchanged.rotation, camera.rotation)
        self.assertEqual(unchanged.focal_px, camera.focal_px)
        changed = new_camera(camera, np.random.default_rng(4), FULL, 1)
        self.assertGreater(np.linalg.norm(changed.center-camera.center), 0)
        self.assertGreater(np.linalg.norm(changed.rotation-camera.rotation), 0)
        np.testing.assert_allclose(changed.rotation @ changed.rotation.T, np.eye(3), atol=1e-12)

    def test_identity_budget_and_stage_closure(self):
        budget = Budget("identity", print_case="ideal", lens_scale=1, survey_mm=0,
                        certificate_ppm=0, cycle_ppm=0, mismatch_ppm=0, remount_mm=0,
                        remount_deg=0, glue_mm=0, bend_mm=0, camera_mm=0, camera_deg=0,
                        focal_ppm=0, principal_px=0, plane_mm=0, edge_mm=0,
                        jitter_px=0, fixed_px=0)
        results = geometric_trial(budget, 712)
        for r in results[1:]:
            self.assertEqual(r["long_mm"], results[0]["long_mm"])
        self.assertLess(results[0]["long_mm"], .2)

    def test_survey_is_initial_and_has_nonzero_uncertainty(self):
        stages, reference, _ = board_states(replace(FULL, measured_reference=True), 901)
        actual = np.vstack([f(NOMINAL[i*N:(i+1)*N]-[center, 0])
                            for i, (f, center) in enumerate(zip(stages(0), (-895, 895)))])
        self.assertGreater(np.max(np.abs(reference-actual[:, :2])), .01)
        peak = np.vstack([f(NOMINAL[i*N:(i+1)*N]-[center, 0])
                          for i, (f, center) in enumerate(zip(stages(1), (-895, 895)))])
        self.assertGreater(np.max(np.abs(actual-peak)), .1)

    def test_coordinate_pipeline_has_no_double_undistortion(self):
        budget = replace(FULL, print_case="ideal", survey_mm=0, certificate_ppm=0)
        stages, reference, cert = board_states(budget, 19)
        cameras = cameras_at_tilt(1)
        models = tuple(estimator_camera(c, 1) for c in cameras)
        maps, rms = calibration_maps(cameras, models, stages(0), reference,
                                     np.zeros((2, 5, N, 2)), np.zeros((2, 5, N, 2)), 0)
        truth = validation_objects(0)
        from ruler_experiment import image_coordinates
        coords = [image_coordinates(c.project(truth[:, i*2:i*2+2].reshape(-1, 3)), model)
                  .reshape(len(truth), 2, 2)
                  for i, (c, model) in enumerate(zip(cameras, models))]
        result = score(maps, coords, truth, cert)
        self.assertLess(rms, 1e-6)
        self.assertLess(result["long_mm"], 1e-6)

    def test_clamp_rotation_preserves_physical_dimensions(self):
        actual = work_truth(9, FULL, 1)
        np.testing.assert_allclose(measures(actual[:, :, :2]),
                                   measures(validation_objects(0)[:, :, :2]), atol=1e-9)


if __name__ == "__main__":
    unittest.main()
