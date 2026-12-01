"""Generate one paired dot/checker calibration and measurement example."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from image_simulation import estimator_camera
from print_target_experiment import BASE, pixel_trial
from paper_board_experiment import pixel_workpieces
from ruler_experiment import cameras_at_tilt


def run(output: Path, seed: int = 85720) -> dict:
    cv2.setNumThreads(1)
    output.mkdir(parents=True, exist_ok=True)
    cameras = cameras_at_tilt(1)
    models = tuple(estimator_camera(camera, 1) for camera in cameras)
    work = pixel_workpieces(cameras, models, 0, seed, output)
    results = {}
    for pattern in ("dots", "checker"):
        target = output / pattern
        target.mkdir(parents=True, exist_ok=True)
        measurements, extraction = pixel_trial(pattern, BASE, cameras, models, seed, work, target)
        results[pattern] = {
            "feature_error_p95_px": extraction,
            "points_42": measurements["42"],
        }
        error = measurements["42"]["long_mm"]
        if not np.isfinite(error) or error >= .30:
            raise RuntimeError(f"{pattern}: example long-size error {error:.6f} mm exceeds 0.30 mm")
    report = {"schema_version": 1, "units": "mm", "seed": seed,
              "description": "Ideal print, 1 degree camera tilt, full distortion correction",
              "results": results}
    (output / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False),
                                         encoding="utf-8")
    print(f"Saved dot/checker images and measurements: {output / 'result.json'}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("output") / "example")
    parser.add_argument("--seed", type=int, default=85720)
    args = parser.parse_args()
    run(args.output, args.seed)
