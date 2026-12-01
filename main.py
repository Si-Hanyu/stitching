"""Geometry-level simulation of a two-camera planar measurement system."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Wedge
import numpy as np
from numpy.typing import NDArray


Array = NDArray[np.float64]


@dataclass(frozen=True)
class Fixture:
    markers_per_side: int = 6
    coverage_scale: float = 1.0
    diameter_mm: float = 80.0

    def __post_init__(self) -> None:
        if self.markers_per_side not in (4, 6, 8, 25):
            raise ValueError("Markers per side must be 4, 6, 8 or 25")
        if not np.isfinite(self.coverage_scale) or not 0 < self.coverage_scale <= 1:
            raise ValueError("Coverage scale must be in (0, 1]")
        if not np.isfinite(self.diameter_mm) or self.diameter_mm <= 0:
            raise ValueError("Marker diameter must be finite and positive")
        _, points = standard_points(self)
        distances = np.linalg.norm(points[:, None, :2] - points[None, :, :2], axis=2)
        np.fill_diagonal(distances, np.inf)
        if self.diameter_mm >= distances.min():
            raise ValueError("Physical marker disks overlap or touch")


@dataclass(frozen=True)
class Camera:
    name: str
    center: Array
    rotation: Array
    focal_px: float = 4200.0
    width: int = 2448
    height: int = 2048
    distortion: tuple[float, float, float, float] = (-0.08, 0.015, 0.0003, -0.0002)
    principal_point: tuple[float, float] | None = None

    def project(self, points: Array) -> Array:
        local = (points - self.center) @ self.rotation.T
        if np.any(local[:, 2] <= 0):
            raise ValueError(f"{self.name}: point is behind the camera")
        xy = local[:, :2] / local[:, 2, None]
        return self.distort(xy) * self.focal_px + self.principal

    @property
    def principal(self) -> Array:
        if self.principal_point is not None:
            return np.array(self.principal_point, dtype=float)
        return np.array([self.width / 2, self.height / 2])

    def distort(self, xy: Array) -> Array:
        k1, k2, p1, p2 = self.distortion
        x, y = xy.T
        r2 = x * x + y * y
        radial = 1 + k1 * r2 + k2 * r2 * r2
        return np.column_stack((
            x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x),
            y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y,
        ))

    def undistort(self, pixels: Array) -> Array:
        observed = (pixels - self.principal) / self.focal_px
        xy = observed.copy()
        for _ in range(50):
            residual = observed - self.distort(xy)
            xy += residual
            if np.max(np.abs(residual)) < 1e-13:
                return xy * self.focal_px + self.principal
        raise ValueError(f"{self.name}: distortion inversion did not converge")

    def visible(self, pixels: Array, margin: float = 0) -> NDArray[np.bool_]:
        return (
            (pixels[:, 0] >= margin) & (pixels[:, 0] < self.width - margin)
            & (pixels[:, 1] >= margin) & (pixels[:, 1] < self.height - margin)
        )


def make_camera(name: str, center: list[float], target: list[float]) -> Camera:
    origin = np.array(center, dtype=float)
    forward = np.array(target, dtype=float) - origin
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 1.0, 0.0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    return Camera(name, origin, np.vstack((right, down, forward)))


def default_cameras() -> tuple[Camera, Camera]:
    return (
        make_camera("A", [-820, -120, 1800], [-750, 0, 0]),
        make_camera("B", [850, 100, 1850], [750, 0, 0]),
    )


def standard_points(fixture: Fixture | None = None) -> tuple[NDArray[np.int64], Array]:
    if fixture is None:
        fixture = Fixture()
    if fixture.markers_per_side == 25:
        offsets = [(x, y) for y in np.linspace(-300, 300, 5)
                   for x in np.linspace(-400, 400, 5)]
    else:
        offsets = [(-400, -300), (400, -300), (-400, 300), (400, 300)]
        if fixture.markers_per_side >= 6:
            offsets.extend([(0, -300), (0, 300)])
        if fixture.markers_per_side == 8:
            offsets.extend([(-400, 0), (400, 0)])
    points = [(center + x * fixture.coverage_scale, y * fixture.coverage_scale, 0)
              for center in (-750, 750) for x, y in offsets]
    return np.arange(1, len(points) + 1), np.array(points, dtype=float)


def ring_contour(center: Array, radius: float, samples: int = 128) -> Array:
    angles = np.linspace(0, 2 * np.pi, samples, endpoint=False)
    return center + np.column_stack((
        radius * np.cos(angles), radius * np.sin(angles), np.zeros(samples),
    ))


def marker_geometry(camera: Camera, center: Array, diameter_mm: float) -> dict:
    radius = diameter_mm / 2
    outer = camera.project(ring_contour(center, radius))
    code_outer = camera.project(ring_contour(center, radius, 256))
    code_inner = camera.project(ring_contour(center, radius * 0.65, 256))
    midpoint = camera.project(ring_contour(center, radius * 0.825, 720))
    # The code has 8 sectors; a black sector spans 39 of each 45 degrees.
    segment_lengths = np.linalg.norm(np.roll(midpoint, -1, axis=0) - midpoint, axis=1)
    cumulative = np.concatenate(([0], np.cumsum(np.tile(segment_lengths, 2))))
    starts = np.arange(len(midpoint))
    shortest_arc = np.min(cumulative[starts + 78] - cumulative[starts])
    shortest_gap = np.min(cumulative[starts + 12] - cumulative[starts])
    shortest_band = np.linalg.norm(code_outer - code_inner, axis=1).min()
    local = (outer - outer.mean(axis=0))
    singular = np.linalg.svd(local, compute_uv=False)
    axes = singular * np.sqrt(8 / len(outer))
    view = camera.center - center
    tilt = np.rad2deg(np.arccos(np.clip(abs(view[2]) / np.linalg.norm(view), 0, 1)))
    return {
        "full_visible": bool(np.all(camera.visible(outer, margin=5))),
        "view_angle_deg": float(tilt),
        "approx_major_diameter_px": float(axes[0]),
        "approx_minor_diameter_px": float(axes[1]),
        "min_code_arc_px": float(shortest_arc),
        "min_code_gap_px": float(shortest_gap),
        "min_code_band_px": float(shortest_band),
        "min_feature_px": float(min(shortest_arc, shortest_band, shortest_gap)),
    }


def normalize_points(points: Array) -> tuple[Array, Array]:
    if points.ndim != 2 or points.shape[1] != 2 or not np.all(np.isfinite(points)):
        raise ValueError("Expected finite N x 2 coordinates")
    center = points.mean(axis=0)
    centered = points - center
    if np.linalg.matrix_rank(centered) < 2:
        raise ValueError("Calibration points must not be collinear")
    scale = np.sqrt(2) / np.mean(np.linalg.norm(centered, axis=1))
    transform = np.array([
        [scale, 0, -scale * center[0]],
        [0, scale, -scale * center[1]],
        [0, 0, 1],
    ])
    return centered * scale, transform


def transform_points(matrix: Array, points: Array) -> Array:
    homogeneous = np.column_stack((points, np.ones(len(points)))) @ matrix.T
    if np.any(np.abs(homogeneous[:, 2]) < 1e-12):
        raise ValueError("Point maps to infinity")
    result = homogeneous[:, :2] / homogeneous[:, 2, None]
    if not np.all(np.isfinite(result)):
        raise ValueError("Non-finite transformed coordinates")
    return result


def fit_homography(source: Array, destination: Array) -> Array:
    if source.shape != destination.shape or len(source) < 4:
        raise ValueError("At least four paired 2D points are required")
    src, ts = normalize_points(source)
    dst, td = normalize_points(destination)
    x, y = src.T
    u, v = dst.T
    zeros = np.zeros(len(src))
    ones = np.ones(len(src))
    rows = np.empty((len(src) * 2, 9))
    rows[0::2] = np.column_stack((-x, -y, -ones, zeros, zeros, zeros, u*x, u*y, u))
    rows[1::2] = np.column_stack((zeros, zeros, zeros, -x, -y, -ones, v*x, v*y, v))
    # Four correspondences produce an 8 x 9 matrix; retain its null-space vector.
    _, singular, vh = np.linalg.svd(rows, full_matrices=len(rows) < 9)
    if np.sum(singular > singular[0] * 1e-10) < 8:
        raise ValueError("Degenerate calibration correspondences")
    matrix = np.linalg.inv(td) @ vh[-1].reshape(3, 3) @ ts
    return matrix / np.linalg.norm(matrix)


@dataclass(frozen=True)
class PlaneMap:
    camera_model: Camera
    matrix: Array
    ids: NDArray[np.int64]
    reprojection_rms_px: float

    def recover(self, pixels: Array) -> Array:
        return transform_points(self.matrix, self.camera_model.undistort(pixels))


def calibrate(
    camera_model: Camera,
    ids: NDArray[np.int64],
    pixels: Array,
    reference: dict[int, Array],
) -> PlaneMap:
    """The estimator receives observations and surveyed coordinates, not camera pose."""
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Duplicate calibration IDs")
    if len(ids) != len(pixels):
        raise ValueError("Each calibration ID must have one observed point")
    unknown = [int(identifier) for identifier in ids if int(identifier) not in reference]
    if unknown:
        raise ValueError(f"Unknown calibration IDs: {unknown}")
    xy = np.array([reference[int(identifier)][:2] for identifier in ids])
    corrected = camera_model.undistort(pixels)
    matrix = fit_homography(corrected, xy)
    predicted = transform_points(np.linalg.inv(matrix), xy)
    rms = float(np.sqrt(np.mean(np.sum((predicted - corrected)**2, axis=1))))
    if rms > 3.0:
        raise ValueError(f"{camera_model.name}: calibration RMS {rms:.3f} px exceeds 3 px")
    return PlaneMap(camera_model, matrix, ids.copy(), rms)


def observe(camera: Camera, points: Array, rng: np.random.Generator, sigma: float) -> Array:
    pixels = camera.project(points)
    if not np.all(camera.visible(pixels, margin=5)):
        raise ValueError(f"{camera.name}: requested measurement is outside its field of view")
    return pixels + rng.normal(0, sigma, pixels.shape)


def estimator_camera(camera: Camera, distortion_scale: float) -> Camera:
    # Deliberately omit ground-truth extrinsics from the estimation model.
    return Camera(
        camera.name, np.zeros(3), np.eye(3), camera.focal_px,
        camera.width, camera.height,
        tuple(value * distortion_scale for value in camera.distortion),
    )


def calibrate_scene(
    rng: np.random.Generator,
    sigma: float,
    survey_sigma_mm: float = 0,
    distortion_scale: float = 1,
    fixture: Fixture | None = None,
    missing_ids: tuple[int, ...] = (),
) -> tuple[tuple[Camera, Camera], tuple[PlaneMap, PlaneMap]]:
    if fixture is None:
        fixture = Fixture()
    cameras = default_cameras()
    ids, points = standard_points(fixture)
    surveyed = points.copy()
    surveyed[:, :2] += rng.normal(0, survey_sigma_mm, (len(points), 2))
    reference = dict(zip(ids.tolist(), surveyed))
    maps = []
    for camera in cameras:
        pixels = camera.project(points)
        center_mask = camera.visible(pixels)
        mask = np.zeros(len(points), dtype=bool)
        for index in np.flatnonzero(center_mask):
            contour = camera.project(ring_contour(points[index], fixture.diameter_mm / 2))
            if not np.all(camera.visible(contour, margin=5)):
                raise ValueError(f"{camera.name}: marker {ids[index]} is clipped")
            mask[index] = True
        # Draw noise before dropping IDs to pair dropout comparisons fairly.
        noise = rng.normal(0, sigma, pixels.shape)
        mask &= ~np.isin(ids, missing_ids)
        noisy = (pixels + noise)[mask]
        maps.append(calibrate(
            estimator_camera(camera, distortion_scale), ids[mask], noisy, reference,
        ))
    if np.intersect1d(maps[0].ids, maps[1].ids).size:
        raise ValueError("Default scenario must have no shared visible calibration IDs")
    return cameras, (maps[0], maps[1])


def workpiece_points(height_mm: float = 0) -> Array:
    return np.array([
        [-1000, -200, height_mm], [-1000, 200, height_mm],
        [1000, -200, height_mm], [1000, 200, height_mm],
    ], dtype=float)


def recover_features(
    cameras: tuple[Camera, Camera],
    maps: tuple[PlaneMap, PlaneMap],
    points: Array,
    rng: np.random.Generator,
    sigma: float,
) -> Array:
    return np.vstack((
        maps[0].recover(observe(cameras[0], points[:2], rng, sigma)),
        maps[1].recover(observe(cameras[1], points[2:], rng, sigma)),
    ))


def dimensions(xy: Array) -> dict[str, float]:
    return {
        "lower_length_mm": float(np.linalg.norm(xy[2] - xy[0])),
        "upper_length_mm": float(np.linalg.norm(xy[3] - xy[1])),
        "diagonal_mm": float(np.linalg.norm(xy[3] - xy[0])),
        "x_span_mm": float((xy[2, 0] + xy[3, 0] - xy[0, 0] - xy[1, 0]) / 2),
    }


def verify_independent_bars(
    cameras: tuple[Camera, Camera],
    maps: tuple[PlaneMap, PlaneMap],
    rng: np.random.Generator,
    sigma: float,
) -> list[dict[str, float]]:
    results = []
    for y, angle_deg in ((-80, -5), (0, 0), (80, 5)):
        angle = np.deg2rad(angle_deg)
        positions = np.array([-1050, -850, 850, 1050])
        points = np.column_stack((
            positions * np.cos(angle), y + positions * np.sin(angle), np.zeros(4),
        ))
        recovered = recover_features(cameras, maps, points, rng, sigma)
        for name, a, b in (("local_A", 0, 1), ("local_B", 2, 3), ("cross_camera", 0, 3)):
            truth = float(np.linalg.norm(points[b] - points[a]))
            measured = float(np.linalg.norm(recovered[b] - recovered[a]))
            results.append({
                "placement_y_mm": y, "angle_deg": angle_deg, "distance": name,
                "truth_mm": truth, "measured_mm": measured, "error_mm": measured - truth,
            })
    return results


def monte_carlo(
    trials: int, seed: int, fixture: Fixture,
) -> list[dict[str, float | str | int]]:
    cases = [
        ("pixel_noise_px", value, value, 0, 0, 0, 1)
        for value in (0, 0.05, 0.1, 0.25, 0.5, 1)
    ] + [
        ("height_mm", value, 0.1, value, 0, 0, 1)
        for value in (0, 0.5, 1, 2, 5, 10)
    ] + [
        ("survey_sigma_mm", value, 0.1, 0, value, 0, 1)
        for value in (0, 0.02, 0.05, 0.1, 0.25)
    ] + [
        ("camera_B_shift_x_mm", value, 0.1, 0, 0, value, 1)
        for value in (0, 0.05, 0.1, 0.5, 1)
    ] + [
        ("distortion_coefficient_scale", value, 0.1, 0, 0, 0, value)
        for value in (1, 0.95, 0.9, 0.5, 0)
    ]
    rows = []
    truth = dimensions(workpiece_points()[:, :2])
    for parameter, value, sigma, height, survey, shift, distortion_scale in cases:
        # Common random numbers make nearby sensitivity cases directly comparable.
        rng = np.random.default_rng(seed)
        errors = {name: [] for name in truth}
        for _ in range(trials):
            cameras, maps = calibrate_scene(
                rng, sigma, survey, distortion_scale, fixture,
            )
            moved = replace(cameras[1], center=cameras[1].center + [shift, 0, 0])
            recovered = recover_features(
                (cameras[0], moved), maps, workpiece_points(height), rng, sigma,
            )
            measured = dimensions(recovered)
            for name in truth:
                errors[name].append(measured[name] - truth[name])
        for name, samples in errors.items():
            array = np.array(samples)
            rows.append({
                "parameter": parameter, "value": value, "dimension": name, "trials": trials,
                "bias_mm": float(array.mean()), "std_mm": float(array.std(ddof=1)),
                "p95_abs_mm": float(np.percentile(np.abs(array), 95)),
                "max_abs_mm": float(np.max(np.abs(array))),
            })
    return rows


def layout_comparison(trials: int, seed: int, diameter_mm: float, sigma: float) -> list[dict]:
    rows = []
    for count in (4, 6, 8):
        for coverage in (1.0, 0.5):
            fixture = Fixture(count, coverage, diameter_mm)
            ids, _ = standard_points(fixture)
            for missing in (None, *ids.tolist()):
                missing_ids = () if missing is None else (missing,)
                row = {
                    "markers_per_side": count, "coverage_scale": coverage,
                    "diameter_mm": diameter_mm, "pixel_noise_px": sigma,
                    "missing_id": missing, "trials": trials,
                    "failed_trials": 0, "failure_reason": "",
                    "length_bias_mm": None, "length_p95_abs_mm": None,
                    "length_max_abs_mm": None, "corner_p95_max_error_mm": None,
                    "mean_calibration_rms_px": None,
                }
                if missing is not None and count == 4:
                    row.update(failed_trials=trials,
                               failure_reason="Only 3 points remain in one camera; need at least 4")
                    rows.append(row)
                    continue
                rng = np.random.default_rng(seed)
                errors, corner_errors, residuals = [], [], []
                for _ in range(trials):
                    cameras, maps = calibrate_scene(
                        rng, sigma, fixture=fixture, missing_ids=missing_ids,
                    )
                    truth = workpiece_points()
                    recovered = recover_features(cameras, maps, truth, rng, sigma)
                    errors.append(dimensions(recovered)["lower_length_mm"] - 2000)
                    corner_errors.append(float(
                        np.linalg.norm(recovered - truth[:, :2], axis=1).max(),
                    ))
                    residuals.append(np.mean([m.reprojection_rms_px for m in maps]))
                row.update(
                    length_bias_mm=float(np.mean(errors)),
                    length_p95_abs_mm=float(np.percentile(np.abs(errors), 95)),
                    length_max_abs_mm=float(np.max(np.abs(errors))),
                    corner_p95_max_error_mm=float(np.percentile(corner_errors, 95)),
                    mean_calibration_rms_px=float(np.mean(residuals)),
                )
                rows.append(row)
    return rows


def tilt_camera(angle_deg: float) -> Camera:
    angle = np.deg2rad(angle_deg)
    distance = 1800
    return make_camera(
        "tilt", [-750, -distance * np.sin(angle), distance * np.cos(angle)],
        [-750, 0, 0],
    )


def tilt_analysis(fixture: Fixture, min_feature_px: float) -> list[dict]:
    ids, points = standard_points(fixture)
    rows = []
    for angle in (0, 15, 30, 45, 60):
        camera = tilt_camera(angle)
        for identifier, point in zip(ids[:fixture.markers_per_side],
                                     points[:fixture.markers_per_side]):
            geometry = marker_geometry(camera, point, fixture.diameter_mm)
            rows.append({
                "nominal_camera_tilt_deg": angle, "id": int(identifier),
                "diameter_mm": fixture.diameter_mm, **geometry,
                "sampling_threshold_px": min_feature_px,
                "sampling_screen_pass": (
                    geometry["full_visible"] and geometry["min_feature_px"] >= min_feature_px
                ),
            })
    return rows


def plot_projected_ring(
    ax: plt.Axes, camera: Camera, center: Array, identifier: int, radius: float,
) -> None:
    ax.add_patch(Polygon(camera.project(ring_contour(center, radius * 0.25)),
                         closed=True, color="black"))
    for bit in range(8):
        if identifier & (1 << bit):
            angles = np.deg2rad(np.linspace(bit * 45 + 3, (bit + 1) * 45 - 3, 20))
            outer = center + np.column_stack((
                radius * np.cos(angles), radius * np.sin(angles), np.zeros(len(angles)),
            ))
            inner = center + (outer[::-1] - center) * 0.65
            ax.add_patch(Polygon(camera.project(np.vstack((outer, inner))),
                                 closed=True, color="black"))


def plot_ring(ax: plt.Axes, center: Array, identifier: int, radius: float) -> None:
    ax.add_patch(plt.Circle(center, radius * 0.25, color="black"))
    # Schematic code only: bit orientation is supplied, not decoded from images.
    for bit in range(8):
        if identifier & (1 << bit):
            ax.add_patch(Wedge(
                center, radius, bit * 45 + 3, (bit + 1) * 45 - 3,
                width=radius * 0.35, color="black",
            ))


def plot_scene(
    output: Path, cameras: tuple[Camera, Camera], maps: tuple[PlaneMap, PlaneMap],
    recovered: Array, fixture: Fixture,
) -> None:
    ids, points = standard_points(fixture)
    corners = workpiece_points()
    outline = corners[[0, 2, 3, 1, 0]]
    fig, ax = plt.subplots(figsize=(13, 5))
    for identifier, point in zip(ids, points):
        plot_ring(ax, point[:2], int(identifier), fixture.diameter_mm / 2)
    ax.plot(outline[:, 0], outline[:, 1], "b-", label="Unmarked workpiece (separate capture)")
    ax.scatter(recovered[:, 0], recovered[:, 1], marker="+", color="red", label="Recovered corners")
    for camera in cameras:
        image_border = np.array([
            [0, 0], [camera.width, 0], [camera.width, camera.height],
            [0, camera.height], [0, 0],
        ], dtype=float)
        border = camera.undistort(image_border)
        local_ray = np.column_stack(((border - camera.principal) / camera.focal_px, np.ones(5)))
        world_ray = local_ray @ camera.rotation
        t = -camera.center[2] / world_ray[:, 2]
        footprint = camera.center + t[:, None] * world_ray
        ax.plot(footprint[:, 0], footprint[:, 1], "--", label=f"Camera {camera.name} footprint")
    ax.set(xlabel="X (mm)", ylabel="Y (mm)", title="Surveyed 2D ring fixture / measurement plane")
    ax.set_aspect("equal")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "scene.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    for ax, camera, plane_map in zip(axes, cameras, maps):
        visible = np.isin(ids, plane_map.ids)
        for identifier, point in zip(ids[visible], points[visible]):
            projected = camera.project(point[None, :])[0]
            plot_projected_ring(ax, camera, point, int(identifier), fixture.diameter_mm / 2)
            ax.text(projected[0] + 10, projected[1] - 105, str(identifier), fontsize=8)
        ax.set(
            xlim=(0, camera.width), ylim=(camera.height, 0),
            title=f"Camera {camera.name}: schematic calibration observations",
            xlabel="u (px)", ylabel="v (px)",
        )
        ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(output / "camera_views.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    for ax, camera in zip(axes, cameras):
        pixels = camera.project(outline)
        ax.fill(pixels[:, 0], pixels[:, 1], color="silver", edgecolor="black")
        visible = np.array([0, 1]) if camera.name == "A" else np.array([2, 3])
        observed = camera.project(corners[visible])
        ax.scatter(observed[:, 0], observed[:, 1], color="red", marker="+", label="Ideal corners")
        ax.set(
            xlim=(0, camera.width), ylim=(camera.height, 0),
            title=f"Camera {camera.name}: unmarked rectangular workpiece",
            xlabel="u (px)", ylabel="v (px)",
        )
        ax.set_aspect("equal")
        ax.legend()
    fig.suptitle("Geometric outline only: no texture, lighting or image-based edge detection")
    fig.tight_layout()
    fig.savefig(output / "workpiece_views.png", dpi=160)
    plt.close(fig)


def plot_layout_comparison(output: Path, rows: list[dict], diameter_mm: float) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, count in zip(axes[0], (4, 6, 8)):
        for coverage, color in ((1, "black"), (0.5, "tab:orange")):
            _, points = standard_points(Fixture(count, coverage, diameter_mm))
            for identifier, point in enumerate(points[:count], 1):
                ax.add_patch(plt.Circle(
                    point[:2] - [-750, 0], diameter_mm / 2,
                    fill=False, edgecolor=color,
                ))
            ax.scatter([], [], facecolors="none", edgecolors=color, label=f"coverage={coverage}")
        ax.set(xlim=(-500, 500), ylim=(-400, 400), title=f"{count} markers per camera",
               xlabel="Local X (mm)", ylabel="Y (mm)")
        ax.set_aspect("equal")
        ax.legend(fontsize=8)
    for ax, coverage in zip(axes[1, :2], (1, 0.5)):
        for missing, label in ((False, "All points"), (True, "Worst single-ID loss")):
            values = []
            for count in (4, 6, 8):
                selected = [r for r in rows if r["markers_per_side"] == count
                            and r["coverage_scale"] == coverage
                            and (r["missing_id"] is not None) == missing]
                valid = [r["length_p95_abs_mm"] for r in selected if r["failed_trials"] == 0]
                values.append(max(valid) if valid else np.nan)
            ax.plot((4, 6, 8), values, "o-", label=label)
        ax.text(0.03, 0.96, "4 markers + 1 lost: calibration fails",
                transform=ax.transAxes, va="top", fontsize=8)
        ax.set(xlabel="Markers per side", ylabel="Length absolute error P95 (mm)",
               title=f"Coverage scale = {coverage}", xticks=(4, 6, 8))
        ax.legend(loc="lower left", fontsize=8)
        ax.grid(alpha=0.3)
    axes[1, 2].axis("off")
    axes[1, 2].text(
        0, 0.95, "Identical physical diameter and pixel noise.\n"
        "Each ID is dropped separately, on either camera.\n"
        "Worst = maximum P95 across those scenarios.\n"
        "Narrow coverage can require extrapolation.\n"
        "Missing-ID failure is explicit, not zero error.",
        va="top", fontsize=10, linespacing=1.8,
    )
    fig.tight_layout()
    fig.savefig(output / "layout_comparison.png", dpi=160)
    plt.close(fig)


def plot_tilt(output: Path, fixture: Fixture, rows: list[dict]) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    center = np.array([-750.0, 0, 0])
    for ax, angle in zip(axes.flat, (0, 15, 30, 45, 60)):
        camera = tilt_camera(angle)
        projected = camera.project(center[None, :])[0]
        plot_projected_ring(ax, camera, center, 45, fixture.diameter_mm / 2)
        half_width = fixture.diameter_mm * camera.focal_px / 1800 * 0.65
        ax.set(xlim=(projected[0] - half_width, projected[0] + half_width),
               ylim=(projected[1] + half_width, projected[1] - half_width),
               title=f"Camera tilt {angle} deg (ID 45 example)")
        ax.set_aspect("equal")
    ax = axes.flat[-1]
    for key, label in (("approx_minor_diameter_px", "Min minor diameter"),
                       ("min_feature_px", "Min code feature")):
        values = [min(r[key] for r in rows if r["nominal_camera_tilt_deg"] == a)
                  for a in (0, 15, 30, 45, 60)]
        ax.plot((0, 15, 30, 45, 60), values, "o-", label=label)
    ax.set(xlabel="Nominal tilt (deg)", ylabel="Projected size (px)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.suptitle("Physical projection only: not a decoder or decode-success prediction")
    fig.tight_layout()
    fig.savefig(output / "ring_tilt.png", dpi=160)
    plt.close(fig)


def plot_sensitivity(output: Path, rows: list[dict]) -> None:
    parameters = list(dict.fromkeys(row["parameter"] for row in rows))
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, parameter in zip(axes.flat, parameters):
        selected = [
            row for row in rows
            if row["parameter"] == parameter and row["dimension"] == "lower_length_mm"
        ]
        ax.plot([r["value"] for r in selected], [r["p95_abs_mm"] for r in selected], "o-")
        ax.set(xlabel=parameter, ylabel="95th percentile absolute error (mm)")
        ax.grid(alpha=0.3)
    axes.flat[-1].axis("off")
    fig.suptitle("Cross-camera 2000 mm length: simulated sensitivity, not equipment accuracy")
    fig.tight_layout()
    fig.savefig(output / "sensitivity.png", dpi=160)
    plt.close(fig)


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(
    output: Path, trials: int, seed: int, sigma: float,
    fixture: Fixture | None = None, min_feature_px: float = 4,
) -> None:
    if trials < 2:
        raise ValueError("At least two Monte Carlo trials are required")
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("Pixel noise must be finite and non-negative")
    if not np.isfinite(min_feature_px) or min_feature_px <= 0:
        raise ValueError("Minimum code feature must be finite and positive")
    if fixture is None:
        fixture = Fixture()
    rng = np.random.default_rng(seed)
    cameras, maps = calibrate_scene(rng, sigma, fixture=fixture)
    recovered = recover_features(cameras, maps, workpiece_points(), rng, sigma)
    truth = dimensions(workpiece_points()[:, :2])
    measured = dimensions(recovered)
    bars = verify_independent_bars(cameras, maps, rng, sigma)
    ideal_cameras, ideal_maps = calibrate_scene(np.random.default_rng(seed), 0, fixture=fixture)
    ideal = dimensions(recover_features(
        ideal_cameras, ideal_maps, workpiece_points(), np.random.default_rng(seed), 0,
    ))
    ideal_error = max(abs(ideal[name] - truth[name]) for name in truth)
    if ideal_error > 1e-6:
        raise RuntimeError(f"Ideal recovery failed: {ideal_error} mm")
    rows = monte_carlo(trials, seed, fixture)
    comparison = layout_comparison(trials, seed, fixture.diameter_mm, sigma)
    tilt = tilt_analysis(fixture, min_feature_px)
    report = {
        "mode": "geometry_only_not_image_detection",
        "seed": seed, "trials_per_case": trials, "example_pixel_noise_px": sigma,
        "units": {"world": "mm", "image": "px"},
        "scene": {
            "fixture": {
                "markers_per_side": fixture.markers_per_side,
                "coverage_scale": fixture.coverage_scale,
                "diameter_mm": fixture.diameter_mm,
            },
            "image_size_px": [cameras[0].width, cameras[0].height],
            "ground_truth_cameras": {
                c.name: {
                    "center_mm": c.center.tolist(),
                    "world_to_camera_rotation": c.rotation.tolist(),
                    "focal_px": c.focal_px, "principal_px": c.principal.tolist(),
                    "distortion_k1_k2_p1_p2": list(c.distortion),
                } for c in cameras
            },
            "standard": [
                {"id": int(identifier), "xy_mm": point[:2].tolist()}
                for identifier, point in zip(*standard_points(fixture))
            ],
            "workpiece_truth_xyz_mm": workpiece_points().tolist(),
        },
        "ideal_max_dimension_error_mm": ideal_error,
        "shared_visible_calibration_ids": [],
        "calibration": {
            m.camera_model.name: {
                "ids": m.ids.tolist(), "reprojection_rms_px": m.reprojection_rms_px,
                "undistorted_pixel_to_plane": m.matrix.tolist(),
            } for m in maps
        },
        "example_dimensions": {
            name: {"truth_mm": truth[name], "measured_mm": measured[name],
                   "error_mm": measured[name] - truth[name]} for name in truth
        },
        "recovered_workpiece_corners_mm": recovered.tolist(),
        "independent_bar_checks": bars,
        "sensitivity": rows,
        "layout_comparison": comparison,
        "tilt_sampling_analysis": tilt,
        "marker_projection": [
            {"camera": c.name, "id": int(identifier),
             **marker_geometry(c, point, fixture.diameter_mm)}
            for c, plane_map in zip(cameras, maps)
            for identifier, point in zip(*standard_points(fixture))
            if identifier in plane_map.ids
        ],
        "limitations": [
            "Synthetic IDs and center/corner observations; no image decoding or edge detection.",
            "Intrinsics are supplied; only distortion mismatch is swept.",
            "Fixture survey errors are independent XY noise, not a complete metrology model.",
            "Code graphics are schematic, not a proposed patent-cleared marker design.",
            "Main sensitivity trials must succeed; expected 4-minus-1 failures are reported separately.",
            "Tilt sampling screen is configurable, not an empirically validated decoding limit.",
        ],
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8",
    )
    write_csv(output / "sensitivity.csv", rows)
    write_csv(output / "independent_bar_checks.csv", bars)
    write_csv(output / "layout_comparison.csv", comparison)
    write_csv(output / "ring_tilt.csv", tilt)
    plot_scene(output, cameras, maps, recovered, fixture)
    plot_sensitivity(output, rows)
    plot_layout_comparison(output, comparison, fixture.diameter_mm)
    plot_tilt(output, fixture, tilt)
    print(f"Output: {output.resolve()}")
    print(f"Calibration points: A={len(maps[0].ids)}, B={len(maps[1].ids)}, shared=0")
    print(f"Ideal maximum dimension error: {ideal_error:.3e} mm")
    for name in truth:
        print(f"{name}: truth={truth[name]:.6f}, measured={measured[name]:.6f}, "
              f"error={measured[name] - truth[name]:+.6f} mm")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("simulation_output"))
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pixel-noise", type=float, default=0.1)
    parser.add_argument("--markers-per-side", type=int, choices=(4, 6, 8, 25), default=6)
    parser.add_argument("--marker-diameter", type=float, default=80, help="Physical diameter in mm")
    parser.add_argument("--coverage-scale", type=float, default=1)
    parser.add_argument("--min-feature-px", type=float, default=4,
                        help="Advisory sampling screen, not a decoding guarantee")
    args = parser.parse_args()
    run(args.output, args.trials, args.seed, args.pixel_noise,
        Fixture(args.markers_per_side, args.coverage_scale, args.marker_diameter),
        args.min_feature_px)


if __name__ == "__main__":
    main()
