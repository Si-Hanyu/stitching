"""Image-driven ring decoding, planar metrology and bounded fixture search."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares, linear_sum_assignment

from main import (
    Array, Camera, Fixture, PlaneMap, default_cameras, dimensions, estimator_camera,
    fit_homography, ring_contour, standard_points, transform_points, write_csv,
    workpiece_points, tilt_camera,
)


class VisionError(ValueError):
    """An explicit image-quality or measurement failure."""


CODEBOOK_VERSION = "experimental-ring16-dihedral4-v2"


@lru_cache(maxsize=1)
def codebook() -> Array:
    """Twelve balanced words, separated under rotations and reversed traversal."""
    words = []
    rng = np.random.default_rng(20261030)
    for _ in range(100000):
        word = rng.integers(0, 2, 16, dtype=np.uint8)
        if not 6 <= word.sum() <= 10:
            continue
        if min(np.count_nonzero(word != np.roll(word, k)) for k in range(1, 16)) < 4:
            continue
        if min(np.count_nonzero(word != np.roll(word[::-1], k)) for k in range(16)) < 4:
            continue
        if any(min(np.count_nonzero(word != np.roll(variant, k))
                   for variant in (other, other[::-1]) for k in range(16)) < 4
               for other in words):
            continue
        words.append(word)
        if len(words) == 12:
            return np.array(words, dtype=float)
    raise RuntimeError("Could not construct the experimental ring codebook")


def intrinsic(camera: Camera) -> Array:
    return np.array([[camera.focal_px, 0, camera.principal[0]],
                     [0, camera.focal_px, camera.principal[1]], [0, 0, 1]])


def distortion(camera: Camera) -> Array:
    return np.array([*camera.distortion, 0.0])


def undistort_pixels(camera: Camera, pixels: Array) -> Array:
    return cv2.undistortPoints(
        np.asarray(pixels, dtype=np.float64).reshape(-1, 1, 2),
        intrinsic(camera), distortion(camera), P=intrinsic(camera),
    ).reshape(-1, 2)


def plane_pixels(camera: Camera, pixels: Array, height_mm: float = 0) -> Array:
    corrected = undistort_pixels(camera, pixels)
    rays = np.column_stack(((corrected - camera.principal) / camera.focal_px,
                            np.ones(len(corrected)))) @ camera.rotation
    return camera.center + rays * ((height_mm - camera.center[2]) / rays[:, 2, None])


@dataclass(frozen=True)
class Imaging:
    blur_px: float = 0.8
    noise_gray: float = 1.5
    supersample: int = 3

    def __post_init__(self) -> None:
        if not np.isfinite(self.blur_px) or self.blur_px < 0:
            raise ValueError("Blur must be finite and non-negative")
        if not np.isfinite(self.noise_gray) or self.noise_gray < 0:
            raise ValueError("Image noise must be finite and non-negative")
        if self.supersample not in (2, 3, 4):
            raise ValueError("Supersample must be 2, 3 or 4")


def finish_image(image: Array, rng: np.random.Generator, imaging: Imaging) -> NDImage:
    if imaging.blur_px:
        image = cv2.GaussianBlur(image, (0, 0), imaging.blur_px)
    image = image + rng.normal(0, imaging.noise_gray, image.shape)
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)


NDImage = np.ndarray


def render_fixture(
    camera: Camera, fixture: Fixture, rng: np.random.Generator, imaging: Imaging,
    missing: tuple[int, ...] = (), rotation_deg: float = 0,
    marker_data: tuple[np.ndarray, Array] | None = None,
    *, marker_bases: Array | None = None, ink_gray: float = 25,
) -> NDImage:
    image = np.full((camera.height, camera.width), 230, dtype=np.float32)
    ids, points = standard_points(fixture) if marker_data is None else marker_data
    radius = fixture.diameter_mm / 2
    ss = imaging.supersample
    if marker_bases is not None and marker_bases.shape != (len(points), 3, 2):
        raise ValueError("Marker bases must have shape (number of markers, 3, 2)")
    for k, (identifier, center) in enumerate(zip(ids, points)):
        projected = camera.project(center[None])[0]
        if not camera.visible(projected[None])[0] or identifier in missing:
            continue
        contour = ring_contour(center, radius * 1.12)
        if marker_bases is not None:
            basis = marker_bases[k]
            contour = center + (contour - center)[:, :2] @ basis.T
        border = camera.project(contour)
        if not np.all(camera.visible(border, margin=4)):
            raise VisionError(f"{camera.name}: marker {identifier} or its quiet margin is clipped")
        x0, y0 = np.floor(border.min(axis=0) - 3).astype(int)
        x1, y1 = np.ceil(border.max(axis=0) + 3).astype(int)
        x = x0 + (np.arange((x1 - x0) * ss) + 0.5) / ss - 0.5
        y = y0 + (np.arange((y1 - y0) * ss) + 0.5) / ss - 0.5
        xx, yy = np.meshgrid(x, y)
        pixels = np.column_stack((xx.ravel(), yy.ravel()))
        if marker_bases is None:
            world = plane_pixels(camera, pixels, float(center[2]))
            offset = world[:, :2] - center[:2]
        else:
            corrected = undistort_pixels(camera, pixels)
            rays = np.column_stack(((corrected - camera.principal) / camera.focal_px,
                                    np.ones(len(corrected)))) @ camera.rotation
            normal = np.cross(basis[:, 0], basis[:, 1])
            world = camera.center + rays * (((center - camera.center) @ normal)
                                            / (rays @ normal))[:, None]
            offset = (world - center) @ np.linalg.pinv(basis).T
        r = np.linalg.norm(offset, axis=1) / radius
        theta = np.mod(np.arctan2(offset[:, 1], offset[:, 0])
                       - np.deg2rad(rotation_deg + int(identifier) * 17), 2 * np.pi)
        bits = codebook()[int(identifier) - 1, (theta * 16 / (2 * np.pi)).astype(int)]
        black = ((r >= 0.9) & (r <= 1)) | (r <= 0.23) | (
            (r >= 0.60) & (r <= 0.80) & (bits > 0.5)
        )
        tile = np.where(black, ink_gray, 230).reshape(len(y), len(x)).astype(np.float32)
        image[y0:y1, x0:x1] = cv2.resize(tile, (x1-x0, y1-y0), interpolation=cv2.INTER_AREA)
    # Mild reproducible illumination gradient, without changing code identities.
    image += np.linspace(-6, 6, camera.width, dtype=np.float32)[None, :]
    return finish_image(image, rng, imaging)


def render_workpiece(
    camera: Camera, points: Array, rng: np.random.Generator, imaging: Imaging,
) -> NDImage:
    polygon = points[[0, 2, 3, 1]]
    if not np.allclose(points[:, 2], points[0, 2]):
        raise ValueError("Workpiece renderer requires a horizontal plane")
    dense = np.vstack([
        a + np.linspace(0, 1, 256, endpoint=False)[:, None] * (b - a)
        for a, b in zip(polygon, np.roll(polygon, -1, axis=0))
    ])
    ss = imaging.supersample
    mask = np.zeros((camera.height, camera.width), dtype=np.uint8)
    projected = camera.project(dense)
    cv2.fillPoly(mask, [np.rint(projected).astype(np.int32)], 255)
    image = np.where(mask > 0, 55, 220).astype(np.float32)
    # Only boundary pixels need expensive ray integration. Interior pixels are
    # constant; this avoids fillPoly's inclusive-boundary size bias.
    band = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8))
    y, x = np.nonzero(band)
    offsets = (np.arange(ss) + 0.5) / ss - 0.5
    dx, dy = np.meshgrid(offsets, offsets)
    pixels = np.column_stack((x, y))[:, None, :] + np.column_stack((dx.ravel(), dy.ravel()))
    world = plane_pixels(camera, pixels.reshape(-1, 2), float(points[0, 2]))[:, :2]
    basis = np.column_stack((points[2, :2] - points[0, :2], points[1, :2] - points[0, :2]))
    uv = (world - points[0, :2]) @ np.linalg.inv(basis).T
    inside = np.all((uv >= 0) & (uv <= 1), axis=1).reshape(len(x), ss * ss)
    image[y, x] = 220 - 165 * inside.mean(axis=1)
    return finish_image(image, rng, imaging)


def sample(image: NDImage, points: Array) -> Array:
    if (points[:, 0].min() < 1 or points[:, 0].max() >= image.shape[1] - 1
            or points[:, 1].min() < 1 or points[:, 1].max() >= image.shape[0] - 1):
        raise VisionError("Sampling contour is clipped")
    return cv2.remap(
        image.astype(np.float32, copy=False), points[:, 0].astype(np.float32).reshape(1, -1),
        points[:, 1].astype(np.float32).reshape(1, -1), cv2.INTER_LINEAR,
    ).ravel()


def subpixel_boundary(image: NDImage, contour: Array) -> Array:
    ellipse = cv2.fitEllipse(contour.astype(np.float32).reshape(-1, 1, 2))
    center, axes, angle = ellipse
    angles = np.linspace(0, 2 * np.pi, 160, endpoint=False)
    phi = np.deg2rad(angle)
    rotation = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
    offsets = np.column_stack((np.cos(angles), np.sin(angles))) * (np.array(axes) / 2)
    estimated = offsets @ rotation.T + center
    normals = (offsets / (np.array(axes) / 2)**2) @ rotation.T
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    distances = np.linspace(-2.5, 2.5, 41)
    locations = estimated[:, None, :] + normals[:, None, :] * distances[None, :, None]
    profiles = sample(image, locations.reshape(-1, 2)).reshape(len(angles), -1)
    # A thin locating ring can already become white again at the inward end
    # of the profile. Use its dark trough, not that inner white boundary.
    lo = np.partition(profiles[:, :25], 3, axis=1)[:, :3].mean(axis=1)
    hi = profiles[:, -5:].mean(axis=1)
    if np.percentile(hi - lo, 10) < 70:
        raise VisionError("Outer locating circle has insufficient edge contrast")
    threshold = (hi + lo) / 2
    crossings = []
    for profile, level in zip(profiles, threshold):
        indexes = np.flatnonzero((profile[:-1] <= level) & (profile[1:] > level))
        if len(indexes) != 1:
            raise VisionError("Ambiguous outer circle edge")
        j = indexes[0]
        crossings.append(distances[j] + (distances[j+1] - distances[j]) *
                         (level - profile[j]) / (profile[j+1] - profile[j]))
    return estimated + normals * np.array(crossings)[:, None]


@dataclass(frozen=True)
class Marker:
    identifier: int
    ellipse_center: Array
    boundary: Array
    bit_errors: int
    decode_margin: int
    orientation_deg: float | None = None
    is_mirrored: bool | None = None
    direction_margin_bits: int | None = None


@dataclass(frozen=True)
class DecodedCode:
    identifier: int
    bit_errors: int
    decode_margin: int
    orientation_deg: float
    is_mirrored: bool
    direction_margin_bits: int


def decode_ellipse(image: NDImage, boundary: Array) -> DecodedCode:
    image = image.astype(np.float32, copy=False)
    center, axes, angle = cv2.fitEllipse(boundary.astype(np.float32).reshape(-1, 1, 2))
    if min(axes) < 24:
        raise VisionError("Locating circle too small to decode")
    phi = np.deg2rad(angle)
    rotation = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
    theta = np.arange(720) * 2 * np.pi / 720
    unit = np.column_stack((np.cos(theta), np.sin(theta)))
    signals = []
    for radius in (0.66, 0.70, 0.74):
        positions = (unit * (np.array(axes) / 2) * radius) @ rotation.T + center
        signals.append(sample(image, positions))
    signal = np.mean(signals, axis=0)
    low, high = np.percentile(signal, [15, 85])
    if high - low < 90:
        raise VisionError("Insufficient code contrast")
    darkness = np.clip((high - signal) / (high - low), 0, 1)
    # Search all angular phases; never use the marker's rendered angle or ID.
    indexes = (np.arange(720)[:, None] + np.arange(16)[None, :] * 45) % 720
    probes = darkness[(indexes[:, :, None] + np.array([-12, -6, 0, 6, 12])) % 720]
    stable = np.all((probes.min(axis=2) > 0.7) | (probes.max(axis=2) < 0.3), axis=1)
    if not np.any(stable):
        raise VisionError("No angular phase has stable sector interiors")
    bits = probes[stable].mean(axis=2) > 0.5
    sampled = np.vstack((bits, bits[:, ::-1]))
    all_distances = np.count_nonzero(
        sampled[:, None, :] != codebook()[None, :, :], axis=2,
    )
    distances = all_distances.min(axis=0)
    order = np.argsort(distances)
    best, second = int(distances[order[0]]), int(distances[order[1]])
    if best > 1 or second - best < 2:
        raise VisionError(f"Ambiguous code: best={best}, next-ID={second}")
    selected_id = int(order[0])
    n_phases = len(bits)
    directional_errors = np.array([
        all_distances[:n_phases, selected_id].min(),
        all_distances[n_phases:, selected_id].min(),
    ])
    direction = int(np.argmin(directional_errors))
    direction_margin = int(abs(directional_errors[0] - directional_errors[1]))
    if direction_margin < 2:
        raise VisionError(f"Ambiguous mirror direction: margin={direction_margin} bits")
    # Refine the unknown sector-zero boundary using the whole photometric ring,
    # not an arbitrary accepted sample phase within the wide sector interior.
    accepted = np.flatnonzero(stable)
    phase_errors = all_distances[direction*n_phases:(direction+1)*n_phases, selected_id]
    phases = accepted[phase_errors == best]
    sign = 1 if direction == 0 else -1
    boundaries = phases - 22.5 if sign == 1 else phases + 697.5
    angles = np.arange(720)[None, :]
    sectors = (np.mod(sign * (angles - boundaries[:, None]), 720) / 45).astype(int)
    predicted = codebook()[selected_id, sectors]
    costs = np.mean((predicted - darkness[None, :])**2, axis=1)
    best_boundary = float(boundaries[int(np.argmin(costs))])
    reference_angle = best_boundary * 2 * np.pi / 720
    vector = rotation @ (np.array(axes) / 2 * [np.cos(reference_angle), np.sin(reference_angle)])
    # Zero is rightward; positive angles turn toward the top of the image.
    orientation = float(np.rad2deg(np.arctan2(-vector[1], vector[0])) % 360)
    # Normal front-face printing is counterclockwise in image-up coordinates;
    # increasing ellipse angle is clockwise in (u right, v down).
    return DecodedCode(
        selected_id + 1, best, second - best, orientation, direction == 0, direction_margin,
    )


def detect_markers(image: NDImage) -> tuple[list[Marker], list[str]]:
    if image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError("Decoder requires a uint8 grayscale image")
    _, binary = cv2.threshold(image, 120, 255, cv2.THRESH_BINARY_INV)
    contours, hierarchy = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    if hierarchy is None:
        raise VisionError("No circular marker candidates found")
    gray = image.astype(np.float32)
    markers, rejected = [], []
    for i, raw in enumerate(contours):
        if hierarchy[0, i, 3] != -1 or len(raw) < 30:
            continue
        area = cv2.contourArea(raw)
        if area < 150:
            continue
        ellipse = cv2.fitEllipse(raw)
        if min(ellipse[1]) < 20 or max(ellipse[1]) / min(ellipse[1]) > 4:
            rejected.append(f"Candidate {i}: invalid ellipse shape")
            continue
        if not 0.85 < area / (np.pi * np.prod(ellipse[1]) / 4) < 1.15:
            rejected.append(f"Candidate {i}: not a complete locating circle")
            continue
        try:
            boundary = subpixel_boundary(gray, raw.reshape(-1, 2))
            decoded = decode_ellipse(gray, boundary)
        except VisionError as error:
            rejected.append(f"Candidate {i}: {error}")
            continue
        if any(m.identifier == decoded.identifier for m in markers):
            raise VisionError(f"Duplicate decoded ID {decoded.identifier}")
        center = np.array(cv2.fitEllipse(boundary.astype(np.float32).reshape(-1, 1, 2))[0])
        markers.append(Marker(
            decoded.identifier, center, boundary, decoded.bit_errors, decoded.decode_margin,
            decoded.orientation_deg, decoded.is_mirrored, decoded.direction_margin_bits,
        ))
    if not markers:
        raise VisionError("No unambiguous markers decoded; " + "; ".join(rejected))
    return sorted(markers, key=lambda m: m.identifier), rejected


def frame_mirrored(markers: list[Marker]) -> bool:
    flags = {m.is_mirrored for m in markers}
    if not markers or None in flags:
        raise VisionError("Marker mirror state was not decoded")
    if len(flags) != 1:
        raise VisionError("Inconsistent mirror states: mixed printing or ambiguous detections")
    return bool(next(iter(flags)))


def verify_marker_handedness(markers: list[Marker], expected_mirrored: bool = False) -> bool:
    mirrored = frame_mirrored(markers)
    if mirrored != expected_mirrored:
        raise VisionError(
            f"Decoded mirror state {mirrored} differs from expected {expected_mirrored}; "
            "check printed face and camera stream transforms before applying lens calibration"
        )
    return mirrored


def draw_marker_orientation(image: NDImage, marker: Marker, length: float = 35) -> None:
    if marker.orientation_deg is None or marker.is_mirrored is None:
        raise ValueError("Cannot draw a marker without decoded orientation")
    theta = np.deg2rad(marker.orientation_deg)
    start = marker.ellipse_center
    end = start + length * np.array([np.cos(theta), -np.sin(theta)])
    color = (0, 100, 255) if marker.is_mirrored else (0, 180, 0)
    cv2.arrowedLine(image, tuple(np.rint(start).astype(int)), tuple(np.rint(end).astype(int)),
                    color, 2, tipLength=.25)


def decoding_metrics(markers: list[Marker], camera: Camera, fixture: Fixture) -> dict:
    """Evaluator only: verify IDs at their actual projected locations."""
    ids, points = standard_points(fixture)
    pixels = camera.project(points)
    visible = camera.visible(pixels)
    expected_ids, expected_pixels = ids[visible], pixels[visible]
    distance = np.linalg.norm(
        np.array([m.ellipse_center for m in markers])[:, None, :] - expected_pixels[None, :, :],
        axis=2,
    )
    observed_indexes, expected_indexes = linear_sum_assignment(distance)
    correct = sum(
        markers[i].identifier == expected_ids[j] and distance[i, j] < 5
        for i, j in zip(observed_indexes, expected_indexes)
    )
    return {"expected_count": len(expected_ids), "correct_count": int(correct),
            "wrong_id_count": len(markers) - int(correct)}


def image_plane_map(
    camera_model: Camera, markers: list[Marker], reference: dict[int, Array], diameter_mm: float,
) -> PlaneMap:
    if len(markers) < 4:
        raise VisionError(f"Need at least 4 decoded circles, got {len(markers)}")
    verify_marker_handedness(markers)
    if any(m.identifier not in reference for m in markers):
        raise VisionError("Decoded an ID absent from the surveyed fixture")
    ids = np.array([m.identifier for m in markers])
    centers = np.array([reference[int(i)][:2] for i in ids])
    origin = centers.mean(axis=0)
    scale = 400.0
    observed = undistort_pixels(camera_model, np.array([m.ellipse_center for m in markers]))
    source = (observed - camera_model.principal) / 1000
    initial = fit_homography(source, (centers - origin) / scale)
    initial /= initial[2, 2]
    boundaries = [undistort_pixels(camera_model, m.boundary) for m in markers]
    samples = np.vstack(boundaries)
    normalized = (samples - camera_model.principal) / 1000
    target_centers = np.repeat((centers - origin) / scale,
                               [len(m.boundary) for m in markers], axis=0)
    radius = diameter_mm / (2 * scale)

    def residual(parameters: Array) -> Array:
        matrix = np.append(parameters, 1).reshape(3, 3)
        recovered = transform_points(matrix, normalized)
        return (np.linalg.norm(recovered - target_centers, axis=1) - radius) * scale

    # Fit known physical circle boundaries, not biased projected ellipse centers.
    result = least_squares(residual, initial.ravel()[:8], max_nfev=100,
                           ftol=1e-10, xtol=1e-10, gtol=1e-10)
    if not result.success or np.sqrt(np.mean(result.fun**2)) > 0.15:
        raise VisionError(f"Circle geometry fit failed: {result.message}")
    from_pixel = np.array([[0.001, 0, -camera_model.principal[0] / 1000],
                           [0, 0.001, -camera_model.principal[1] / 1000], [0, 0, 1]])
    to_world = np.array([[scale, 0, origin[0]], [0, scale, origin[1]], [0, 0, 1]])
    matrix = to_world @ np.append(result.x, 1).reshape(3, 3) @ from_pixel
    inverse = np.linalg.inv(matrix)
    corrected_centers = transform_points(inverse, centers)
    # Express radial circle-fit residual as approximate image-normal distances.
    world_boundary = transform_points(matrix, samples)
    actual_centers = np.repeat(centers, [len(m.boundary) for m in markers], axis=0)
    delta = world_boundary - actual_centers
    on_circle = actual_centers + delta / np.linalg.norm(delta, axis=1, keepdims=True) * diameter_mm / 2
    predicted = transform_points(inverse, on_circle)
    rms = float(np.sqrt(np.mean(np.sum((predicted - samples)**2, axis=1))))
    if rms > 0.5 or not np.all(np.isfinite(corrected_centers)):
        raise VisionError(f"Circle reprojection RMS too large: {rms:.4f} px")
    return PlaneMap(camera_model, matrix, ids, rms)


def undistorted_image(image: NDImage, camera_model: Camera) -> NDImage:
    k = intrinsic(camera_model)
    map_x, map_y = cv2.initUndistortRectifyMap(
        k, distortion(camera_model), None, k,
        (camera_model.width, camera_model.height), cv2.CV_32FC1,
    )
    return cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=220)


def fit_line(points: Array) -> tuple[Array, float]:
    if len(points) < 30:
        raise VisionError("Insufficient workpiece edge support")
    center = points.mean(axis=0)
    _, _, vh = np.linalg.svd(points - center, full_matrices=False)
    normal = vh[-1]
    residual = np.abs((points - center) @ normal)
    if np.percentile(residual, 95) > 0.5:
        raise VisionError("Workpiece edge is not sufficiently straight")
    return normal, float(normal @ center)


@dataclass(frozen=True)
class WorkpieceDetection:
    corners: Array
    lines: tuple[tuple[Array, float], ...]
    support_counts: tuple[int, ...]


def detect_workpiece_features(image: NDImage, camera_model: Camera) -> WorkpieceDetection:
    corrected = undistorted_image(image, camera_model)
    _, mask = cv2.threshold(corrected, 135, 255, cv2.THRESH_BINARY_INV)
    # Undistortion fills the outside image with zeros: exclude the border.
    mask[:8] = 0
    mask[-8:] = 0
    mask[:, :8] = 0
    mask[:, -8:] = 0
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise VisionError("No workpiece silhouette found")
    contour = max(contours, key=cv2.contourArea).reshape(-1, 2)
    if cv2.contourArea(contour) < image.size * 0.05:
        raise VisionError("Workpiece silhouette too small")
    edges = [[], [], []]
    # Subpixel gray-level crossing on every 4th silhouette pixel; orientations
    # come from the image gradient, not from true corner coordinates.
    gx = cv2.Sobel(corrected, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(corrected, cv2.CV_32F, 0, 1, ksize=3)
    gray = corrected.astype(np.float32)
    for x, y in contour[::4]:
        if not (20 < x < image.shape[1]-20 and 20 < y < image.shape[0]-20):
            continue
        gradient = np.array([gx[y, x], gy[y, x]], dtype=float)
        norm = np.linalg.norm(gradient)
        if norm < 100:
            continue
        direction = gradient / norm
        offsets = np.linspace(-3, 3, 25)
        locations = np.array([x, y]) + offsets[:, None] * direction
        profile = sample(gray, locations)
        low, high = profile[:3].mean(), profile[-3:].mean()
        if high - low < 90:
            continue
        level = (low + high) / 2
        indexes = np.flatnonzero((profile[:-1] <= level) & (profile[1:] > level))
        if len(indexes) != 1:
            continue
        j = indexes[0]
        crossing = offsets[j] + (offsets[j+1] - offsets[j]) * (
            level - profile[j]) / (profile[j+1] - profile[j])
        point = np.array([x, y]) + crossing * direction
        if abs(direction[0]) > 0.95:
            edges[0].append(point)
        elif abs(direction[1]) > 0.95:
            edges[1 if direction[1] < 0 else 2].append(point)
    lines = [fit_line(np.array(points)) for points in edges]
    corners = []
    for horizontal in lines[1:]:
        matrix = np.vstack((lines[0][0], horizontal[0]))
        if abs(np.linalg.det(matrix)) < 0.5:
            raise VisionError("Workpiece boundaries do not form stable corners")
        corners.append(np.linalg.solve(matrix, [lines[0][1], horizontal[1]]))
    # Return bottom then top in world Y; image V points downward.
    return WorkpieceDetection(
        np.array(sorted(corners, key=lambda point: -point[1])),
        tuple(lines), tuple(len(points) for points in edges),
    )


def detect_workpiece(image: NDImage, camera_model: Camera) -> Array:
    return detect_workpiece_features(image, camera_model).corners


def measure(
    maps: tuple[PlaneMap, PlaneMap], detected: tuple[Array, Array],
) -> tuple[dict[str, float], Array]:
    world = np.vstack([transform_points(m.matrix, corners) for m, corners in zip(maps, detected)])
    return dimensions(world), world


def save_image(path: Path, image: NDImage) -> None:
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write image: {path}")


def image_trial(
    fixture: Fixture, seed: int, imaging: Imaging, artifact_dir: Path | None = None,
    cameras: tuple[Camera, Camera] | None = None,
    measurement_cameras: tuple[Camera, Camera] | None = None,
    correction_models: tuple[Camera, Camera] | None = None,
    workpiece_height_mm: float = 0,
    reference_scale: float = 1,
    workpiece_offset_mm: tuple[float, float] = (0, 0),
) -> dict:
    if not np.isfinite(workpiece_height_mm) or not np.isfinite(reference_scale) or reference_scale <= 0:
        raise ValueError("Finite workpiece height and positive reference scale required")
    if not np.all(np.isfinite(workpiece_offset_mm)):
        raise ValueError("Finite workpiece offset required")
    if cameras is None:
        cameras = default_cameras()
    if measurement_cameras is None:
        measurement_cameras = cameras
    if correction_models is None:
        correction_models = tuple(estimator_camera(camera, 1) for camera in cameras)
    ids, points = standard_points(fixture)
    reference = dict(zip(ids.tolist(), points * reference_scale))
    rng = np.random.default_rng(seed)
    marker_lists, maps, corners, diagnostics = [], [], [], []
    truth_points = workpiece_points(workpiece_height_mm)
    # Change object placement between exposures without changing camera geometry.
    angle = np.deg2rad(rng.uniform(-1, 1))
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    truth_points[:, :2] = (truth_points[:, :2] @ rotation.T
                          + rng.uniform(-10, 10, 2) + workpiece_offset_mm)
    for camera, measurement_camera, model in zip(cameras, measurement_cameras, correction_models):
        calibration_image = render_fixture(camera, fixture, rng, imaging, rotation_deg=seed * 7)
        if artifact_dir is not None:
            save_image(artifact_dir / f"calibration_{camera.name}.png", calibration_image)
        markers, rejected = detect_markers(calibration_image)
        verify_marker_handedness(markers)
        expected = set(ids[:6] if camera.name == "A" else ids[6:])
        decoded = {m.identifier for m in markers}
        metrics = decoding_metrics(markers, camera, fixture)
        if decoded != expected or metrics["correct_count"] != 6:
            raise VisionError(f"{camera.name}: decoded IDs {sorted(decoded)}, expected {sorted(expected)}; "
                              f"rejected: {rejected}")
        plane_map = image_plane_map(model, markers, reference, fixture.diameter_mm * reference_scale)
        workpiece_image = render_workpiece(measurement_camera, truth_points, rng, imaging)
        if artifact_dir is not None:
            save_image(artifact_dir / f"workpiece_{camera.name}.png", workpiece_image)
            save_image(artifact_dir / f"undistorted_workpiece_{camera.name}.png",
                       undistorted_image(workpiece_image, model))
        detected_features = detect_workpiece_features(workpiece_image, model)
        detected = detected_features.corners
        marker_lists.append(markers)
        maps.append(plane_map)
        corners.append(detected)
        diagnostics.append({
            "camera": camera.name, "decoded_ids": sorted(decoded),
            "circle_fit_rms_px": plane_map.reprojection_rms_px,
            "rejected_candidates": rejected,
            "bit_errors": {str(m.identifier): m.bit_errors for m in markers},
            "decode_margins": {str(m.identifier): m.decode_margin for m in markers},
            "marker_orientations": {
                str(m.identifier): {
                    "image_angle_deg": m.orientation_deg, "is_mirrored": m.is_mirrored,
                    "direction_margin_bits": m.direction_margin_bits,
                } for m in markers
            },
            "edge_support_counts": list(detected_features.support_counts),
            "undistorted_pixel_to_plane": plane_map.matrix.tolist(),
            "undistorted_projected_centers_px": {
                str(m.identifier): center.tolist()
                for m, center in zip(markers, transform_points(
                    np.linalg.inv(plane_map.matrix),
                    np.array([reference[m.identifier][:2] for m in markers]),
                ))
            },
        })
        if artifact_dir is not None:
            annotated = cv2.cvtColor(calibration_image, cv2.COLOR_GRAY2BGR)
            for m in markers:
                cv2.polylines(annotated, [np.rint(m.boundary).astype(np.int32)], True, (0, 180, 0), 1)
                cv2.putText(annotated, str(m.identifier), tuple(np.rint(m.ellipse_center).astype(int)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                draw_marker_orientation(annotated, m)
            save_image(artifact_dir / f"decoded_{camera.name}.png", annotated)
            annotated = cv2.cvtColor(undistorted_image(workpiece_image, model), cv2.COLOR_GRAY2BGR)
            for normal, offset in detected_features.lines:
                center = normal * offset
                direction = np.array([-normal[1], normal[0]])
                a, b = center - direction * 5000, center + direction * 5000
                cv2.line(annotated, tuple(np.rint(a).astype(int)), tuple(np.rint(b).astype(int)),
                         (0, 160, 0), 1)
            for corner in detected:
                cv2.drawMarker(annotated, tuple(np.rint(corner).astype(int)), (0, 0, 255),
                               cv2.MARKER_CROSS, 24, 2)
            save_image(artifact_dir / f"edges_{camera.name}.png", annotated)
    truth = dimensions(truth_points[:, :2])
    scenarios = []
    # Refit for every possible single-ID loss; do not use a truth-derived map.
    for missing in (None, *ids.tolist()):
        modified = []
        for model, markers, original in zip(correction_models, marker_lists, maps):
            if missing is None or missing not in original.ids:
                modified.append(original)
            else:
                modified.append(image_plane_map(
                    model, [m for m in markers if m.identifier != missing],
                    reference, fixture.diameter_mm * reference_scale,
                ))
        measured, world = measure(tuple(modified), tuple(corners))
        errors = {name: measured[name] - truth[name] for name in truth}
        scenarios.append({
            "missing_id": missing, "errors_mm": errors,
            "measured_dimensions": measured, "recovered_corners_mm": world.tolist(),
            "max_abs_error_mm": max(abs(value) for value in errors.values()),
            "max_corner_error_mm": float(np.linalg.norm(world - truth_points[:, :2], axis=1).max()),
        })
    return {
        "seed": seed, "codebook_version": CODEBOOK_VERSION,
        "diagnostics": diagnostics, "truth_dimensions": truth,
        "scenarios": scenarios,
        "max_abs_error_mm": max(s["max_abs_error_mm"] for s in scenarios),
    }


def panel_dimensions(fixture: Fixture, margin_mm: float = 10) -> dict:
    width = 800 * fixture.coverage_scale + fixture.diameter_mm + 2 * margin_mm
    height = 600 * fixture.coverage_scale + fixture.diameter_mm + 2 * margin_mm
    return {
        "panel_width_mm": width, "panel_height_mm": height,
        "panel_area_mm2": width * height, "edge_margin_mm": margin_mm,
        "overall_span_mm": 1500 + width,
        "note": "Two panels on a rigid bridge; span is not reduced to one panel width.",
    }


def decoding_stress(fixture: Fixture, trials: int, output: Path) -> list[dict]:
    rows = []
    for angle in (0, 15, 30, 45, 60):
        for blur, noise in ((0.8, 1.5), (1.5, 4.0)):
            for index in range(trials):
                image = render_fixture(
                    tilt_camera(angle), fixture, np.random.default_rng(50000 + index),
                    Imaging(blur, noise), rotation_deg=index * 41 + 13,
                )
                row = {
                    "tilt_deg": angle, "blur_px": blur, "noise_gray": noise,
                    "exposure": index, "expected_count": 6, "correct_count": 0,
                    "wrong_id_count": 0, "failure_reason": "",
                }
                try:
                    markers, rejected = detect_markers(image)
                    row.update(**decoding_metrics(markers, tilt_camera(angle), fixture),
                               failure_reason="; ".join(rejected))
                except VisionError as error:
                    row["failure_reason"] = str(error)
                rows.append(row)
                if index == 0 and blur == 1.5:
                    save_image(output / f"tilt_{angle}_blurred.png", image)
    return rows


def overview(output: Path, selected: Fixture, report: dict) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    panel = panel_dimensions(selected)
    ids, points = standard_points(selected)
    ax = axes[0]
    width, height = panel["panel_width_mm"], panel["panel_height_mm"]
    ax.add_patch(Rectangle((-width/2, -height/2), width, height,
                           fill=False, edgecolor="gray"))
    for identifier, point in zip(ids[:6], points[:6]):
        center = point[:2] - [-750, 0]
        ax.add_patch(plt.Circle(center, selected.diameter_mm / 2, fill=False, color="black"))
        ax.text(*center, str(identifier), ha="center", va="center")
    ax.set(xlim=(-width/2-10, width/2+10), ylim=(-height/2-10, height/2+10),
           xlabel="Panel local X (mm)", ylabel="Panel local Y (mm)",
           title=f"Each panel: {width:.0f} x {height:.0f} mm")
    ax.set_aspect("equal")
    ax = axes[1]
    candidate = next(r for r in report["candidate_results"] if r["status"] == "accepted")
    values = [
        report["baseline_image_trial"]["max_abs_error_mm"],
        max(t["max_abs_error_mm"] for t in candidate["search_trials"]),
        max(t["max_abs_error_mm"] for t in candidate["validation_trials"]),
    ]
    ax.bar(("Baseline\n1 exposure", "Compact\nsearch", "Compact\nheld-out"), values)
    ax.axhline(report["target_max_abs_error_mm"], color="red", linestyle="--", label="Target")
    ax.set(ylabel="Max absolute dimension error (mm)",
           title="Includes every single-ID omission")
    ax.legend()
    ax = axes[2]
    for blur in (0.8, 1.5):
        selected_rows = [r for r in report["decoding_stress"] if r["blur_px"] == blur]
        rates = [sum(r["correct_count"] for r in selected_rows if r["tilt_deg"] == a) /
                 sum(r["expected_count"] for r in selected_rows if r["tilt_deg"] == a)
                 for a in (0, 15, 30, 45, 60)]
        ax.plot((0, 15, 30, 45, 60), np.array(rates) * 100, "o-", label=f"blur={blur} px")
    ax.set(xlabel="Camera tilt (deg)", ylabel="Correct ID recall (%)",
           ylim=(-5, 105), title="Synthetic image decoding, not field performance")
    ax.legend()
    fig.suptitle("Image-driven compact fixture experiment (exact intrinsics and flat geometry)")
    fig.tight_layout()
    fig.savefig(output / "image_overview.png", dpi=160)
    plt.close(fig)


def candidate_fixtures() -> list[Fixture]:
    return sorted(
        [Fixture(6, scale, diameter) for scale in (0.25, 0.35, 0.5, 0.65, 1)
         for diameter in (40, 60, 80)],
        key=lambda f: panel_dimensions(f)["panel_area_mm2"],
    )


def export_fixture(output: Path, fixture: Fixture) -> None:
    (output / "codebook.json").write_text(json.dumps({
        "version": CODEBOOK_VERSION, "words": codebook().astype(int).tolist(),
        "bit_zero_boundary": "printed +X before the per-ID mounting rotation",
        "mounting_angle_deg": {str(i): i*17 % 360 for i in range(1,13)},
        "image_angle": "0=right, positive=toward image top; raw distorted image direction",
    }, indent=2), encoding="utf-8")
    ids, points = standard_points(fixture)
    write_csv(output / "fixture_coordinates.csv", [
        {"id": int(i), "x_mm": float(p[0]), "y_mm": float(p[1]),
         "z_mm": 0, "diameter_mm": fixture.diameter_mm}
        for i, p in zip(ids, points)
    ])
    panel = panel_dimensions(fixture)
    width, height = panel["panel_width_mm"], panel["panel_height_mm"]
    # One physical millimetre per SVG unit; two separate panel drawings.
    for side in range(2):
        parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}mm" height="{height}mm" '
            f'viewBox="0 0 {width} {height}">',
            f'<metadata>{CODEBOOK_VERSION}; experimental, not patent-cleared</metadata>',
            f'<rect width="{width}" height="{height}" fill="white" stroke="gray"/>',
        ]
        center_x = (-750, 750)[side]
        r = fixture.diameter_mm / 2
        for identifier, p in zip(ids[side*6:(side+1)*6], points[side*6:(side+1)*6]):
            x, y = p[0] - center_x + width / 2, height / 2 - p[1]
            angle = int(identifier) * 17
            parts.append(f'<g transform="translate({x},{y}) scale(1,-1) rotate({angle})">')
            parts.append(f'<circle r="{r*0.95}" fill="none" stroke="black" stroke-width="{r*0.1}"/>')
            parts.append(f'<circle r="{r*0.23}" fill="black"/>')
            for bit, value in enumerate(codebook()[int(identifier)-1]):
                if not value:
                    continue
                angles = np.linspace(bit * 2*np.pi/16, (bit+1) * 2*np.pi/16, 20)
                polygon = np.vstack((
                    np.column_stack((np.cos(angles), np.sin(angles))) * r * 0.8,
                    np.column_stack((np.cos(angles[::-1]), np.sin(angles[::-1]))) * r * 0.6,
                ))
                coordinates = " ".join(f"{a:.5f},{b:.5f}" for a, b in polygon)
                parts.append(f'<polygon points="{coordinates}" fill="black"/>')
            parts.append("</g>")
        parts.append("</svg>")
        (output / f"panel_{'AB'[side]}.svg").write_text("\n".join(parts), encoding="utf-8")


def run(
    output: Path, trials: int = 3, validation_trials: int = 5, target_mm: float = 0.3,
    imaging: Imaging = Imaging(), optimize: bool = True, fixture: Fixture = Fixture(6, 0.5, 60),
) -> None:
    if trials < 1 or validation_trials < 1 or not np.isfinite(target_mm) or target_mm <= 0:
        raise ValueError("Positive trial counts and finite positive target required")
    if fixture.markers_per_side != 6:
        raise ValueError("Image pipeline currently uses exactly six markers per side")
    output.mkdir(parents=True, exist_ok=True)
    candidates = candidate_fixtures() if optimize else [fixture]
    results = []
    selected = None
    for candidate in candidates:
        record = {"fixture": asdict(candidate), **panel_dimensions(candidate), "status": "evaluating",
                  "search_trials": [], "validation_trials": [], "failure_reason": ""}
        results.append(record)
        print(f"Evaluating {asdict(candidate)}", flush=True)
        try:
            for index in range(trials):
                result = image_trial(candidate, 100 + index, imaging)
                record["search_trials"].append(result)
            if max(r["max_abs_error_mm"] for r in record["search_trials"]) > target_mm:
                record["status"] = "rejected_search_error"
                continue
            for index in range(validation_trials):
                result = image_trial(candidate, 10000 + index, imaging)
                record["validation_trials"].append(result)
            if max(r["max_abs_error_mm"] for r in record["validation_trials"]) > target_mm:
                record["status"] = "rejected_validation_error"
                continue
            record["status"] = "accepted"
            selected = candidate
        except VisionError as error:
            record["status"] = "rejected_vision_failure"
            record["failure_reason"] = str(error)
        # Candidates are area-sorted: stop at the first independently validated one.
        if selected is not None:
            break
    report = {
        "mode": "image_driven", "target_max_abs_error_mm": target_mm,
        "codebook_version": CODEBOOK_VERSION,
        "acceptance": "Every dimension, every exposure, full and each single-ID loss <= target",
        "imaging": asdict(imaging), "candidate_results": results,
        "selected_fixture": asdict(selected) if selected else None,
        "selected_manufacturing": panel_dimensions(selected) if selected else None,
        "baseline_manufacturing": panel_dimensions(Fixture()),
        "codebook": codebook().astype(int).tolist(),
        "limitations": [
            "Experimental code, not compatible with an unspecified commercial marker or patent clearance.",
            "Synthetic grayscale exposures, not validation on real camera photographs.",
            "Exact supplied intrinsics, flat surveyed fixture, no height, drift or manufacturing error.",
            "Single-ID loss is omission after decoding, not partial occlusion or wrong-ID injection.",
            "Small finite grid and finite trials; no claim of global optimum or guaranteed device accuracy.",
        ],
    }
    if selected is not None:
        try:
            report["example"] = image_trial(selected, 20261030, imaging, output)
            if report["example"]["max_abs_error_mm"] > target_mm:
                raise VisionError("Illustrative exposure exceeds target")
            report["baseline_image_trial"] = image_trial(Fixture(), 10000, imaging)
            report["decoding_stress"] = decoding_stress(selected, trials, output)
        except VisionError as error:
            report["example_warning"] = f"Final image check failed: {error}; selection invalidated"
            report["selected_fixture"] = None
            report["selected_manufacturing"] = None
            selected = None
        if selected is not None:
            export_fixture(output, selected)
            write_csv(output / "decoding_stress.csv", report["decoding_stress"])
            overview(output, selected, report)
    (output / "image_report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8",
    )
    write_csv(output / "manufacturing_search.csv", [{
        **r["fixture"],
        **{k: r[k] for k in ("panel_width_mm", "panel_height_mm", "panel_area_mm2",
                             "overall_span_mm", "status", "failure_reason")},
        "search_max_error_mm": max((t["max_abs_error_mm"] for t in r["search_trials"]), default=None),
        "validation_max_error_mm": max((t["max_abs_error_mm"] for t in r["validation_trials"]), default=None),
    } for r in results])
    if selected is None:
        raise VisionError(f"No fixture met the complete image validation; see {output / 'image_report.json'}")
    print(f"Selected: {asdict(selected)}; {panel_dimensions(selected)}", flush=True)
    print(f"Report: {(output / 'image_report.json').resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("image_output"))
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--validation-trials", type=int, default=5)
    parser.add_argument("--target-mm", type=float, default=0.3)
    parser.add_argument("--blur-px", type=float, default=0.8)
    parser.add_argument("--noise-gray", type=float, default=1.5)
    parser.add_argument("--no-optimize", action="store_true")
    parser.add_argument("--coverage-scale", type=float, default=0.5)
    parser.add_argument("--marker-diameter", type=float, default=60)
    args = parser.parse_args()
    run(args.output, args.trials, args.validation_trials, args.target_mm,
        Imaging(args.blur_px, args.noise_gray), not args.no_optimize,
        Fixture(6, args.coverage_scale, args.marker_diameter))


if __name__ == "__main__":
    main()
