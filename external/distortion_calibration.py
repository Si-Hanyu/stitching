from __future__ import annotations

from dataclasses import dataclass
from collections import Counter
from typing import List, Optional, Sequence, Tuple
import math

import cv2
import numpy as np
from scipy.optimize import least_squares


MODE_RADIAL = "radial"
MODE_TANGENTIAL = "tangential"
MODE_RADIAL_TANGENTIAL = "radial+tangential"
MODE_RADIAL_TANGENTIAL_PERSPECTIVE = "radial+tangential+perspective"
MAX_TARGETS_PER_IMAGE = 9


def _normalize_distortion_mode(mode: str) -> str:
    normalized = mode.lower().strip().replace(" ", "")
    aliases = {
        MODE_RADIAL: MODE_RADIAL,
        MODE_TANGENTIAL: MODE_TANGENTIAL,
        MODE_RADIAL_TANGENTIAL: MODE_RADIAL_TANGENTIAL,
        MODE_RADIAL_TANGENTIAL_PERSPECTIVE: MODE_RADIAL_TANGENTIAL_PERSPECTIVE,
    }
    try:
        return aliases[normalized]
    except KeyError as exc:
        raise ValueError(
            "distortion_mode must be one of: radial, tangential, "
            "radial+tangential, radial+tangential+perspective"
        ) from exc


def _uses_perspective_rectification(mode: str) -> bool:
    return _normalize_distortion_mode(mode) == MODE_RADIAL_TANGENTIAL_PERSPECTIVE


@dataclass
class CalibrationPattern:
    pixel_points: np.ndarray  # shape: (N, 2), dtype float32
    grid_shape: Tuple[int, int]  # (rows, cols)
    point_ids: Optional[np.ndarray] = None  # shape: (N,), flattened grid indices


@dataclass
class CalibrationInput:
    patterns: List[CalibrationPattern]  # one per target observation; targets may share one image
    image_width: int
    image_height: int
    physical_grid_size_mm: Optional[float] = None
    distortion_mode: str = MODE_RADIAL  # radial / tangential / radial+tangential / radial+tangential+perspective


@dataclass
class CalibrationResult:
    distortion_coefficients: Tuple[float, ...]
    principal_point: Tuple[float, float]
    avg_reprojection_error_px: float
    max_reprojection_error_px: float
    status: str
    undistorted_image: np.ndarray
    pixel_per_mm: Optional[float] = None


@dataclass
class CalibrationDebugInfo:
    homography: np.ndarray  # normalized grid coordinates -> lens-undistorted reference-image pixels
    valid_pattern_indices: List[int]
    reference_pattern_index: int


def generate_normalized_world_points(grid_shape: Tuple[int, int]) -> np.ndarray:
    rows, cols = grid_shape
    yy, xx = np.meshgrid(np.arange(rows, dtype=np.float64), np.arange(cols, dtype=np.float64), indexing="ij")
    # Mandatory normalized spacing: 1.0 between adjacent points.
    return np.stack([xx.ravel(), yy.ravel()], axis=1)


def _is_pattern_valid(pattern: CalibrationPattern) -> bool:
    rows, cols = pattern.grid_shape
    pts = np.asarray(pattern.pixel_points)
    if pts.ndim != 2 or pts.shape[1] != 2:
        return False
    if pts.shape[0] < 4:
        return False
    if not np.isfinite(pts).all():
        return False
    expected_n = rows * cols
    if pattern.point_ids is None:
        if pts.shape[0] != expected_n:
            return False
    else:
        ids = np.asarray(pattern.point_ids).astype(np.int64)
        if ids.ndim != 1 or ids.shape[0] != pts.shape[0]:
            return False
        if np.any(ids < 0) or np.any(ids >= expected_n):
            return False
        if np.unique(ids).shape[0] != ids.shape[0]:
            return False
    return True


def _select_reference_index(patterns: List[CalibrationPattern]) -> int:
    metrics = []
    for idx, p in enumerate(patterns):
        pts = p.pixel_points.astype(np.float64)
        var_sum = float(np.var(pts[:, 0]) + np.var(pts[:, 1]))
        metrics.append((idx, pts.shape[0], var_sum))
    max_count = max(item[1] for item in metrics)
    candidates = [item for item in metrics if item[1] == max_count]
    # Use smallest distribution variance to break ties.
    best = min(candidates, key=lambda x: x[2])
    return best[0]


def _dlt_homography(world_pts: np.ndarray, pixel_pts: np.ndarray) -> np.ndarray:
    n = world_pts.shape[0]
    if n < 4:
        raise ValueError("At least 4 points are required for DLT homography estimation.")

    a = []
    for i in range(n):
        x, y = world_pts[i]
        u, v = pixel_pts[i]
        a.append([-x, -y, -1.0, 0.0, 0.0, 0.0, x * u, y * u, u])
        a.append([0.0, 0.0, 0.0, -x, -y, -1.0, x * v, y * v, v])
    a = np.asarray(a, dtype=np.float64)

    _, _, vt = np.linalg.svd(a)
    h = vt[-1].reshape(3, 3)
    if abs(h[2, 2]) < 1e-12:
        h = h / (np.linalg.norm(h) + 1e-12)
    else:
        h = h / h[2, 2]
    return h


def _apply_homography(h: np.ndarray, pts_xy: np.ndarray) -> np.ndarray:
    xy1 = np.hstack([pts_xy, np.ones((pts_xy.shape[0], 1), dtype=np.float64)])
    uvw = (h @ xy1.T).T
    return uvw[:, :2] / uvw[:, 2:3]


def _estimate_similarity_init(world_pts: np.ndarray, mapped_world_pts: np.ndarray) -> Tuple[float, float, float, float]:
    src = world_pts.astype(np.float64)
    dst = mapped_world_pts.astype(np.float64)

    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_c = src - src_mean
    dst_c = dst - dst_mean

    cov = src_c.T @ dst_c
    u, _, vt = np.linalg.svd(cov)
    r = vt.T @ u.T
    if np.linalg.det(r) < 0:
        vt[-1, :] *= -1
        r = vt.T @ u.T

    num = np.trace((src_c @ r.T).T @ dst_c)
    den = np.trace(src_c.T @ src_c) + 1e-12
    alpha_est = float(num / den)
    theta = float(np.arctan2(r[1, 0], r[0, 0]))

    # Spec requires alpha initialization to be fixed at 1.0.
    alpha0 = 1.0
    rr = np.array(
        [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]],
        dtype=np.float64,
    )
    t = dst_mean - alpha0 * (rr @ src_mean)
    return float(t[0]), float(t[1]), theta, alpha_est


def _affine_from_params(world_pts: np.ndarray, s: float, t: float, theta: float, alpha: float) -> np.ndarray:
    c = np.cos(theta)
    si = np.sin(theta)
    rot = np.array([[c, -si], [si, c]], dtype=np.float64)
    out = alpha * (world_pts @ rot.T)
    out[:, 0] += s
    out[:, 1] += t
    return out


def _apply_distortion(
    uv: np.ndarray,
    coeffs: np.ndarray,
    cx: float,
    cy: float,
    mode: str,
) -> np.ndarray:
    dx = uv[:, 0] - cx
    dy = uv[:, 1] - cy
    r2 = dx * dx + dy * dy

    if mode == MODE_RADIAL:
        k1, k2 = coeffs
        radial = 1.0 + k1 * r2 + k2 * r2 * r2
        xd = cx + dx * radial
        yd = cy + dy * radial
    elif mode == MODE_TANGENTIAL:
        p1, p2 = coeffs
        xd = uv[:, 0] + (2.0 * p1 * dx * dy + p2 * (r2 + 2.0 * dx * dx))
        yd = uv[:, 1] + (p1 * (r2 + 2.0 * dy * dy) + 2.0 * p2 * dx * dy)
    elif mode in (MODE_RADIAL_TANGENTIAL, MODE_RADIAL_TANGENTIAL_PERSPECTIVE):
        k1, k2, p1, p2 = coeffs
        radial = 1.0 + k1 * r2 + k2 * r2 * r2
        xr = dx * radial
        yr = dy * radial
        xt = 2.0 * p1 * dx * dy + p2 * (r2 + 2.0 * dx * dx)
        yt = p1 * (r2 + 2.0 * dy * dy) + 2.0 * p2 * dx * dy
        xd = cx + xr + xt
        yd = cy + yr + yt
    else:
        raise ValueError("Unsupported normalized distortion mode.")

    out = np.empty_like(uv)
    out[:, 0] = xd
    out[:, 1] = yd
    return out


def undistort_image_pixel_model(
    image_bgr: np.ndarray,
    distortion_coefficients: Sequence[float],
    principal_point: Tuple[float, float],
    distortion_mode: str,
) -> np.ndarray:
    """Undistort an image using this module's pixel-coordinate distortion model.

    The optimizer defines r² from pixel offsets (u-cx, v-cy), whereas
    cv2.undistort defines r² in normalized camera coordinates.  Therefore the
    optimized coefficients must be applied through this inverse sampling map,
    rather than passed directly to cv2.undistort.
    """
    if image_bgr is None or image_bgr.ndim not in (2, 3):
        raise ValueError("image_bgr must be a valid grayscale or BGR image.")
    mode = _normalize_distortion_mode(distortion_mode)
    coeffs = np.asarray(distortion_coefficients, dtype=np.float64).reshape(-1)
    if coeffs.size != _distortion_param_count(mode):
        raise ValueError("distortion coefficient count does not match distortion_mode.")

    height, width = image_bgr.shape[:2]
    xx, yy = np.meshgrid(
        np.arange(width, dtype=np.float64),
        np.arange(height, dtype=np.float64),
    )
    # Destination pixels are undistorted coordinates. Map each destination
    # position through the forward model to its sampling position in source.
    undistorted_uv = np.stack([xx.ravel(), yy.ravel()], axis=1)
    distorted_uv = _apply_distortion(
        undistorted_uv,
        coeffs,
        float(principal_point[0]),
        float(principal_point[1]),
        mode,
    )
    map_x = distorted_uv[:, 0].reshape(height, width).astype(np.float32)
    map_y = distorted_uv[:, 1].reshape(height, width).astype(np.float32)
    return cv2.remap(
        image_bgr,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def undistort_and_rectify_image_pixel_model(
    image_bgr: np.ndarray,
    distortion_coefficients: Sequence[float],
    principal_point: Tuple[float, float],
    homography: np.ndarray,
    distortion_mode: str = MODE_RADIAL_TANGENTIAL_PERSPECTIVE,
) -> np.ndarray:
    """Correct lens distortion, then rectify the reference-plane perspective with H^-1.

    ``homography`` maps normalized grid coordinates to lens-undistorted pixel
    coordinates.  Its inverse therefore maps corrected pixels back to the grid
    plane.  A pixel-per-grid scale and translation are added so the result is a
    practical, positive-size image instead of a normalized-coordinate image.
    """
    mode = _normalize_distortion_mode(distortion_mode)
    if not _uses_perspective_rectification(mode):
        raise ValueError("Perspective rectification requires radial+tangential+perspective mode.")

    h = np.asarray(homography, dtype=np.float64)
    if h.shape != (3, 3) or not np.isfinite(h).all():
        raise ValueError("homography must be a finite 3x3 matrix.")
    try:
        h_inv = np.linalg.inv(h)
    except np.linalg.LinAlgError as exc:
        raise ValueError("homography is singular and cannot be inverted.") from exc

    lens_corrected = undistort_image_pixel_model(
        image_bgr,
        distortion_coefficients,
        principal_point,
        mode,
    )
    height, width = lens_corrected.shape[:2]
    source_corners = np.array(
        [[[0.0, 0.0], [width - 1.0, 0.0], [width - 1.0, height - 1.0], [0.0, height - 1.0]]],
        dtype=np.float64,
    )
    grid_corners = cv2.perspectiveTransform(source_corners, h_inv)[0]
    if not np.isfinite(grid_corners).all():
        raise ValueError("homography inverse maps image corners to invalid coordinates.")

    pixel_per_grid = 0.5 * (float(np.linalg.norm(h[:2, 0])) + float(np.linalg.norm(h[:2, 1])))
    if not np.isfinite(pixel_per_grid) or pixel_per_grid < 1e-6:
        raise ValueError("homography does not provide a usable output scale.")
    min_xy = grid_corners.min(axis=0)
    max_xy = grid_corners.max(axis=0)
    out_width, out_height = np.ceil((max_xy - min_xy) * pixel_per_grid).astype(np.int64) + 1
    if out_width <= 0 or out_height <= 0 or out_width > 20000 or out_height > 20000:
        raise ValueError("perspective-corrected image size is invalid.")

    to_output = np.array(
        [[pixel_per_grid, 0.0, -pixel_per_grid * min_xy[0]], [0.0, pixel_per_grid, -pixel_per_grid * min_xy[1]], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    return cv2.warpPerspective(
        lens_corrected,
        to_output @ h_inv,
        (int(out_width), int(out_height)),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def _draw_pattern_points(
    image: np.ndarray,
    pixel_points: np.ndarray,
    grid_shape: Tuple[int, int],
    color: Tuple[int, int, int],
    point_ids: Optional[np.ndarray] = None,
) -> None:
    rows, cols = grid_shape
    n_full = rows * cols
    if point_ids is None and pixel_points.shape[0] == n_full:
        ids = np.arange(n_full, dtype=np.int32)
    elif point_ids is not None:
        ids = np.asarray(point_ids, dtype=np.int32)
    else:
        ids = np.arange(pixel_points.shape[0], dtype=np.int32)

    full = np.full((n_full, 2), np.nan, dtype=np.float64)
    m = min(pixel_points.shape[0], ids.shape[0])
    full[ids[:m]] = pixel_points[:m]
    pts = full.reshape(rows, cols, 2)

    if rows > 1:
        step_y = np.linalg.norm(pts[1:, :, :] - pts[:-1, :, :], axis=2)
    else:
        step_y = np.array([], dtype=np.float64)
    if cols > 1:
        step_x = np.linalg.norm(pts[:, 1:, :] - pts[:, :-1, :], axis=2)
    else:
        step_x = np.array([], dtype=np.float64)

    spacing_values = np.hstack([step_x.ravel(), step_y.ravel()])
    spacing_values = spacing_values[np.isfinite(spacing_values)]
    spacing = float(np.median(spacing_values)) if spacing_values.size > 0 else 12.0
    radius = max(3, int(round(spacing * 0.16)))
    line_thickness = max(1, int(round(radius * 0.5)))

    for r in range(rows):
        for c in range(cols - 1):
            if np.isfinite(pts[r, c]).all() and np.isfinite(pts[r, c + 1]).all():
                p0 = tuple(np.round(pts[r, c]).astype(int))
                p1 = tuple(np.round(pts[r, c + 1]).astype(int))
                cv2.line(image, p0, p1, color, line_thickness, cv2.LINE_AA)
    for c in range(cols):
        for r in range(rows - 1):
            if np.isfinite(pts[r, c]).all() and np.isfinite(pts[r + 1, c]).all():
                p0 = tuple(np.round(pts[r, c]).astype(int))
                p1 = tuple(np.round(pts[r + 1, c]).astype(int))
                cv2.line(image, p0, p1, color, line_thickness, cv2.LINE_AA)

    for pt in pixel_points:
        center = tuple(np.round(pt).astype(int))
        cv2.circle(image, center, radius + 1, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(image, center, radius, color, -1, cv2.LINE_AA)


def _canonicalize_grid_point_order(pts_xy: np.ndarray, grid_shape: Tuple[int, int]) -> np.ndarray:
    rows, cols = grid_shape
    grid = pts_xy.reshape(rows, cols, 2)

    candidates = [
        grid,
        np.flipud(grid),
        np.fliplr(grid),
        np.flipud(np.fliplr(grid)),
    ]

    def rank(cand: np.ndarray) -> Tuple[float, float, float]:
        p00 = cand[0, 0]
        p0c = cand[0, -1]
        pr0 = cand[-1, 0]
        # Hard anchor: index-0 should be the corner closest to image top-left.
        # Direction terms are only weak tie-breakers for near-degenerate views.
        return float(p00[0] + p00[1]), -float(abs(p0c[0] - p00[0])), -float(abs(pr0[1] - p00[1]))

    best = min(candidates, key=rank)
    return best.reshape(-1, 2).astype(np.float32)



def estimate_detection_quality_badness(image_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(grad_x, grad_y)
    grad_mean = float(np.mean(grad_mag))
    contrast = float(np.std(gray))

    blur_bad = np.clip((80.0 - lap_var) / 80.0, 0.0, 1.0)
    edge_bad = np.clip((20.0 - grad_mean) / 20.0, 0.0, 1.0)
    contrast_bad = np.clip((30.0 - contrast) / 30.0, 0.0, 1.0)
    badness = 0.5 * blur_bad + 0.3 * edge_bad + 0.2 * contrast_bad
    return float(np.clip(badness, 0.0, 1.0))


def _compute_neighbor_prediction(grid_pts: np.ndarray, r: int, c: int) -> Optional[np.ndarray]:
    rows, cols = grid_pts.shape[:2]
    preds = []
    if c > 0 and c < cols - 1:
        preds.append(0.5 * (grid_pts[r, c - 1] + grid_pts[r, c + 1]))
    if r > 0 and r < rows - 1:
        preds.append(0.5 * (grid_pts[r - 1, c] + grid_pts[r + 1, c]))
    if not preds:
        if c < cols - 2:
            preds.append(2.0 * grid_pts[r, c + 1] - grid_pts[r, c + 2])
        if c > 1:
            preds.append(2.0 * grid_pts[r, c - 1] - grid_pts[r, c - 2])
        if r < rows - 2:
            preds.append(2.0 * grid_pts[r + 1, c] - grid_pts[r + 2, c])
        if r > 1:
            preds.append(2.0 * grid_pts[r - 1, c] - grid_pts[r - 2, c])
    if not preds:
        return None
    return np.mean(np.asarray(preds, dtype=np.float64), axis=0)


def _refine_point_from_roi(gray: np.ndarray, predicted_xy: np.ndarray, roi_radius: int) -> Optional[np.ndarray]:
    h, w = gray.shape[:2]
    px = int(round(float(predicted_xy[0])))
    py = int(round(float(predicted_xy[1])))
    x0 = max(0, px - roi_radius)
    y0 = max(0, py - roi_radius)
    x1 = min(w, px + roi_radius + 1)
    y1 = min(h, py + roi_radius + 1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None

    roi = gray[y0:y1, x0:x1]
    roi_blur = cv2.GaussianBlur(roi, (5, 5), 0)
    candidates: List[np.ndarray] = []
    for invert in (False, True):
        src = cv2.bitwise_not(roi_blur) if invert else roi_blur
        _, bw = cv2.threshold(src, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(bw, connectivity=8)
        for i in range(1, num_labels):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < 6 or area > (roi.shape[0] * roi.shape[1]) // 3:
                continue
            cc = centroids[i]
            candidates.append(np.array([float(cc[0] + x0), float(cc[1] + y0)], dtype=np.float64))
    if not candidates:
        return None

    pred = np.asarray(predicted_xy, dtype=np.float64)
    dists = [float(np.linalg.norm(c - pred)) for c in candidates]
    best = int(np.argmin(dists))
    if dists[best] > float(roi_radius):
        return None
    return candidates[best]


def _repair_and_filter_grid_points(
    image_bgr: np.ndarray,
    pts_xy: np.ndarray,
    grid_shape: Tuple[int, int],
    max_bad_ratio: float = 0.05,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], str]:
    rows, cols = grid_shape
    n = rows * cols
    if pts_xy.shape[0] != n:
        return None, None, "detected points are not a complete grid"

    grid = pts_xy.astype(np.float64).reshape(rows, cols, 2)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    neighbor_dists = []
    for r in range(rows):
        for c in range(cols - 1):
            neighbor_dists.append(float(np.linalg.norm(grid[r, c + 1] - grid[r, c])))
    for c in range(cols):
        for r in range(rows - 1):
            neighbor_dists.append(float(np.linalg.norm(grid[r + 1, c] - grid[r, c])))
    spacing = float(np.median(np.asarray(neighbor_dists, dtype=np.float64))) if neighbor_dists else 15.0

    def compute_residuals(arr: np.ndarray) -> np.ndarray:
        out = np.zeros((rows, cols), dtype=np.float64)
        for rr in range(rows):
            for cc in range(cols):
                pred = _compute_neighbor_prediction(arr, rr, cc)
                if pred is None:
                    out[rr, cc] = 0.0
                else:
                    out[rr, cc] = float(np.linalg.norm(arr[rr, cc] - pred))
        return out.reshape(-1)

    res = compute_residuals(grid)
    med = float(np.median(res))
    mad = float(np.median(np.abs(res - med))) + 1e-6
    thr = max(med + 4.5 * mad, max(2.5, 0.18 * spacing))
    bad = np.where(res > thr)[0].astype(np.int32)
    if bad.size == 0:
        ids = np.arange(n, dtype=np.int32)
        return grid.reshape(-1, 2).astype(np.float32), ids, ""

    for flat_idx in bad.tolist():
        rr = int(flat_idx // cols)
        cc = int(flat_idx % cols)
        pred = _compute_neighbor_prediction(grid, rr, cc)
        if pred is None:
            continue
        roi_radius = max(10, int(round(0.7 * spacing)))
        refined = _refine_point_from_roi(gray, pred, roi_radius)
        if refined is not None:
            grid[rr, cc] = refined

    res2 = compute_residuals(grid)
    med2 = float(np.median(res2))
    mad2 = float(np.median(np.abs(res2 - med2))) + 1e-6
    thr2 = max(med2 + 4.5 * mad2, max(2.5, 0.18 * spacing))
    bad2 = np.where(res2 > thr2)[0].astype(np.int32)
    if bad2.size == 0:
        ids = np.arange(n, dtype=np.int32)
        return grid.reshape(-1, 2).astype(np.float32), ids, ""

    if np.any(bad2 == 0):
        return None, None, "zero-point is unstable after re-detection"

    ratio = float(bad2.size) / float(n)
    if ratio > max_bad_ratio:
        return None, None, f"bad-point ratio too high ({bad2.size}/{n})"

    keep = np.ones((n,), dtype=bool)
    keep[bad2] = False
    kept_ids = np.where(keep)[0].astype(np.int32)
    kept_pts = grid.reshape(-1, 2)[keep]
    if kept_pts.shape[0] < 4:
        return None, None, "too few points after bad-point removal"
    return kept_pts.astype(np.float32), kept_ids, f"removed {bad2.size} bad point(s)"


def _detect_circles_with_top_left_retry(
    gray: np.ndarray,
    board_size: Tuple[int, int],
    detector: cv2.SimpleBlobDetector,
    flags: int,
) -> Optional[np.ndarray]:
    found, centers = cv2.findCirclesGrid(gray, board_size, flags=flags, blobDetector=detector)
    if found and centers is not None:
        return centers.reshape(-1, 2).astype(np.float32)

    h, w = gray.shape[:2]
    x1 = max(16, int(round(w * 0.55)))
    y1 = max(16, int(round(h * 0.55)))
    enhanced = gray.copy()
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced[:y1, :x1] = clahe.apply(enhanced[:y1, :x1])
    found2, centers2 = cv2.findCirclesGrid(enhanced, board_size, flags=flags, blobDetector=detector)
    if found2 and centers2 is not None:
        return centers2.reshape(-1, 2).astype(np.float32)
    return None


def _distortion_param_count(mode: str) -> int:
    mode = _normalize_distortion_mode(mode)
    if mode in (MODE_RADIAL, MODE_TANGENTIAL):
        return 2
    if mode in (MODE_RADIAL_TANGENTIAL, MODE_RADIAL_TANGENTIAL_PERSPECTIVE):
        return 4
    raise ValueError("Unsupported normalized distortion mode.")


def _pack_h(h: np.ndarray) -> np.ndarray:
    return np.array([h[0, 0], h[0, 1], h[0, 2], h[1, 0], h[1, 1], h[1, 2], h[2, 0], h[2, 1]], dtype=np.float64)


def _unpack_h(vec8: np.ndarray) -> np.ndarray:
    return np.array(
        [[vec8[0], vec8[1], vec8[2]], [vec8[3], vec8[4], vec8[5]], [vec8[6], vec8[7], 1.0]],
        dtype=np.float64,
    )


def _calibrate_distortion_with_debug(
    input_data: CalibrationInput,
    generate_undistorted_preview: bool = True,
) -> Tuple[CalibrationResult, CalibrationDebugInfo]:
    mode = _normalize_distortion_mode(input_data.distortion_mode)
    n_dist = _distortion_param_count(mode)

    valid_pairs = [(idx, p) for idx, p in enumerate(input_data.patterns) if _is_pattern_valid(p)]
    valid_indices = [idx for idx, _ in valid_pairs]
    valid_patterns = [p for _, p in valid_pairs]
    if len(valid_patterns) < 3:
        raise ValueError("At least 3 valid target observations are required for calibration.")

    world_list = [generate_normalized_world_points(p.grid_shape) for p in valid_patterns]
    world_obs_list = []
    for p, full_world in zip(valid_patterns, world_list):
        if p.point_ids is None:
            world_obs_list.append(full_world)
        else:
            world_obs_list.append(full_world[np.asarray(p.point_ids, dtype=np.int64)])

    ref_idx = _select_reference_index(valid_patterns)
    ref_pattern = valid_patterns[ref_idx]
    ref_world = world_obs_list[ref_idx]
    ref_pix = ref_pattern.pixel_points.astype(np.float64)

    # Initial homography from reference image ignoring distortion.
    h0 = _dlt_homography(ref_world, ref_pix)
    h0_inv = np.linalg.inv(h0)

    per_image_init = []
    for i, p in enumerate(valid_patterns):
        if i == ref_idx:
            per_image_init.append((0.0, 0.0, 0.0, 1.0))
            continue
        pix_i = p.pixel_points.astype(np.float64)
        world_i = world_obs_list[i]
        mapped = _apply_homography(h0_inv, pix_i)
        s, t, theta, _ = _estimate_similarity_init(world_i, mapped)
        per_image_init.append((s, t, theta, 1.0))

    cx0 = float(input_data.image_width) * 0.5
    cy0 = float(input_data.image_height) * 0.5
    dist0 = np.zeros((n_dist,), dtype=np.float64)

    # Parameters: [H(8), distortion(2/4), cx, cy, (S,T,theta,alpha) * M targets]
    x0 = [_pack_h(h0), dist0, np.array([cx0, cy0], dtype=np.float64)]
    x0.extend(np.asarray(params, dtype=np.float64) for params in per_image_init)
    x0 = np.hstack(x0)

    n_images = len(valid_patterns)

    def residuals(params: np.ndarray) -> np.ndarray:
        h = _unpack_h(params[:8])
        dist_coeffs = params[8:8 + n_dist]
        cx, cy = params[8 + n_dist:10 + n_dist]
        off = 10 + n_dist
        all_res = []
        for img_idx in range(n_images):
            s, t, theta, alpha = params[off:off + 4]
            off += 4
            world = world_obs_list[img_idx]
            obs = valid_patterns[img_idx].pixel_points.astype(np.float64)

            world_aff = _affine_from_params(world, s, t, theta, alpha)
            uv_und = _apply_homography(h, world_aff)
            uv_dis = _apply_distortion(uv_und, dist_coeffs, cx, cy, mode)
            all_res.append((uv_dis - obs).ravel())
        return np.concatenate(all_res)

    opt = least_squares(residuals, x0, method="lm", max_nfev=2000)
    x_opt = opt.x

    h_opt = _unpack_h(x_opt[:8])
    dist_opt = x_opt[8:8 + n_dist].astype(np.float64)
    cx_opt, cy_opt = [float(v) for v in x_opt[8 + n_dist:10 + n_dist]]

    res_vec = residuals(x_opt).reshape(-1, 2)
    point_errors = np.linalg.norm(res_vec, axis=1)
    avg_err = float(np.mean(point_errors))
    max_err = float(np.max(point_errors))
    status = "Success" if (avg_err < 0.5 and max_err < 2.0) else "Failed"

    # Build a high-contrast visual reference image so small-board points are still visible.
    ref_vis = np.full((input_data.image_height, input_data.image_width, 3), 28, dtype=np.uint8)
    _draw_pattern_points(ref_vis, ref_pix, ref_pattern.grid_shape, (0, 255, 255), ref_pattern.point_ids)

    out_dist_coeffs = tuple(float(v) for v in dist_opt)

    if generate_undistorted_preview:
        if _uses_perspective_rectification(mode):
            undistorted = undistort_and_rectify_image_pixel_model(
                ref_vis,
                out_dist_coeffs,
                (cx_opt, cy_opt),
                h_opt,
                mode,
            )
        else:
            undistorted = undistort_image_pixel_model(
                ref_vis,
                out_dist_coeffs,
                (cx_opt, cy_opt),
                mode,
            )
    else:
        # Callers that do not need a remapped preview avoid a full-resolution
        # allocation and receive the visual reference image directly.
        undistorted = ref_vis

    pixel_per_mm = None
    if input_data.physical_grid_size_mm is not None and input_data.physical_grid_size_mm > 0:
        px_per_grid = 0.5 * (float(np.linalg.norm(h_opt[:2, 0])) + float(np.linalg.norm(h_opt[:2, 1])))
        pixel_per_mm = px_per_grid / float(input_data.physical_grid_size_mm)

    result = CalibrationResult(
        distortion_coefficients=out_dist_coeffs,
        principal_point=(cx_opt, cy_opt),
        avg_reprojection_error_px=avg_err,
        max_reprojection_error_px=max_err,
        status=status,
        undistorted_image=undistorted,
        pixel_per_mm=pixel_per_mm,
    )

    debug_info = CalibrationDebugInfo(
        homography=h_opt.copy(),
        valid_pattern_indices=valid_indices,
        reference_pattern_index=valid_indices[ref_idx],
    )
    return result, debug_info


def calibrate_distortion(input_data: CalibrationInput) -> CalibrationResult:
    result, _ = _calibrate_distortion_with_debug(input_data)
    return result


def calibrate_distortion_with_debug(input_data: CalibrationInput) -> Tuple[CalibrationResult, CalibrationDebugInfo]:
    return _calibrate_distortion_with_debug(input_data)


def _resolve_blob_cfg(img_area: float, blob_cfg: Optional[dict]) -> Tuple[float, float, float]:
    cfg = blob_cfg or {}
    min_area_abs = float(cfg.get("min_area_abs", 24.0))
    min_area_ratio = float(cfg.get("min_area_ratio", 0.00003))
    max_area_abs = float(cfg.get("max_area_abs", 200.0))
    max_area_ratio = float(cfg.get("max_area_ratio", 0.02))
    min_circularity = float(cfg.get("min_circularity", 0.70))

    min_area = max(min_area_abs, img_area * min_area_ratio)
    max_area = max(max_area_abs, img_area * max_area_ratio)
    min_circularity = float(np.clip(min_circularity, 0.0, 1.0))
    if max_area < min_area:
        max_area = min_area
    return float(min_area), float(max_area), min_circularity


def detect_pattern_points(
    image_bgr: np.ndarray,
    grid_shape: Tuple[int, int],
    pattern_type: str,
    robust: bool = True,
    blob_cfg: Optional[dict] = None,
) -> Optional[np.ndarray]:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    rows, cols = grid_shape
    board_size = (cols, rows)
    ptype = pattern_type.lower().strip()

    if ptype == "chessboard":
        found, corners = cv2.findChessboardCornersSB(gray, board_size)
        if robust and (not found or corners is None):
            flags = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
            found, corners = cv2.findChessboardCorners(gray, board_size, flags)
            if found and corners is not None:
                term = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-3)
                corners = cv2.cornerSubPix(gray, corners, (7, 7), (-1, -1), term)
        if not found or corners is None:
            return None
        pts = corners.reshape(-1, 2).astype(np.float32)
        return _canonicalize_grid_point_order(pts, grid_shape)

    if ptype == "circles":
        # Two-level strategy: fast path for bulk detection, robust path for fallback only.
        gray_med = cv2.medianBlur(gray, 5)
        h, w = gray_med.shape[:2]
        img_area = float(h * w)
        min_area, max_area, min_circularity = _resolve_blob_cfg(img_area, blob_cfg)

        detectors = []
        for blob_color in (0, 255):
            p = cv2.SimpleBlobDetector_Params()
            p.filterByArea = True
            p.minArea = min_area
            p.maxArea = max_area
            p.filterByCircularity = True
            p.minCircularity = min_circularity
            p.filterByConvexity = False
            p.filterByInertia = False
            p.filterByColor = True
            p.blobColor = blob_color
            detectors.append(cv2.SimpleBlobDetector_create(p))

        if robust:
            preps = [gray_med, cv2.equalizeHist(gray_med), cv2.bitwise_not(gray_med)]
            flag_candidates = [
                cv2.CALIB_CB_SYMMETRIC_GRID + cv2.CALIB_CB_CLUSTERING,
                cv2.CALIB_CB_ASYMMETRIC_GRID + cv2.CALIB_CB_CLUSTERING,
                cv2.CALIB_CB_SYMMETRIC_GRID,
                cv2.CALIB_CB_ASYMMETRIC_GRID,
            ]
        else:
            preps = [gray_med]
            flag_candidates = [
                cv2.CALIB_CB_SYMMETRIC_GRID + cv2.CALIB_CB_CLUSTERING,
                cv2.CALIB_CB_ASYMMETRIC_GRID + cv2.CALIB_CB_CLUSTERING,
            ]
        for prep in preps:
            for detector in detectors:
                for flags in flag_candidates:
                    pts = _detect_circles_with_top_left_retry(prep, board_size, detector, flags)
                    if pts is not None:
                        return _canonicalize_grid_point_order(pts, grid_shape)
        return None

    raise ValueError("pattern_type must be one of: chessboard, circles")


def _candidate_grid_shapes(pattern_type: str) -> List[Tuple[int, int]]:
    ptype = pattern_type.lower().strip()
    # Common practical ranges; try practical layouts first to avoid slow exhaustive scans.
    if ptype == "chessboard":
        rows_range = range(3, 13)
        cols_range = range(4, 16)
        shapes = [(r, c) for r in rows_range for c in cols_range]
        # Favor medium sizes first for speed/stability.
        shapes.sort(key=lambda x: (abs((x[0] * x[1]) - 54), abs(x[0] - x[1])))
        return shapes
    elif ptype == "circles":
        # Frequently used circle board layouts (symmetric/asymmetric), tried first.
        seed_shapes = [
            (4, 11), (11, 4), (5, 11), (11, 5),
            (4, 9), (9, 4), (5, 9), (9, 5),
            (6, 8), (8, 6), (7, 7), (6, 7), (7, 6),
            (4, 7), (7, 4), (5, 7), (7, 5),
            (4, 6), (6, 4), (5, 6), (6, 5),
        ]
        rows_range = range(3, 12)
        cols_range = range(3, 15)
        all_shapes = [(r, c) for r in rows_range for c in cols_range]
        tail = [s for s in all_shapes if s not in seed_shapes]
        # Keep tail deterministic, but deprioritize huge candidates.
        tail.sort(key=lambda x: (x[0] * x[1], abs(x[0] - x[1])))
        return seed_shapes + tail
    else:
        raise ValueError("pattern_type must be one of: chessboard, circles")


def _factor_grid_shapes(expected_point_count: int, pattern_type: str) -> List[Tuple[int, int]]:
    if expected_point_count <= 0:
        return []
    ptype = pattern_type.lower().strip()
    pairs: List[Tuple[int, int]] = []
    root = int(math.sqrt(expected_point_count))
    for r in range(2, root + 1):
        if expected_point_count % r != 0:
            continue
        c = expected_point_count // r
        pairs.append((r, c))
        if r != c:
            pairs.append((c, r))

    if ptype == "chessboard":
        pairs = [p for p in pairs if p[0] >= 3 and p[1] >= 4]
    elif ptype == "circles":
        pairs = [p for p in pairs if p[0] >= 3 and p[1] >= 3]
    else:
        raise ValueError("pattern_type must be one of: chessboard, circles")

    pairs.sort(key=lambda x: (abs(x[0] - x[1]), -(x[0] * x[1])))
    return pairs


def detect_pattern_points_auto(
    image_bgr: np.ndarray,
    pattern_type: str,
    grid_shape: Optional[Tuple[int, int]] = None,
    preferred_shape: Optional[Tuple[int, int]] = None,
    expected_point_count: Optional[int] = None,
    max_candidates: int = 12,
    enable_fallback: bool = True,
    blob_cfg: Optional[dict] = None,
) -> Tuple[Optional[np.ndarray], Optional[Tuple[int, int]], Optional[np.ndarray], str]:
    if grid_shape is not None:
        pts = detect_pattern_points(image_bgr, grid_shape, pattern_type, robust=enable_fallback, blob_cfg=blob_cfg)
        if pts is None:
            return None, None, None, f"pattern not found with grid={grid_shape[0]}x{grid_shape[1]}"
        repaired_pts, point_ids, repair_reason = _repair_and_filter_grid_points(image_bgr, pts, grid_shape)
        if repaired_pts is None or point_ids is None:
            return None, None, None, repair_reason
        return repaired_pts, grid_shape, point_ids, repair_reason

    if expected_point_count is not None and expected_point_count > 0:
        candidates = _factor_grid_shapes(expected_point_count, pattern_type)
        if not candidates:
            return None, None, None, f"no valid grid factorization for expected points={expected_point_count}"
    else:
        candidates = _candidate_grid_shapes(pattern_type)
    if preferred_shape is not None:
        ordered = [preferred_shape]
        swapped = (preferred_shape[1], preferred_shape[0])
        if swapped != preferred_shape:
            ordered.append(swapped)
        ordered.extend([c for c in candidates if c not in ordered])
        candidates = ordered

    tried = 0
    for candidate in candidates:
        if tried >= max_candidates:
            break
        pts = detect_pattern_points(image_bgr, candidate, pattern_type, robust=enable_fallback, blob_cfg=blob_cfg)
        tried += 1
        if pts is not None:
            repaired_pts, point_ids, repair_reason = _repair_and_filter_grid_points(image_bgr, pts, candidate)
            if repaired_pts is not None and point_ids is not None:
                return repaired_pts, candidate, point_ids, repair_reason
    suffix = ""
    if expected_point_count is not None and expected_point_count > 0:
        suffix = f", expected points={expected_point_count}"
    return None, None, None, f"pattern not found in auto grid search (tried {tried}{suffix})"


def detect_multiple_patterns_auto(
    image_bgr: np.ndarray,
    pattern_type: str,
    grid_shape: Optional[Tuple[int, int]] = None,
    preferred_shape: Optional[Tuple[int, int]] = None,
    expected_point_count: Optional[int] = None,
    max_targets: int = MAX_TARGETS_PER_IMAGE,
    max_candidates: int = 12,
    enable_fallback: bool = True,
    blob_cfg: Optional[dict] = None,
) -> Tuple[List[CalibrationPattern], str]:
    """Detect separate grids in one image; return points in full-image coordinates."""
    if image_bgr is None or image_bgr.ndim != 3 or image_bgr.size == 0:
        raise ValueError("image_bgr must be a nonempty BGR image.")
    if not 1 <= max_targets <= MAX_TARGETS_PER_IMAGE:
        raise ValueError(f"max_targets must be between 1 and {MAX_TARGETS_PER_IMAGE}.")

    height, width = image_bgr.shape[:2]
    working = image_bgr.copy()
    results: List[CalibrationPattern] = []
    failure_reason = ""
    shape_hint = grid_shape or preferred_shape
    window_w = max(1, int(round(width * 0.7)))
    window_h = max(1, int(round(height * 0.7)))
    xs = sorted({0, (width - window_w) // 2, width - window_w})
    ys = sorted({0, (height - window_h) // 2, height - window_h})

    def find_in(image: np.ndarray, x: int, y: int) -> Tuple[Optional[CalibrationPattern], str]:
        pts, shape, ids, reason = detect_pattern_points_auto(
            image, pattern_type, grid_shape, preferred_shape=shape_hint,
            expected_point_count=expected_point_count, max_candidates=max_candidates,
            enable_fallback=enable_fallback, blob_cfg=blob_cfg,
        )
        if pts is None or shape is None or ids is None:
            return None, reason
        pts = pts + np.array([x, y], dtype=np.float32)
        return CalibrationPattern(pts, shape, ids), reason

    def acceptable(candidate: CalibrationPattern) -> bool:
        pts = candidate.pixel_points.astype(np.float64)
        if any(np.mean(np.min(np.linalg.norm(pts[:, None, :] - old.pixel_points[None, :, :], axis=2), axis=1) < 5.0) > 0.1
               for old in results):
            return False
        rows, cols = candidate.grid_shape
        full = np.full((rows * cols, 2), np.nan, dtype=np.float64)
        ids = np.arange(pts.shape[0]) if candidate.point_ids is None else candidate.point_ids
        full[ids] = pts
        grid = full.reshape(rows, cols, 2)
        edges = np.concatenate([
            np.linalg.norm(grid[:, 1:] - grid[:, :-1], axis=2).ravel(),
            np.linalg.norm(grid[1:] - grid[:-1], axis=2).ravel(),
        ])
        edges = edges[np.isfinite(edges)]
        return bool(edges.size >= 4 and np.min(edges) > 0 and
                    np.max(edges) < 2.5 * np.median(edges))

    while len(results) < max_targets:
        candidate, reason = find_in(working, 0, 0)
        failure_reason = reason
        if candidate is None or not acceptable(candidate):
            candidate = None
            for y in ys:
                for x in xs:
                    trial, reason = find_in(working[y:y + window_h, x:x + window_w], x, y)
                    if trial is not None and acceptable(trial):
                        candidate = trial
                        break
                if candidate is not None:
                    break
        if candidate is None:
            break

        pts = candidate.pixel_points.astype(np.float64)
        results.append(candidate)
        if grid_shape is None:
            shape_hint = candidate.grid_shape

        nearest = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
        np.fill_diagonal(nearest, np.inf)
        spacing = float(np.median(np.min(nearest, axis=1)))
        margin = max(3, int(round(0.4 * spacing)))
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillConvexPoly(mask, cv2.convexHull(np.round(pts).astype(np.int32)), 255)
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1, 2 * margin + 1)))
        background = np.median(working.reshape(-1, 3), axis=0).astype(np.uint8)
        working[mask != 0] = background

    return results, ("" if results else failure_reason)


def load_real_patterns_from_images(
    image_paths: Sequence[str],
    grid_shape: Optional[Tuple[int, int]],
    pattern_type: str,
    distortion_mode: str,
    physical_grid_size_mm: Optional[float] = None,
    max_images: int = 16,
    blob_cfg: Optional[dict] = None,
    multiple_targets: bool = False,
    expected_point_count: Optional[int] = None,
) -> Tuple[CalibrationInput, List[np.ndarray], List[str], List[Tuple[str, str]]]:
    if len(image_paths) == 0:
        raise ValueError("No images selected.")

    selected_paths = list(image_paths)[:max_images]
    loaded_images: List[np.ndarray] = []
    patterns: List[CalibrationPattern] = []
    used_paths: List[str] = []
    skipped_paths: List[Tuple[str, str]] = []
    detected_shapes: List[Tuple[int, int]] = []
    target_image_indices: List[int] = []
    image_width: Optional[int] = None
    image_height: Optional[int] = None

    for path in selected_paths:
        image = cv2.imread(path, cv2.IMREAD_COLOR)
        if image is None:
            skipped_paths.append((path, "image read failed"))
            continue

        h, w = image.shape[:2]
        if image_width is None:
            image_width, image_height = w, h
        elif w != image_width or h != image_height:
            skipped_paths.append((path, "image resolution mismatch"))
            continue

        if multiple_targets:
            image_patterns, reason = detect_multiple_patterns_auto(
                image, pattern_type, grid_shape,
                expected_point_count=expected_point_count, blob_cfg=blob_cfg,
            )
        else:
            pts, detected_shape, point_ids, reason = detect_pattern_points_auto(
                image, pattern_type, grid_shape,
                expected_point_count=expected_point_count, blob_cfg=blob_cfg,
            )
            image_patterns = ([CalibrationPattern(pts, detected_shape, point_ids)]
                              if pts is not None and detected_shape is not None and point_ids is not None else [])
        if not image_patterns:
            skipped_paths.append((path, reason))
            continue

        target_image_indices.extend([len(loaded_images)] * len(image_patterns))
        loaded_images.append(image)
        patterns.extend(image_patterns)
        used_paths.append(path)
        detected_shapes.extend(p.grid_shape for p in image_patterns)

    # In auto-grid mode, keep the dominant detected grid to avoid mixing false positives.
    if grid_shape is None and detected_shapes:
        dominant_shape, _ = Counter(detected_shapes).most_common(1)[0]
        filt_images: List[np.ndarray] = []
        filt_patterns: List[CalibrationPattern] = []
        filt_paths: List[str] = []
        for img_idx, (img, upath) in enumerate(zip(loaded_images, used_paths)):
            image_patterns = [pat for pat, index in zip(patterns, target_image_indices)
                              if index == img_idx and pat.grid_shape == dominant_shape]
            if image_patterns:
                filt_images.append(img)
                filt_patterns.extend(image_patterns)
                filt_paths.append(upath)
            else:
                skipped_paths.append((upath, f"auto-grid kept dominant {dominant_shape[0]}x{dominant_shape[1]}"))
        loaded_images = filt_images
        patterns = filt_patterns
        used_paths = filt_paths

    if len(patterns) < 3:
        detail_lines = []
        for path, reason in skipped_paths[:8]:
            detail_lines.append(f"- {path}: {reason}")
        detail_text = "\n".join(detail_lines)
        dominant_hint = ""
        if grid_shape is None and detected_shapes:
            dom_shape, dom_count = Counter(detected_shapes).most_common(1)[0]
            dominant_hint = f" Auto-detected dominant grid={dom_shape[0]}x{dom_shape[1]} (count={dom_count})."
        raise ValueError(
            "Valid detected target observations are fewer than 3. "
            f"used={len(patterns)}, skipped={len(skipped_paths)}.{dominant_hint}\n"
            "Top failed/skipped images:\n"
            f"{detail_text}"
        )

    calib_input = CalibrationInput(
        patterns=patterns,
        image_width=int(image_width),
        image_height=int(image_height),
        physical_grid_size_mm=physical_grid_size_mm,
        distortion_mode=_normalize_distortion_mode(distortion_mode),
    )
    return calib_input, loaded_images, used_paths, skipped_paths

if __name__ == "__main__":
    print("This module provides calibration APIs. Launch ui_tester.py for interactive real-image calibration.")

