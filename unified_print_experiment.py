"""Joint paper, imaging, calibration, measurement and lifecycle experiment."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from html import escape
import json
from pathlib import Path

import cv2
import numpy as np
from matplotlib import pyplot as plt
from scipy.spatial.transform import Rotation
from scipy.stats import skew

from image_simulation import (
    VisionError, detect_workpiece_features, estimator_camera,
    save_image, undistort_pixels,
)
from main import fit_homography, transform_points, write_csv
from paper_board_experiment import fit_maps, measures, restore, validation_objects
from print_target_experiment import (
    BASE, CASES, CENTERS, GRID, N, NOMINAL, detect, physical, render,
)
from print_lifecycle_experiment import mode_indicator
from realistic_experiment import correction_model, load_algorithm, resolve_algorithm
from ruler_experiment import cameras_at_tilt, image_coordinates, move_points


@dataclass(frozen=True)
class Budget:
    label: str
    print_case: str = "tile"
    lens_scale: float = .95
    survey_mm: float = .03
    certificate_ppm: float = 20
    cycle_ppm: float = 1000
    mismatch_ppm: float = 500
    remount_mm: float = .10
    remount_deg: float = .03
    glue_mm: float = .10
    bend_mm: float = .08
    camera_mm: float = .03
    camera_deg: float = .003
    focal_ppm: float = 100
    principal_px: float = .15
    plane_mm: float = .08
    edge_mm: float = .04
    jitter_px: float = .50
    fixed_px: float = .30
    measured_reference: bool = False


FULL = Budget("全部配置叠加")
SCENARIOS = {
    "full": FULL,
    "full_survey": replace(FULL, label="全部叠加＋有误差的靶点检定", measured_reference=True),
    "good_full": replace(FULL, label="较好打印＋全部现场因素", print_case="bonded"),
    "no_camera_drift": replace(FULL, label="移除相机与支架漂移", camera_mm=0,
                               camera_deg=0, focal_ppm=0, principal_px=0),
    "no_cycle": replace(FULL, label="移除纸张尺度循环", cycle_ppm=0, mismatch_ppm=0),
    "no_wear": replace(FULL, label="移除磨损提取坐标误差", jitter_px=.05, fixed_px=0),
    "no_lens_residual": replace(FULL, label="移除附加畸变系数缩放", lens_scale=1),
}
STAGES = ("initial", "peak_saved", "peak_recalibrated", "return_recalibrated")


def new_camera(camera, rng, budget, factor):
    spin = Rotation.from_rotvec(np.deg2rad(budget.camera_deg)*factor*rng.normal(size=3)).as_matrix()
    return replace(
        camera, center=camera.center+budget.camera_mm*factor*rng.normal(size=3),
        rotation=camera.rotation @ spin,
        focal_px=camera.focal_px*(1+budget.focal_ppm*factor*1e-6*rng.normal()),
        principal_point=tuple(camera.principal+budget.principal_px*factor*rng.normal(size=2)),
    )


def board_states(budget, seed):
    rng = np.random.default_rng(seed)
    funcs = physical(CASES[budget.print_case], seed)
    reference_actual = np.vstack([f(GRID) for f in funcs])
    certificate = 1+budget.certificate_ppm*1e-6*rng.normal()
    surveyed = reference_actual[:, :2]*certificate + rng.normal(0, budget.survey_mm,
                                                               reference_actual[:, :2].shape)
    reference = surveyed if budget.measured_reference else NOMINAL.copy()
    params = []
    for side in range(2):
        params.append((rng.normal(size=2)*budget.remount_mm,
                       rng.normal()*budget.remount_deg,
                       rng.normal()*budget.glue_mm, rng.normal()*budget.bend_mm,
                       np.array([1, -1])[side]*budget.mismatch_ppm))

    def stage_funcs(factor):
        result = []
        for f, center, (shift, angle, glue, bend, mismatch) in zip(funcs, CENTERS, params, strict=True):
            def deformed(p, *, quantize=False, f=f, center=center, shift=shift,
                         angle=angle, glue=glue, bend=bend, mismatch=mismatch):
                q = f(p, quantize=quantize)
                local = q[:, :2]-[center, 0]
                local *= 1+factor*mismatch*1e-6
                theta = np.deg2rad(angle*factor)
                c, s = np.cos(theta), np.sin(theta)
                q[:, :2] = local @ np.array([[c, s], [-s, c]]) + [center, 0]
                q[:, :2] *= 1+budget.cycle_ppm*factor*1e-6
                q[:, :2] += shift*factor
                q[:, 2] += factor*(glue+bend*((p[:, 1]/62.5)**2))
                return q
            result.append(deformed)
        return result
    return stage_funcs, reference, certificate


def observation(camera, model, points, noise):
    return image_coordinates(camera.project(points)+noise, model)


def calibration_maps(cameras, models, funcs, reference, noise, bias, sigma):
    observed = []
    for i, (c, m, f) in enumerate(zip(cameras, models, funcs, strict=True)):
        p = f(GRID)
        observed.append(np.array([observation(c, m, p, n*sigma+fixed)
                                  for n, fixed in zip(noise[i], bias[i], strict=True)]))
    return fit_maps(observed, reference)


def work_truth(seed, budget, factor):
    rng = np.random.default_rng(seed)
    truths = validation_objects(0)
    # Repeated clamp placement and actual measured plane height.
    truths = np.array([move_points(p, (rng.normal()*.05, rng.normal()*.10, rng.normal()*.10))
                       for p in truths])
    truths[:, :, 2] = budget.plane_mm*factor*rng.normal(size=(len(truths), 1))
    return truths


def score(maps, coords, truth, certificate):
    recovered = restore(maps, coords)
    target = measures(truth[..., :2])
    measured = measures(recovered)
    error = measured-target
    absolute = error[:, :4]
    return {
        "long_mm": float(np.max(np.abs(absolute))),
        "width_mm": float(np.max(np.abs(error[:, 4:]))),
        "center_signed_mm": float(error[4, 0]),
        "position_range_mm": float(np.ptp(measured[:9, 0])),
        "difference_error_mm": float(abs(error[-1, 0]-error[-2, 0])),
        "certificate_compare_mm": float(np.max(np.abs(measured[:, :4]-target[:, :4]*certificate))),
        "measurements_mm": measured.tolist(),
    }


def geometric_trial(budget, seed):
    rng = np.random.default_rng(seed+37)
    stages, reference, cert = board_states(budget, seed)
    base = cameras_at_tilt(1)
    models = tuple(estimator_camera(c, budget.lens_scale) for c in base)
    noise = rng.normal(size=(2, 5, N, 2))
    fixed = np.repeat(rng.normal(size=(2, 1, N, 2))*budget.fixed_px, 5, axis=1)
    cached = calibration_maps(base, models, stages(0), reference, noise, fixed, budget.jitter_px)
    records = []
    for stage, factor in zip(STAGES, (0, 1, 1, .25), strict=True):
        cameras = tuple(new_camera(c, np.random.default_rng(seed+i+91), budget, factor)
                        for i, c in enumerate(base))
        maps, rms = (cached if stage.endswith("saved") or stage == "initial" else
                     calibration_maps(cameras, models, stages(factor), reference,
                                      noise, fixed, budget.jitter_px*(1+factor)))
        truth = work_truth(seed+19, budget, factor)
        coords = []
        for i, (c, model) in enumerate(zip(cameras, models)):
            p = truth[:, i*2:i*2+2]
            # Edge appearance produces a fixed offset per physical corner.
            bias = np.random.default_rng(seed+700+i).normal(0, budget.edge_mm, p.shape)
            appearance = p.copy()
            appearance[:, :, :2] += bias[:, :, :2]
            coords.append(observation(c, model, appearance.reshape(-1, 3),
                                      np.random.default_rng(seed+77+i).normal(0, .07, (len(p)*2, 2)))
                          .reshape(len(p), 2, 2))
        result = score(maps, coords, truth, cert)
        result.pop("measurements_mm")
        repeat_coords = []
        for i, (camera, model) in enumerate(zip(cameras, models)):
            p = np.repeat(truth[4:5, i*2:i*2+2], 10, axis=0)
            noise_repeat = np.random.default_rng(seed+1200+i).normal(0, .07, (20, 2))
            repeat_coords.append(observation(camera, model, p.reshape(-1, 3), noise_repeat)
                                 .reshape(10, 2, 2))
        result["repeat_sigma_mm"] = float(measures(restore(maps, repeat_coords))[:, 0].std(ddof=1))
        records.append(dict(stage=stage, rms_mm=rms, **result))
    return records


def photometric(image, seed, severity, target):
    rng = np.random.default_rng(seed)
    image = image.astype(np.float32)
    h, w = image.shape
    y, x = np.mgrid[:h, :w].astype(np.float32)
    gain = rng.uniform(.92, 1.03)
    vignette = 1-.05*severity*((x/w-.5)**2+(y/h-.5)**2)
    shading = 1-.06*severity*np.exp(-((x/w-rng.uniform(.2, .8))/.20)**2)
    image *= gain*vignette*shading
    # Fixed response and paper texture persist across exposures.
    texture_rng = np.random.default_rng(seed//100)
    texture = texture_rng.normal(0, .7*severity, image.shape).astype(np.float32)
    image += cv2.GaussianBlur(texture, (0, 0), .8)
    image += rng.normal(0, np.sqrt(np.maximum(image, 0)/80)+1.2, image.shape)
    glare = 12*severity*np.exp(-((x/w-rng.uniform(.15, .85))/.03)**2)
    image += glare
    if target and severity > .5:
        # Sparse scuffs preserve realistic failures as well as fixed bias.
        for _ in range(2):
            a = tuple(rng.integers([250, 180], [w-200, h-150]))
            b = (int(a[0]+rng.integers(-40, 40)), int(a[1]+rng.integers(-25, 25)))
            cv2.line(image, a, b, float(rng.uniform(150, 215)), 1)
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)


def board_image(pattern, camera, spec, func, seed, severity):
    image = render(pattern, camera, replace(spec, blur=spec.blur+.2*severity,
                                            noise=spec.noise+severity), func,
                   np.random.default_rng(seed))
    return photometric(image, seed, severity, True)


def calibrate_lens(algorithm, pattern, cameras, spec, funcs, seed, output):
    models, infos = [], []
    for i, (camera, f) in enumerate(zip(cameras, funcs, strict=True)):
        patterns, counts, failures = [], [], []
        center = f(GRID).mean(axis=0)
        for j, (x, y) in enumerate((x, y) for y in (-65, 0, 65) for x in (-95, 0, 95)):
            angle = np.deg2rad((j % 3-1)*5)
            c, s = np.cos(angle), np.sin(angle)
            def placed(p, *, quantize=False):
                q = f(p, quantize=quantize)
                q[:, :2] = (q[:, :2]-center[:2]) @ np.array([[c, s], [-s, c]])
                q[:, :2] += camera.center[:2]+[x, y]
                return q
            image = board_image(pattern, camera, spec, placed, seed+100*i+j, .3)
            try:
                detected = detect(pattern, image)
                counts.append(len(detected))
                patterns.append(algorithm.CalibrationPattern(detected, (6, 7)))
            except VisionError as exc:
                failures.append(str(exc))
            if output and j in (0, 4, 8):
                save_image(output/f"lens_{camera.name}_{j}.png", image)
        if len(patterns) < 6:
            raise VisionError(f"{camera.name}: only {len(patterns)}/9 lens patterns: {failures}")
        source = algorithm.CalibrationInput(patterns, camera.width, camera.height,
                                             physical_grid_size_mm=25,
                                             distortion_mode="radial+tangential")
        result, debug = algorithm.calibrate_distortion_with_debug(source)
        if result.status != "Success":
            raise VisionError(f"{camera.name}: lens fit {result.status}")
        model = correction_model(camera, result.distortion_coefficients, result.principal_point)
        pixels = np.stack(np.meshgrid(np.linspace(80, 1200, 21), np.linspace(80, 940, 17)),
                          axis=-1).reshape(-1, 2)
        ideal = undistort_pixels(camera, pixels)
        corrected = undistort_pixels(model, pixels)
        alignment = fit_homography(corrected, ideal)
        error = np.linalg.norm(transform_points(alignment, corrected)-ideal, axis=1)
        infos.append(dict(camera=camera.name, images=len(patterns), failures=failures,
                          training_mean_px=float(result.avg_reprojection_error_px),
                          aligned_field_p95_px=float(np.percentile(error, 95)),
                          coefficients=list(model.distortion), principal=list(model.principal),
                          valid_indices=list(debug.valid_pattern_indices)))
        models.append(model)
    return tuple(models), infos


def pixel_maps(pattern, cameras, models, spec, funcs, reference, seed, severity, output):
    observed, extraction = [], []
    for i, (camera, model, func) in enumerate(zip(cameras, models, funcs, strict=True)):
        samples = []
        for shot in range(5):
            image = board_image(pattern, camera, spec, func, seed+100*i+shot, severity)
            try:
                pts = detect(pattern, image)
            except VisionError:
                if output:
                    save_image(output/f"failed_board_{camera.name}_{shot}.png", image)
                raise
            samples.append(image_coordinates(pts, model))
            ideal = camera.project(func(GRID, quantize=pattern == "checker"))
            extraction.extend(np.linalg.norm(pts-ideal, axis=1))
            if output and shot == 0:
                overlay = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
                cv2.drawChessboardCorners(overlay, (7, 6), pts.astype(np.float32), True)
                save_image(output/f"board_{camera.name}.png", overlay)
        observed.append(np.array(samples))
    maps, rms = fit_maps(observed, reference)
    return maps, rms, float(np.percentile(extraction, 95))


def workpiece_image(camera, truth, budget, seed, severity, geometry_seed=None):
    polygon = truth[[0, 2, 3, 1]]
    rng = np.random.default_rng(seed//10 if geometry_seed is None else geometry_seed)
    contour = []
    chamfer = .15
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
        t = np.linspace(chamfer/np.linalg.norm(b-a), 1-chamfer/np.linalg.norm(b-a), 256)
        p = a+t[:, None]*(b-a)
        normal = np.array([-(b-a)[1], (b-a)[0], 0.])
        normal /= np.linalg.norm(normal)
        roughness = cv2.GaussianBlur(rng.normal(size=(1, len(t))).astype(np.float32),
                                     (0, 0), 2).ravel()*budget.edge_mm
        bow = budget.edge_mm*rng.normal()*np.sin(np.pi*t)
        contour.extend(p+(roughness+bow)[:, None]*normal)
    ss = 4
    mask = np.zeros((camera.height*ss, camera.width*ss), dtype=np.uint8)
    pixels = camera.project(np.array(contour))
    cv2.fillPoly(mask, [np.rint(((pixels+.5)*ss-.5)*256).astype(np.int32)], 255, shift=8)
    coverage = cv2.resize(mask, (camera.width, camera.height), interpolation=cv2.INTER_AREA)
    image = 220-165*coverage.astype(np.float32)/255
    image = cv2.GaussianBlur(image, (0, 0), .8+.15*severity)
    return photometric(image, seed, severity, False)


def pixel_measure(maps, models, cameras, truth, budget, seed, factor, certificate, output):
    coords, edge_errors = [], []
    for i, (camera, model) in enumerate(zip(cameras, models)):
        pts = []
        objects = np.concatenate((truth, np.repeat(truth[4:5], 5, axis=0)))
        for case, obj in enumerate(objects):
            geometry_seed = seed+100*i+(case if case<len(truth) else 4)
            image = workpiece_image(camera, obj, budget, seed+100*i+case, .3+.3*factor,
                                    geometry_seed=geometry_seed)
            try:
                features = detect_workpiece_features(image, model)
            except VisionError:
                if output:
                    save_image(output/f"failed_workpiece_{camera.name}_{case}.png", image)
                raise
            pts.append((features.corners-model.principal)*[1, -1]/1000)
            expected = undistort_pixels(model, camera.project(obj[i*2:i*2+2]))
            edge_errors.extend(np.linalg.norm(features.corners-expected, axis=1))
            if output and case == 4:
                save_image(output/f"workpiece_{camera.name}.png", image)
        coords.append(np.array(pts))
    result = score(maps, [p[:len(truth)] for p in coords], truth, certificate)
    result.pop("measurements_mm")
    result["edge_corner_error_px_p95"] = float(np.percentile(edge_errors, 95))
    result["repeat_sigma_mm"] = float(measures(restore(maps, [p[len(truth):] for p in coords]))
                                      [:, 0].std(ddof=1))
    return result


def pixel_session(algorithm, pattern, budget, seed, root, lens_result=None):
    spec = CASES[budget.print_case]
    stages, reference, certificate = board_states(budget, seed)
    cameras = cameras_at_tilt(1)
    lens_path = root/"lens"
    lens_path.mkdir(parents=True, exist_ok=True)
    fitted, infos = (calibrate_lens(algorithm, pattern, cameras, spec, stages(0), seed, lens_path)
                     if lens_result is None else lens_result)
    # Additional systematic coefficient error follows the image-based fit.
    models = tuple(replace(m, distortion=tuple(d*budget.lens_scale for d in m.distortion))
                   for m in fitted)
    saved = None
    results = []
    for stage, factor in zip(STAGES, (0, 1, 1, .25), strict=True):
        path = root/stage
        path.mkdir(parents=True, exist_ok=True)
        active = tuple(new_camera(c, np.random.default_rng(seed+i+91), budget, factor)
                       for i, c in enumerate(cameras))
        try:
            if stage == "initial":
                saved = pixel_maps(pattern, active, models, spec, stages(0), reference,
                                   seed+700, .3, path)
            if saved is None:
                raise VisionError("Initial plane calibration failed")
            maps, rms, extraction = (saved if stage in ("initial", "peak_saved") else
                                     pixel_maps(pattern, active, models, spec, stages(factor),
                                                reference, seed+700, .3+factor, path))
            truth = work_truth(seed+19, budget, factor)
            result = pixel_measure(maps, models, active, truth, budget, seed+900,
                                   factor, certificate, path)
            results.append(dict(stage=stage, status="OK", rms_mm=rms,
                                target_error_px_p95=extraction, **result))
        except VisionError as exc:
            results.append(dict(stage=stage, status="FAILED", reason=str(exc)))
    return results, infos, (fitted, infos)


def stats(rows, fields):
    result = {}
    for field in fields:
        values = np.array([r[field] for r in rows])
        if not len(values):
            result[field] = None
            continue
        result[field] = dict(mean=float(values.mean()),
                            std=float(values.std(ddof=1)) if len(values)>1 else None,
                            p95=float(np.percentile(values, 95)), p99=float(np.percentile(values, 99)),
                            p999=float(np.percentile(values, 99.9)), maximum=float(values.max()),
                            skew=float(skew(values, bias=False)) if len(values)>2 and np.ptp(values) else None)
    return result


def detection_stress(output, seed):
    """Probe partial, worn, saturated and mirrored full-budget target images."""
    rows = []
    camera = cameras_at_tilt(1)[0]
    funcs, _, _ = board_states(FULL, seed)
    func = funcs(1)[0]
    centers = camera.project(func(GRID))
    for pattern in ("dots", "checker"):
        source = board_image(pattern, camera, CASES["tile"], func, seed+700, 1.3)
        for name in ("occlusion", "saturation", "wear", "motion_blur", "mirror"):
            image = source.copy()
            if name in ("occlusion", "saturation"):
                point = np.rint(centers[N//2]).astype(int)
                shade = 210 if name == "occlusion" else 255
                cv2.rectangle(image, tuple(point-[80, 120]), tuple(point+[80, 120]), shade, -1)
            elif name == "wear":
                for point in np.rint(centers[::4]).astype(int):
                    cv2.circle(image, tuple(point+[3, 0]), 8, 230, -1)
            elif name == "motion_blur":
                image = cv2.filter2D(image, -1, np.ones((1, 21), dtype=float)/21)
            else:
                image = cv2.flip(image, 1)
            path = output/"stress"/f"{pattern}_{name}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            save_image(path, image)
            try:
                points = detect(pattern, image)
                error = np.linalg.norm(points-centers, axis=1)
                reason = ("EXTRACTED_CORRESPONDENCE_ERROR" if error.max() > 3
                          else "DETECTED")
                rows.append(dict(pattern=pattern, condition=name, status=reason,
                                 feature_p95_px=float(np.percentile(error, 95)),
                                 feature_max_px=float(error.max()), image=path.relative_to(output).as_posix()))
            except VisionError as exc:
                rows.append(dict(pattern=pattern, condition=name, status="DETECTION_FAILED",
                                 reason=str(exc), image=path.relative_to(output).as_posix()))
    return rows


def distribution_shapes(output, records):
    shapes = []
    fig, axes = plt.subplots(4, 2, figsize=(11, 12), layout="constrained")
    for i, stage in enumerate(STAGES):
        subset = [r for r in records if r["scenario"] == "full" and r["stage"] == stage]
        for j, field in enumerate(("center_signed_mm", "long_mm")):
            values = np.array([float(r[field]) for r in subset])
            axes[i, j].hist(values, bins=40)
            axes[i, j].set(title=f"{stage}: {field}", xlabel="mm")
        shapes.append(dict(stage=stage,
                           signed_center_stable_modes=mode_indicator(
                               np.array([float(r["center_signed_mm"]) for r in subset]))))
    fig.savefig(output/"distributions.png", dpi=130)
    plt.close(fig)
    return shapes


FIELDS = ("long_mm", "width_mm", "center_signed_mm", "position_range_mm",
          "difference_error_mm", "certificate_compare_mm", "repeat_sigma_mm")


def write_report(output, report):
    def table(headers, rows):
        def cell(v):
            return escape(f"{v:.4f}" if isinstance(v, float) else str(v))
        return "<table><tr>"+"".join(f"<th>{cell(h)}</th>" for h in headers)+"</tr>"+ "".join(
            "<tr>"+"".join(f"<td>{cell(v)}</td>" for v in row)+"</tr>" for row in rows)+"</table>"
    geometry = table(("情景", "阶段", "长尺寸均值", "σ", "P95", "P99", "最大", "宽度 P95", ">0.30 mm (%)"), [
        (SCENARIOS[r["scenario"]].label, r["stage"],
         *(r["statistics"]["long_mm"][key] for key in ("mean", "std", "p95", "p99", "maximum")),
         r["statistics"]["width_mm"]["p95"], r["over_030_pct"]) for r in report["geometry_summary"]
    ])
    pixel = table(("图案", "配置", "批", "阶段", "长尺寸最坏 mm", "宽度最坏 mm",
                   "重复 σ mm", "靶点定位 P95 px", "工件角点 P95 px", "状态/原因"), [
        (r["pattern"], r["scenario"], r["batch"], r["stage"],
         *(r.get(k, "—") for k in ("long_mm", "width_mm", "repeat_sigma_mm",
                                   "target_error_px_p95", "edge_corner_error_px_p95")),
         r.get("reason", r["status"])) for r in report["pixel"]
    ])
    images = "".join(f'<figure><img src="{p.relative_to(output).as_posix()}"><figcaption>'
                     f'{escape(str(p.relative_to(output)))}</figcaption></figure>'
                     for p in sorted(output.glob("images/*/*/*.png"))
                     if p.name in ("board_A.png", "workpiece_A.png") or p.name.startswith("failed_"))
    stress = table(("图案", "图像压力", "提取状态", "定位 P95 px", "最大对应误差 px"), [
        (r["pattern"], r["condition"], r["status"],
         r.get("feature_p95_px", "—"), r.get("feature_max_px", "—"))
        for r in report.get("detection_stress", [])
    ])
    shapes = table(("全部叠加阶段", "中心有符号误差的稳定峰数"), [
        (r["stage"], r["signed_center_stable_modes"]) for r in report.get("distribution_shapes", [])
    ])
    (output/"report.html").write_text(f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>打印标定板统一全过程叠加实验</title><style>body{{font:16px/1.6 system-ui;margin:2em}}
table{{border-collapse:collapse}}td,th{{border:1px solid #ccd4dd;padding:.3em}}th{{background:#eef3f9}}
img{{max-width:95%}}figure{{display:inline-block;margin:.4em}}figure img{{max-width:420px}}</style>
<h1>打印标定板统一全过程叠加实验</h1>
<p>同一批同时包含打印比例/剪切/进纸/局部点位、端间装贴、纸面高差/翘曲、循环伸缩/胶层/背板变化、
相机姿态/焦距/主点漂移、工件重复装夹和面高、边缘外观及有不确定度的靶点计量和基准件证书。
2 m 相机间距、550 mm 工作距离、1280×1024、每端 7×6 点、5 次平面标定曝光、11 个工件位置/尺寸。</p>
<p>像素流程：印刷形变 → 光栅化与成像 → 九次移动拍图 → 普通圆点/棋盘检测 → 用户多图畸变算法拟合 →
附加系数 95% 缩放 → 双端平面标定 → 工件图像找边 → 尺寸 → 循环后旧映射测量/重新标定。
模型借助预设机械朝向确定普通阵列顺序。每个阶段的检测失败均保留；初始标定失败的后续阶段记录为失败。</p>
<p>像素层包含纸面纹理、简单非均匀照明/反光、灰度相关噪声、轻微擦伤和背景变化；工件含小倒角、粗糙与弓形边缘。
几何层采用同一物理变量并对提取误差加噪：初始独立 σ=0.50 px、固定点偏 σ=0.30 px，峰值独立 σ=1.00 px，
工件角点随机 σ=0.07 px。像素层直接运行提取，不额外注入这组坐标噪声；两者的定位误差列可用于检查假设差异。</p>
<p>默认现场假设：循环尺度 +1000 ppm、左/右局部比例 +500/−500 ppm、重装每轴 0.10 mm/0.03°、
胶层高差 0.10 mm、背板弓形 0.08 mm；相机位置 0.03 mm、转角 0.003°、焦距 100 ppm、主点 0.15 px；
工件面高 0.08 mm、边缘外观 0.04 mm；靶点检定每轴 0.03 mm、证书尺度 20 ppm。随机参数均为 1σ，
循环尺度与局部比例为固定偏置；回程保留峰值因素的 25%。数值均为待实测校准的预算输入。</p>
<p>图像按表中参数生成纹理、噪声和表面变化。计量证书误差影响尺寸比较；
绝对误差以工件物理尺寸为真值，靶点检定方案包含坐标不确定度。</p>
<h2>统一几何预算与消融</h2><p>每情景 {report["trials"]} 批。每批在两长边/两对角与 11 场景取最坏绝对误差，
宽度分开；表中 P95/P99 跨批计算。initial=首次使用；peak_saved=循环后继续旧映射；
peak_recalibrated=循环后使用初始靶点坐标重标；return_recalibrated=回程残留条件下重标。</p>
{geometry}<img src="tails.png" alt="全部叠加尾部">
<p>有符号误差按阶段单独统计。峰数取三个核密度带宽下稳定保留的显著峰数。
P99.9、偏度、相对误差和证书比较误差保存在 JSON 与逐批 CSV。</p>
{shapes}<img src="distributions.png" alt="阶段有符号与最坏绝对误差分布">
<h2>实际像素提取结果</h2>
<p>每行是独立合成图像流程的一批及一个阶段。图像样本数用于验证链路和失败形态；
几何预算负责更大样本的分布分析。失效样本无尺寸填充值。</p>{pixel}{images}
<h2>叠加图像上的严重缺损压力测试</h2>
<p>在包含全部打印/装贴/循环配置的单张图像上额外施加局部遮挡、饱和、擦伤、21 px 水平运动模糊或图像镜像。
表中只评价检测与对应，不输出测量尺寸。对应误差通过仿真真值核验；现场需独立的图像流与方向约束，
镜像后普通阵列仍可能完整检出。10 张压力样本用于揭示故障形态。</p>{stress}
<p><a href="report.json">参数、畸变拟合及结果 JSON</a> · <a href="geometry.csv">逐批几何 CSV</a> ·
<a href="pixel.csv">像素结果 CSV</a></p></html>""", encoding="utf-8")


def run(output, trials, pixel_batches, algorithm_path, seed):
    if trials < 20 or pixel_batches < 1 or seed < 0:
        raise ValueError("Require trials >= 20, pixel-batches >= 1, and nonnegative seed")
    cv2.setNumThreads(1)
    output.mkdir(parents=True, exist_ok=True)
    algorithm = load_algorithm(algorithm_path)
    pixel, sessions = [], []
    for batch in range(pixel_batches):
        lens_cache = {}
        for key in ("full", "full_survey", "good_full"):
            for pattern in ("dots", "checker"):
                path = output/"images"/f"{key}_{pattern}_{batch}"
                path.mkdir(parents=True, exist_ok=True)
                try:
                    cache_key = (SCENARIOS[key].print_case, pattern)
                    rows, info, fit_result = pixel_session(
                        algorithm, pattern, SCENARIOS[key], seed+batch, path,
                        lens_result=lens_cache.get(cache_key))
                    lens_cache[cache_key] = fit_result
                    sessions.append(dict(scenario=key, pattern=pattern, batch=batch, cameras=info))
                except VisionError as exc:
                    rows = [dict(stage=s, status="FAILED", reason=f"Lens/plane session: {exc}") for s in STAGES]
                    sessions.append(dict(scenario=key, pattern=pattern, batch=batch, reason=str(exc)))
                pixel.extend(dict(scenario=key, pattern=pattern, batch=batch, **r) for r in rows)
                print(f"Pixels: {key}, {pattern}, {batch}: "
                      f"{sum(r['status']=='OK' for r in rows)}/4 stages", flush=True)
    records, summary = [], []
    for key, budget in SCENARIOS.items():
        selected = [dict(scenario=key, batch=i, **r) for i in range(trials)
                    for r in geometric_trial(budget, seed+i)]
        records.extend(selected)
        for stage in STAGES:
            subset = [r for r in selected if r["stage"] == stage]
            summary.append(dict(scenario=key, stage=stage, statistics=stats(subset, FIELDS),
                                over_030_pct=float(100*np.mean([r["long_mm"]>.30 for r in subset]))))
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    for stage in STAGES:
        x = np.sort([r["long_mm"] for r in records if r["scenario"] == "full" and r["stage"] == stage])
        ax.step(x, np.arange(len(x), 0, -1)/len(x), label=stage)
    ax.axvline(.30, color="red", ls=":")
    ax.set(xlabel="Worst absolute long error (mm)", ylabel="Empirical exceedance", yscale="log")
    ax.legend()
    fig.savefig(output/"tails.png", dpi=150)
    plt.close(fig)
    report = dict(trials=trials, pixel_batches=pixel_batches, seed=seed,
                  algorithm=str(algorithm_path), budgets={k: asdict(v) for k, v in SCENARIOS.items()},
                  geometry_summary=summary, pixel=pixel, lens_sessions=sessions,
                  detection_stress=detection_stress(output, seed),
                  distribution_shapes=distribution_shapes(output, records))
    (output/"report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    write_csv(output/"geometry.csv", records)
    fields = list(dict.fromkeys(k for r in pixel for k in r))
    write_csv(output/"pixel.csv", [{k: r.get(k) for k in fields} for r in pixel])
    write_report(output, report)
    print(f"{len(records)} joint geometry records, "
          f"{sum(r['status']=='OK' for r in pixel)}/{len(pixel)} pixel stages; {output/'report.html'}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("unified_print_output"))
    parser.add_argument("--trials", type=int, default=1000)
    parser.add_argument("--pixel-batches", type=int, default=3)
    parser.add_argument("--algorithm", type=Path, help="Distortion calibration Python module")
    parser.add_argument("--seed", type=int, default=57603)
    args = parser.parse_args()
    try:
        algorithm = resolve_algorithm(args.algorithm)
    except FileNotFoundError as exc:
        parser.exit(2, f"Error: {exc}\n")
    run(args.output, args.trials, args.pixel_batches, algorithm, args.seed)
