"""Use the external pixel-distortion algorithm on synthetic image detections."""

from __future__ import annotations

import argparse
import hashlib
import html
import importlib.util
import json
import os
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import ModuleType

import cv2
import matplotlib.pyplot as plt
import numpy as np

from frontal_experiment import cameras_at_angle
from image_simulation import (
    Imaging, VisionError, finish_image, image_trial, plane_pixels, save_image,
    undistort_pixels, undistorted_image,
)
from main import Camera, Fixture, write_csv


def resolve_algorithm(path: Path | None = None) -> Path:
    """Resolve the delivered calibration module independently of the working directory."""
    if path is not None:
        candidate = Path(path).expanduser().resolve()
        if not candidate.is_file():
            raise FileNotFoundError(f"Calibration algorithm not found: {candidate}")
        return candidate
    configured = os.environ.get("DISTORTION_ALGORITHM")
    if configured:
        return resolve_algorithm(Path(configured))
    root = Path(__file__).resolve().parent
    for candidate in (root / "external" / "distortion_calibration.py",
                      root.parent / "pythonProject" / "main.py"):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "Set --algorithm to the distortion calibration module, or place it at "
        "external\\distortion_calibration.py."
    )


def load_algorithm(path: Path) -> ModuleType:
    if not path.is_file():
        raise FileNotFoundError(f"Calibration algorithm not found: {path}")
    name = "external_pixel_distortion_calibration"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import algorithm: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def correction_model(camera: Camera, coefficients: tuple, principal: tuple) -> Camera:
    """Exact unit conversion, NOT an estimate of physical focal length."""
    if len(coefficients) != 4 or not np.all(np.isfinite([*coefficients, *principal])):
        raise ValueError("Expected finite k1,k2,p1,p2 in pixel units and a principal point")
    # Any isotropic normalization scale is valid for this pixel-radius model.
    scale = 2000.0
    k1, k2, p1, p2 = coefficients
    return Camera(
        camera.name, np.zeros(3), np.eye(3), scale, camera.width, camera.height,
        (k1 * scale**2, k2 * scale**4, p1 * scale, p2 * scale),
        tuple(float(v) for v in principal),
    )


def grid_points(camera: Camera, x: float, y: float, angle: float) -> np.ndarray:
    xx, yy = np.meshgrid(np.arange(7) * 35.0, np.arange(5) * 35.0)
    local = np.column_stack((xx.ravel() - 105, yy.ravel() - 70))
    theta = np.deg2rad(angle)
    rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    # Rows point down in the image; this keeps the detector's grid convention.
    xy = local @ rotation.T * [1, -1] + camera.center[:2] + [x, y]
    return np.column_stack((xy, np.zeros(len(xy))))


def render_grid(camera: Camera, points: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    image = np.full((camera.height, camera.width), 230, dtype=np.float32)
    ss = 3
    radius = 8.0
    for point in points:
        projected = camera.project(point[None])[0]
        padding = int(np.ceil(camera.focal_px * radius / camera.center[2] + 8))
        x0, y0 = np.floor(projected - padding).astype(int)
        x1, y1 = np.ceil(projected + padding).astype(int)
        if x0 < 2 or y0 < 2 or x1 >= camera.width-2 or y1 >= camera.height-2:
            raise VisionError("Distortion-calibration grid is clipped")
        x = x0 + (np.arange((x1-x0)*ss) + 0.5) / ss - 0.5
        y = y0 + (np.arange((y1-y0)*ss) + 0.5) / ss - 0.5
        xx, yy = np.meshgrid(x, y)
        world = plane_pixels(camera, np.column_stack((xx.ravel(), yy.ravel())))
        inside = np.linalg.norm(world[:, :2] - point[:2], axis=1) <= radius
        patch = np.where(inside, 25, 230).reshape(len(y), len(x)).astype(np.float32)
        image[y0:y1, x0:x1] = cv2.resize(patch, (x1-x0, y1-y0), interpolation=cv2.INTER_AREA)
    image += np.linspace(-6, 6, camera.width, dtype=np.float32)[None, :]
    return finish_image(image, rng, Imaging())


def calibration_session(
    algorithm: ModuleType, camera: Camera, coverage: str, seed: int, output: Path | None,
) -> tuple[Camera, dict]:
    offsets = (-330, 0, 330) if coverage == "wide" else (-70, 0, 70)
    y_offsets = (-250, 0, 250) if coverage == "wide" else (-50, 0, 50)
    patterns, observations, placements, failures = [], [], [], []
    rng = np.random.default_rng(seed)
    for index, (y, x) in enumerate((y, x) for y in y_offsets for x in offsets):
        points = grid_points(camera, x, y, (index % 3 - 1) * 6)
        image = render_grid(camera, points, rng)
        detected = algorithm.detect_pattern_points(
            cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), (5, 7), "circles", robust=True,
        )
        if detected is None:
            failures.append({"image": index, "reason": "external circle-grid detector returned None"})
        else:
            patterns.append(algorithm.CalibrationPattern(detected, (5, 7)))
            observations.append(np.asarray(detected))
        placements.append({"x_mm": x, "y_mm": y, "rotation_deg": (index % 3 - 1) * 6})
        if output is not None:
            save_image(output / f"grid_{camera.name}_{coverage}_{index:02}.png", image)
    info = {
        "camera": camera.name, "coverage": coverage, "seed": seed,
        "attempted_images": 9, "detected_images": len(patterns), "detection_failures": failures,
        "placements": placements,
        "detected_patterns": [
            {"grid_shape": list(p.grid_shape), "pixel_points": p.pixel_points.tolist()}
            for p in patterns
        ],
    }
    if len(patterns) < 3:
        raise VisionError(f"Too few external detector successes: {info}")
    input_data = algorithm.CalibrationInput(
        patterns, camera.width, camera.height, physical_grid_size_mm=35,
        distortion_mode="radial+tangential",
    )
    result, debug = algorithm.calibrate_distortion_with_debug(input_data)
    info.update(
        status=result.status, coefficients_pixel=list(result.distortion_coefficients),
        principal_point=list(result.principal_point),
        training_mean_error_px=result.avg_reprojection_error_px,
        training_max_error_px=result.max_reprojection_error_px,
        valid_pattern_indices=debug.valid_pattern_indices,
    )
    if result.status != "Success":
        raise VisionError(f"External calibration rejected its result: {info}")
    model = correction_model(camera, result.distortion_coefficients, result.principal_point)
    # Held-out camera rays, not calibration detections. Align the unobservable
    # planar projective gauge on central probes, then evaluate the whole image.
    u, v = np.meshgrid(np.linspace(80, camera.width-80, 19),
                        np.linspace(80, camera.height-80, 15))
    pixels = np.column_stack((u.ravel(), v.ravel()))
    ideal = undistort_pixels(replace(camera, distortion=(0, 0, 0, 0)), pixels)
    distorted = camera.distort((ideal - camera.principal) / camera.focal_px) * camera.focal_px + camera.principal
    recovered = undistort_pixels(model, distorted)
    central = (abs(u.ravel()-camera.width/2) < 400) & (abs(v.ravel()-camera.height/2) < 350)
    from main import fit_homography, transform_points
    alignment = fit_homography(recovered[central], ideal[central])
    error = np.linalg.norm(transform_points(alignment, recovered) - ideal, axis=1)
    info.update(
        heldout_aligned_p95_px=float(np.percentile(error, 95)),
        heldout_aligned_max_px=float(error.max()),
        heldout_alignment="Homography fitted on central truth probes for evaluation only; never used for measurement",
    )
    if output is not None:
        save_image(output / f"estimated_undistorted_{camera.name}_{coverage}.png",
                   undistorted_image(image, model))
        fig, ax = plt.subplots(figsize=(7, 5))
        heat = ax.scatter(u, v, c=error, cmap="magma", s=45)
        for observed in observations:
            ax.scatter(observed[:, 0], observed[:, 1], s=1, c="cyan", alpha=0.25)
        ax.set(xlim=(0, camera.width), ylim=(camera.height, 0),
               title=f"{camera.name}: {coverage} / held-out residual (projective gauge aligned)",
               xlabel="u (px)", ylabel="v (px)")
        fig.colorbar(heat, ax=ax, label="Residual (px)")
        fig.tight_layout()
        fig.savefig(output / f"coverage_{camera.name}_{coverage}.png", dpi=150)
        plt.close(fig)
    return model, info


def statistics(entries: list[dict]) -> list[dict]:
    rows = []
    for condition in dict.fromkeys(e["condition"] for e in entries):
        selected = [e for e in entries if e["condition"] == condition]
        good = [e for e in selected if e["status"] == "success"]
        for dimension in ("lower_length_mm", "upper_length_mm", "diagonal_mm", "x_span_mm"):
            for dropout in (False, True):
                errors = []
                for entry in good:
                    cases = entry["result"]["scenarios"]
                    errors.append(max(abs(s["errors_mm"][dimension]) for s in cases[1:])
                                  if dropout else cases[0]["errors_mm"][dimension])
                values = np.array(errors)
                rows.append({
                    "condition": condition, "worst_single_id_loss": dropout,
                    "dimension": dimension, "attempted": len(selected), "succeeded": len(good),
                    "failed": len(selected)-len(good),
                    "bias_mm": float(values.mean()) if len(values) and not dropout else None,
                    "std_mm": float(values.std(ddof=1)) if len(values)>1 and not dropout else None,
                    "p95_abs_mm": float(np.percentile(abs(values), 95)) if len(values) else None,
                    "max_abs_mm": float(abs(values).max()) if len(values) else None,
                })
    return rows


def write_report(output: Path, report: dict) -> None:
    wide_fits = [c for s in report["calibration_sessions"] if s["coverage"] == "wide"
                 for c in s["cameras"] if c.get("status") == "Success"]
    central_fits = [c for s in report["calibration_sessions"] if s["coverage"] == "central"
                    for c in s["cameras"] if c.get("status") == "Success"]
    summary = []
    for label, fits in (("wide", wide_fits), ("central", central_fits)):
        if fits:
            summary.append(
                f'{label} 的训练平均残差范围为 '
                f'{min(c["training_mean_error_px"] for c in fits):.5f}～'
                f'{max(c["training_mean_error_px"] for c in fits):.5f} px；'
                f'独立全视场验证 P95 范围为 '
                f'{min(c["heldout_aligned_p95_px"] for c in fits):.5f}～'
                f'{max(c["heldout_aligned_p95_px"] for c in fits):.5f} px。'
            )
    central_edge = [e for e in report["measurements"] if e["condition"] == "central_edge"]
    summary.append(
        f'中央采图后测量边缘位置：{sum(e["status"] != "success" for e in central_edge)}'
        f'/{len(central_edge)} 次触发边缘质量检查。'
    )
    failure_counts = Counter(
        (e["condition"], e["failure_reason"]) for e in report["measurements"]
        if e["status"] != "success"
    )
    failures_html = "".join(
        f"<li>{html.escape(condition)}：{count} 次；{html.escape(reason)}</li>"
        for (condition, reason), count in failure_counts.items()
    )
    body = []
    for row in report["statistics"]:
        if row["dimension"] not in ("lower_length_mm", "upper_length_mm"):
            continue
        body.append("<tr>" + "".join(f"<td>{html.escape(str(value))}</td>" for value in (
            row["condition"], row["dimension"], row["worst_single_id_loss"],
            f'{row["succeeded"]}/{row["attempted"]}',
            *(f'{row[k]:.5f}' if row[k] is not None else "—"
              for k in ("bias_mm", "std_mm", "p95_abs_mm", "max_abs_mm")),
        )) + "</tr>")
    calibration_rows = []
    for session in report["calibration_sessions"]:
        for info in session["cameras"]:
            calibration_rows.append("<tr>" + "".join(f"<td>{html.escape(str(value))}</td>" for value in (
                session["session"], session["coverage"], info["camera"],
                info.get("status", "Failed"), info.get("detected_images"),
                info.get("training_mean_error_px"), info.get("training_max_error_px"),
                info.get("heldout_aligned_p95_px"),
            )) + "</tr>")
    images = []
    for path in sorted(output.glob("coverage_*.png")):
        images.append(f'<img src="{path.name}" alt="独立验证畸变残差">')
    for condition in ("oracle", "wide", "central", "wide_edge", "central_edge"):
        directory = output / condition
        for name in ("decoded_A.png", "edges_B.png", "undistorted_workpiece_A.png"):
            if (directory / name).is_file():
                images.append(f'<h3>{condition} / {name}</h3><img src="{condition}/{name}">')
    report_text = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>多图畸变估计接入双相机测量：实物测试前仿真</title>
<style>body{{font-family:Arial,"Microsoft YaHei",sans-serif;max-width:1150px;margin:30px auto;
line-height:1.7;padding:15px}}table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #ccc;
padding:5px}}img{{max-width:100%}}.note{{background:#fff3d4;padding:15px}}</style>
<h1>多图畸变标定与双相机测量：更接近实物的仿真</h1>
<p>调用畸变标定模块的圆点阵检测和全局 LM 标定。
源码 SHA256：<code>{report["algorithm_sha256"]}</code>。</p>
<h2>本次结果重点</h2><ul>{"".join(f"<li>{html.escape(s)}</li>" for s in summary)}</ul>
<p>宽覆盖采图的全视场误差较小，中央采图在视场边缘的误差较大。</p>
<h2>计算流程</h2><ul>
<li>每台相机采 9 张 5×7 圆点阵图片，
35 mm 点距、16 mm 圆点直径，图像分辨率 2448×2048，3 倍超采样，
0.8 px 模糊、1.5 灰度级噪声。圆心由图像检测器提取。</li>
<li>wide 为中心横向 ±330 mm、纵向 ±250 mm 的九宫格移动；
central 为横向 ±70 mm、纵向 ±50 mm，点阵仅在中央采集。图内旋转为 -6°/0°/+6°，
所有点阵保持 Z=0。</li>
<li>每类 {report["sessions"]} 次独立畸变标定，每次固定该估计结果后测量
{report["measurements_per_session"]} 次，分别观察批次间标定变化和批次内图像变化。</li>
<li>oracle 为准确畸变参数的参考组。
wide/central 使用各自实际估计结果；wide_height_1mm 为工件表面高出标定面 1 mm；
wide_reference_scale_100ppm 为公共圆环器具点位及圆径整体计量尺度偏差 +100 ppm。
wide_edge/central_edge 把工件沿 Y 额外平移 180 mm，使上侧边接近视场边缘。</li>
<li>相机严格正对、无重叠；仍使用同一已知整体几何的长圆环标定器具，
每端 6 个直径 40 mm 圆环，面板 260×210 mm；工件 2000×400 mm。</li></ul>
<h2>标定模型</h2>
<div class="note">外部算法优化的是公共 H、像素半径畸变、主点和每图相似变换。
H 描述参考平面的投影关系。相机保持固定，点阵在同一平面内移动和转动。</div>
<p>像素模型到现有图像链路采用严格单位换算：
k1'=k1·s²、k2'=k2·s⁴、p1'=p1·s、p2'=p2·s，s=2000 为数学归一化尺度。
校正使用算法估计的主点，公共平面映射由圆环图像拟合。</p>
<h2>外部算法标定结果</h2><table><tr><th>批次</th><th>覆盖</th><th>相机</th>
<th>状态</th><th>成功图</th><th>训练平均残差 px</th><th>训练最大 px</th>
<th>独立验证 P95 px</th></tr>{"".join(calibration_rows)}</table>
<p>独立验证在全视场设置检查点，以中央点对齐坐标，比较校正后位置与真值。
表中分别列出拟合残差和独立检查点误差。</p>
<h2>2000 mm 上下长边测量统计</h2><img src="accuracy.png" alt="不同采图和物理误差条件的精度">
<table><tr><th>条件</th><th>尺寸</th><th>最坏单点漏检</th>
<th>成功/尝试</th><th>偏差 mm</th><th>标准差 mm</th><th>绝对误差 P95 mm</th>
<th>最大 mm</th></tr>{"".join(body)}</table>
<p>单点漏检统计先取每次试验 12 种 ID 删除的最大误差，再跨试验汇总。</p>
<h3>失败摘要</h3><ul>{failures_html or "<li>本次无失败</li>"}</ul>
{"".join(images)}
<h2>建议实物测试流程</h2><ol>
<li>锁定焦距、对焦、光圈、曝光、照明和相机安装。先确认图像质量、点阵规则与坐标顺序。</li>
<li>按九宫格平移覆盖中心、四边及四角，保持整个点阵完整可见。可增加平面内转角。
板面方向和高度保持固定。</li>
<li>在额外位置检查误差，覆盖工件端点所在图像区域。</li>
<li>每台相机先测量局部量块或标尺，再用跨相机检具验证公共坐标。</li>
<li>固定一次畸变估计，多次标定平面、多次测量工件；再重复整个畸变标定批次，
分别统计批内重复性、批间变化和有符号偏差。</li>
<li>记录测量表面高度、温度和两端安装基准。用垫片主动改变高度，
用已知距离评价系统偏差。</li></ol>
<p><a href="statistics.csv">全部尺寸统计</a> · <a href="report.json">原始结果与失败</a></p>
<pre>.\\.venv\\Scripts\\python.exe realistic_experiment.py --sessions {report["sessions"]} --measurements {report["measurements_per_session"]}</pre>
</html>"""
    (output / "report.html").write_text(report_text, encoding="utf-8")


def plot_accuracy(output: Path, rows: list[dict]) -> None:
    conditions = list(dict.fromkeys(r["condition"] for r in rows))
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for ax, dropout in zip(axes, (False, True)):
        for dimension, offset in (("lower_length_mm", -0.18), ("upper_length_mm", 0.18)):
            selected = [next(r for r in rows if r["condition"] == condition
                             and r["dimension"] == dimension
                             and r["worst_single_id_loss"] == dropout)
                        for condition in conditions]
            values = [r["p95_abs_mm"] if r["p95_abs_mm"] is not None else np.nan for r in selected]
            ax.bar(np.arange(len(conditions)) + offset, values, width=0.36, label=dimension)
            if dimension == "lower_length_mm":
                for index, row in enumerate(selected):
                    if row["p95_abs_mm"] is None:
                        ax.text(index, 0.02, f'FAILED\n{row["failed"]}/{row["attempted"]}',
                                color="red", ha="center", va="bottom", fontsize=8)
        ax.axhline(0.3, color="red", linestyle="--", label="0.3 mm reference")
        ax.set(xticks=np.arange(len(conditions)), xticklabels=conditions,
               ylabel="Absolute error P95 (mm)",
               title="Worst single-ID omission" if dropout else "All rings detected")
        ax.tick_params(axis="x", rotation=45)
        ax.legend(fontsize=8)
    fig.suptitle("Actual multi-image distortion estimation; grouped calibration sessions")
    fig.tight_layout()
    fig.savefig(output / "accuracy.png", dpi=160)
    plt.close(fig)


def run(algorithm_path: Path, output: Path, sessions: int = 3, measurements: int = 5) -> dict:
    if sessions < 1 or measurements < 2:
        raise ValueError("At least one calibration session and two measurements are required")
    algorithm = load_algorithm(algorithm_path)
    output.mkdir(parents=True, exist_ok=True)
    cameras = cameras_at_angle(0)
    fixture = Fixture(6, 0.25, 40)
    calibration_sessions, entries = [], []
    for session in range(sessions):
        models_by_coverage = {}
        for coverage in ("wide", "central"):
            record = {"session": session, "coverage": coverage, "cameras": [], "status": "success"}
            calibration_sessions.append(record)
            models = []
            print(f"Calibration {session}: {coverage}", flush=True)
            try:
                for index, camera in enumerate(cameras):
                    model, info = calibration_session(
                        algorithm, camera, coverage, 70000 + session*100 + index,
                        output if session == 0 else None,
                    )
                    models.append(model)
                    record["cameras"].append(info)
                models_by_coverage[coverage] = tuple(models)
            except VisionError as error:
                record.update(status="failed", failure_reason=str(error))
                print(f"  Calibration rejected: {error}", flush=True)
        for condition, source, height, scale, offset in (
            ("oracle", None, 0, 1, (0, 0)),
            ("wide", "wide", 0, 1, (0, 0)),
            ("central", "central", 0, 1, (0, 0)),
            ("wide_edge", "wide", 0, 1, (0, 180)),
            ("central_edge", "central", 0, 1, (0, 180)),
            ("wide_height_1mm", "wide", 1, 1, (0, 0)),
            ("wide_reference_scale_100ppm", "wide", 0, 1.0001, (0, 0)),
        ):
            print(f"Measurement {session}: {condition}", flush=True)
            for index in range(measurements):
                entry = {"condition": condition, "session": session,
                         "seed": 90000 + session*100 + index, "status": "success"}
                entries.append(entry)
                if source is not None and source not in models_by_coverage:
                    entry.update(status="failed", failure_reason="Upstream distortion calibration failed")
                    continue
                directory = None
                if session == 0 and index == 0 and condition in (
                    "oracle", "wide", "central", "wide_edge", "central_edge",
                ):
                    directory = output / condition
                    directory.mkdir(exist_ok=True)
                try:
                    entry["result"] = image_trial(
                        fixture, entry["seed"], Imaging(), directory, cameras=cameras,
                        correction_models=models_by_coverage.get(source),
                        workpiece_height_mm=height, reference_scale=scale,
                        workpiece_offset_mm=offset,
                    )
                except VisionError as error:
                    entry.update(status="failed", failure_reason=str(error))
    report = {
        "algorithm_path": str(algorithm_path.resolve()),
        "algorithm_sha256": hashlib.sha256(algorithm_path.read_bytes()).hexdigest(),
        "sessions": sessions, "measurements_per_session": measurements,
        "calibration_sessions": calibration_sessions, "measurements": entries,
        "statistics": statistics(entries),
    }
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    write_csv(output / "statistics.csv", report["statistics"])
    plot_accuracy(output, report["statistics"])
    write_report(output, report)
    print(f"Report: {(output / 'report.html').resolve()}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", type=Path, help="Distortion calibration Python module")
    parser.add_argument("--output", type=Path, default=Path("realistic_output"))
    parser.add_argument("--sessions", type=int, default=3)
    parser.add_argument("--measurements", type=int, default=5)
    args = parser.parse_args()
    try:
        algorithm = resolve_algorithm(args.algorithm)
    except FileNotFoundError as exc:
        parser.exit(2, f"Error: {exc}\n")
    run(algorithm, args.output, args.sessions, args.measurements)


if __name__ == "__main__":
    main()
