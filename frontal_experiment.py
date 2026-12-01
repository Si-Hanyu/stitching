"""Compare frontal planar calibration, installed tilt, and post-calibration drift."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from image_simulation import (
    Imaging, VisionError, export_fixture, image_trial, panel_dimensions, plane_pixels,
)
from main import Camera, Fixture, make_camera, standard_points, workpiece_points, write_csv


DIMENSION_NAMES = {
    "lower_length_mm": "下侧长边",
    "upper_length_mm": "上侧长边",
    "diagonal_mm": "对角线",
    "x_span_mm": "X 方向跨度",
}


def cameras_at_angle(angle_deg: float) -> tuple[Camera, Camera]:
    if not np.isfinite(angle_deg) or abs(angle_deg) > 5:
        raise ValueError("This non-overlap experiment supports angles between -5 and 5 degrees")
    cameras = []
    for name, x, height, sign in (("A", -750, 1800, 1), ("B", 750, 1850, -1)):
        target_x = x + sign * height * np.tan(np.deg2rad(angle_deg))
        cameras.append(make_camera(name, [x, 0, height], [target_x, 0, 0]))
    return cameras[0], cameras[1]


def footprints(cameras: tuple[Camera, Camera]) -> tuple[list[np.ndarray], float]:
    outlines = []
    for camera in cameras:
        # Include edge interiors because lens distortion curves the raw image boundary.
        t = np.linspace(0, 1, 200, endpoint=False)
        corners = np.array([[0, 0], [camera.width, 0],
                            [camera.width, camera.height], [0, camera.height]], dtype=float)
        pixels = np.vstack([a + t[:, None] * (b-a)
                            for a, b in zip(corners, np.roll(corners, -1, axis=0))])
        outlines.append(plane_pixels(camera, pixels))
    gap = float(outlines[1][:, 0].min() - outlines[0][:, 0].max())
    if gap <= 0:
        raise ValueError("Camera footprints must have a positive X gap in this experiment")
    return outlines, gap


def summarize(trials: list[dict], scenario: str, angle: float, dropout: bool) -> list[dict]:
    successful = [trial for trial in trials if trial["status"] == "success"]
    rows = []
    for dimension in DIMENSION_NAMES:
        errors = []
        worst_errors = []
        for trial in successful:
            cases = trial["result"]["scenarios"]
            if dropout:
                # One worst absolute error per independent trial, not 12 independent samples.
                worst_errors.append(max(abs(s["errors_mm"][dimension]) for s in cases[1:]))
            else:
                errors.append(cases[0]["errors_mm"][dimension])
        values = np.array(worst_errors if dropout else errors)
        rows.append({
            "scenario": scenario, "angle_deg": angle, "single_id_loss": dropout,
            "dimension": dimension, "attempted_trials": len(trials),
            "successful_trials": len(successful), "failed_trials": len(trials)-len(successful),
            "bias_mm": float(values.mean()) if len(values) and not dropout else None,
            "std_mm": float(values.std(ddof=1)) if len(values) > 1 and not dropout else None,
            "rmse_mm": float(np.sqrt(np.mean(values**2))) if len(values) else None,
            "p95_abs_mm": float(np.percentile(np.abs(values), 95)) if len(values) else None,
            "max_abs_mm": float(np.abs(values).max()) if len(values) else None,
        })
    return rows


def scene_plot(output: Path, fixture: Fixture) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ids, points = standard_points(fixture)
    workpiece = workpiece_points()[[0, 2, 3, 1, 0]]
    for ax, angle in zip(axes, (0, 5)):
        cameras = cameras_at_angle(angle)
        outlines, gap = footprints(cameras)
        for camera, outline in zip(cameras, outlines):
            ax.fill(outline[:, 0], outline[:, 1], alpha=0.1)
            ax.plot(outline[:, 0], outline[:, 1], "--", label=f"Camera {camera.name} FOV")
            ax.scatter(camera.center[0], camera.center[1], marker="v")
        for identifier, point in zip(ids, points):
            ax.add_patch(plt.Circle(point[:2], fixture.diameter_mm / 2, fill=False, color="black"))
        ax.plot(workpiece[:, 0], workpiece[:, 1], color="blue", label="2000 x 400 mm workpiece")
        ax.set(title=f"Installed tilt {angle} deg; FOV gap {gap:.1f} mm",
               xlabel="World X (mm)", ylabel="World Y (mm)")
        ax.set_aspect("equal")
        ax.legend(fontsize=8, loc="upper right")
    fig.suptitle("Separate calibration and workpiece captures, overlaid only for geometry illustration")
    fig.tight_layout()
    fig.savefig(output / "scene_comparison.png", dpi=160)
    plt.close(fig)


def accuracy_plot(output: Path, rows: list[dict], target: float) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, scenario, dropout, title in (
        (axes[0], "installed_recalibrated", False, "Installed tilt, recalibrated"),
        (axes[1], "installed_recalibrated", True, "Recalibrated + worst single-ID loss"),
        (axes[2], "post_calibration_drift", False, "Tilt introduced after frontal calibration"),
    ):
        for name, label in (("lower_length_mm", "Lower length"), ("diagonal_mm", "Diagonal")):
            selected = [r for r in rows if r["scenario"] == scenario
                        and r["single_id_loss"] == dropout and r["dimension"] == name]
            ax.plot([r["angle_deg"] for r in selected],
                    [r["p95_abs_mm"] if r["p95_abs_mm"] is not None else np.nan
                     for r in selected], "o-", label=label)
        ax.axhline(target, color="red", linestyle="--", label="Reference target")
        ax.set(title=title, xlabel="Angle per camera (deg)", ylabel="Absolute error P95 (mm)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Image-derived measurements; exact intrinsics, surveyed flat fixture, no height error")
    fig.tight_layout()
    fig.savefig(output / "accuracy_comparison.png", dpi=160)
    plt.close(fig)


def contact_sheet(output: Path) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for row, folder in enumerate(("frontal", "tilt_5")):
        for ax, name, label in zip(
            axes[row], ("decoded_A.png", "decoded_B.png", "edges_A.png", "edges_B.png"),
            ("A: decoded rings", "B: decoded rings", "A: detected edges", "B: detected edges"),
        ):
            path = output / folder / name
            image = cv2.imread(str(path))
            if image is None:
                raise OSError(f"Could not read report image: {path}")
            ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            ax.set_title(f"{folder} / {label}", fontsize=9)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(output / "image_contact_sheet.png", dpi=160)
    plt.close(fig)


def number(value: float | None) -> str:
    return "—" if value is None else f"{value:.6f}"


def write_report(output: Path, report: dict) -> None:
    rows = report["statistics"]
    target = report["reference_target_mm"]
    sections = []
    for scenario, title in (
        ("installed_recalibrated", "安装倾斜后重新标定：完整观测"),
        ("post_calibration_drift", "正对标定后两相机相向转动：沿用原标定"),
    ):
        body = []
        for row in rows:
            if row["scenario"] != scenario or row["single_id_loss"]:
                continue
            body.append("<tr>" + "".join(f"<td>{value}</td>" for value in (
                f'{row["angle_deg"]:g}°', DIMENSION_NAMES[row["dimension"]],
                f'{row["successful_trials"]}/{row["attempted_trials"]}',
                number(row["bias_mm"]), number(row["std_mm"]), number(row["rmse_mm"]),
                number(row["p95_abs_mm"]), number(row["max_abs_mm"]),
            )) + "</tr>")
        sections.append(f"<h2>{title}</h2><table><thead><tr>"
                        "<th>角度/台</th><th>尺寸</th><th>成功/尝试</th><th>偏差 mm</th>"
                        "<th>标准差 mm</th><th>RMSE mm</th><th>绝对误差 P95 mm</th>"
                        "<th>最大绝对误差 mm</th></tr></thead><tbody>"
                        + "".join(body) + "</tbody></table>")
    dropout = [r for r in rows if r["scenario"] == "installed_recalibrated"
               and r["single_id_loss"] and r["dimension"] == "lower_length_mm"]
    loss_body = "".join(
        f'<tr><td>{r["angle_deg"]:g}°</td><td>{number(r["p95_abs_mm"])}</td>'
        f'<td>{number(r["max_abs_mm"])}</td></tr>' for r in dropout
    )
    frontal = [r for r in rows if r["scenario"] == "installed_recalibrated"
               and r["angle_deg"] == 0 and not r["single_id_loss"]]
    frontal_max = max((r["max_abs_mm"] for r in frontal if r["max_abs_mm"] is not None), default=None)
    installed = [r for r in rows if r["scenario"] == "installed_recalibrated"]
    installed_max = max((r["max_abs_mm"] for r in installed
                         if not r["single_id_loss"] and r["max_abs_mm"] is not None), default=None)
    dropout_max = max((r["max_abs_mm"] for r in installed
                       if r["single_id_loss"] and r["max_abs_mm"] is not None), default=None)
    drift = next(r for r in rows if r["scenario"] == "post_calibration_drift"
                 and r["angle_deg"] == 0.01 and not r["single_id_loss"]
                 and r["dimension"] == "lower_length_mm")
    failed = sum(trial["status"] != "success"
                 for case in report["cases"] for trial in case["trials"])
    panel = report["fixture_dimensions"]
    examples = []
    for case in report["cases"]:
        if case["scenario"] != "installed_recalibrated" or case["angle_per_camera_deg"] not in (0, 5):
            continue
        first = case["trials"][0]["result"]
        sample = first["scenarios"][0]
        for dimension, name in DIMENSION_NAMES.items():
            examples.append("<tr>" + "".join(f"<td>{value}</td>" for value in (
                f'{case["angle_per_camera_deg"]:g}°', name,
                number(first["truth_dimensions"][dimension]),
                number(sample["measured_dimensions"][dimension]),
                number(sample["errors_mm"][dimension]),
            )) + "</tr>")
    html_text = f"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><title>正对与轻微倾斜双相机测量仿真报告</title>
<style>body{{font-family:Arial,"Microsoft YaHei",sans-serif;max-width:1250px;margin:32px auto;
line-height:1.7;padding:0 20px;color:#243244}}table{{border-collapse:collapse;width:100%;margin:16px 0}}
th,td{{border:1px solid #ccd4df;padding:7px;text-align:right}}th{{background:#edf2f8}}
img{{max-width:100%;border:1px solid #ddd}}.note{{background:#fff5da;padding:15px}}
code{{background:#f0f3f6;padding:2px 5px}}</style>
<h1>正对与轻微倾斜双相机平面测量仿真报告</h1>
<p>本报告由 <code>frontal_experiment.py</code> 生成。程序从模拟图像中识别圆环编码，
通过圆周约束计算平面映射，再提取工件边缘并测量尺寸。</p>
<p><b>正对组四种尺寸中最大绝对误差：{number(frontal_max)} mm；实验参考目标：{target:g} mm。
各组共完成 {sum(len(case["trials"]) for case in report["cases"])} 次试验，成功
{sum(len(case["trials"]) for case in report["cases"]) - failed} 次。</b></p>
<h2>本次结果摘要</h2><ul>
<li>正对组完整观测的四种尺寸最大绝对误差为 {number(frontal_max)} mm。</li>
<li>0～5° 安装、分别重新标定后，完整观测的全部尺寸最大绝对误差为
{number(installed_max)} mm；包含逐个单点漏检后为 {number(dropout_max)} mm。</li>
<li>先正对标定、再每台转动 0.01° 并沿用原标定时，下侧长边平均有符号误差为
{number(drift["bias_mm"])} mm。</li>
<li>安装倾斜后重新标定，平面映射可以补偿倾斜带来的透视变化；
标定后相机转动并沿用原映射，会产生尺寸偏差。</li></ul>
<h2>场景和标定条件</h2>
<ul><li>相机 A/B 中心为 (-750,0,1800)/(750,0,1850) mm；图像 2448×2048，
焦距 4200 px，内参及畸变参数已知并去畸变。0° 时两光轴严格垂直 Z=0 平面。</li>
<li>固定采用上一版布局：两端各 6 个直径 40 mm 圆环，圆心局部覆盖 200×150 mm，
每端面板 {panel["panel_width_mm"]:g}×{panel["panel_height_mm"]:g} mm；
中心相距 1500 mm，总跨度 {panel["overall_span_mm"]:g} mm。</li>
<li>标定器具采用刚性双端板，两侧点位坐标由同一计量基准提供。
标定图绘制两端靶标区域，圆环完整可见。</li>
<li>标定圆心、圆周和工件边缘所在平面均为 Z=0。标定后移走器具，放入无靶标
2000×400 mm 矩形；每次随机平移 ±10 mm、转动 ±1°。安装倾角组的相机保持固定，漂移组按设定角度转动。</li>
<li>模糊 {report["imaging"]["blur_px"]:g} px，灰度噪声标准差
{report["imaging"]["noise_gray"]:g}，{report["imaging"]["supersample"]} 倍超采样。
每组 {report["trials_per_case"]} 次，每次独立标定后测量一次。</li>
<li>安装倾角 0°、1°、3°、5° 为每台相机绕固定中心相向偏转，
两相机光轴夹角为所列值的两倍。每组均重新标定并验证视场无重叠。</li>
<li>漂移组先按 0° 标定，再各转动 0.01°、0.05°、0.1°，仍用原来的映射。</li></ul>
<img src="scene_comparison.png" alt="平面场景与视场">
<h2>结果图像</h2><p>第一行为正对，第二行为安装倾角 5° 后重新标定。
绿色表示检测边界/拟合直线，红色表示解码 ID 或实际检测出的角点。标定与测量是不同曝光。</p>
<img src="image_contact_sheet.png" alt="解码和边缘检测图">
<p>原始像素图与完整叠加图位于 <a href="frontal/decoded_A.png">正对组</a>、
<a href="tilt_5/decoded_A.png">5°组</a>目录。每个目录均包含 A/B 原始标定图、
原始工件图、解码图和边缘图。</p>
<h2>图示曝光对应的实际测量结果（完整观测）</h2>
<table><tr><th>安装角度/台</th><th>尺寸</th><th>真值 mm</th><th>测量值 mm</th>
<th>有符号误差 mm</th></tr>{"".join(examples)}</table>
<img src="accuracy_comparison.png" alt="安装倾斜与标定后漂移精度对比">
{"".join(sections)}
<h2>单个圆环漏检后的下侧长边精度</h2>
<p>每次曝光依次去掉 12 个 ID 中的一个，分别重新拟合，
每次试验取 12 种漏检结果中的最大绝对误差，再跨试验计算 P95 和最大值。</p>
<table><tr><th>安装角度/台</th><th>最坏单点漏检绝对误差 P95 mm</th><th>最大值 mm</th></tr>
{loss_body}</table>
<h2>结果分析</h2><div class="note">
<p>相机安装倾斜 0～5°，分别重新标定后，完整观测的最大绝对误差为
{number(installed_max)} mm。先正对标定、再每台转动 0.01° 并沿用原映射，
下侧长边平均偏差达到 {number(drift["bias_mm"])} mm。相机标定后的角度稳定性对尺寸测量有明显影响。</p>
<p>本次采用平整标定板、准确的圆环点位与尺寸，以及已知相机内参。
图像中加入模糊和灰度噪声，误差通过圆环检测、平面标定和工件边缘提取传递到测量结果。
表中分别列出平均偏差、标准差、RMSE、绝对误差 P95 和最大绝对误差。</p>
</div><h2>数据与复现</h2>
<p><a href="statistics.csv">全部尺寸统计 CSV</a> ·
<a href="measurements.csv">逐次尺寸与漏检测量 CSV</a> ·
<a href="report.json">试验配置、解码与测量结果 JSON</a></p>
<pre>.\\.venv\\Scripts\\python.exe frontal_experiment.py --trials {report["trials_per_case"]}</pre>
</html>"""
    (output / "report.html").write_text(html_text, encoding="utf-8")


def run(output: Path, trials: int = 30, target_mm: float = 0.3) -> dict:
    if trials < 2 or not np.isfinite(target_mm) or target_mm <= 0:
        raise ValueError("At least two trials and a finite positive reference target required")
    fixture = Fixture(6, 0.25, 40)
    imaging = Imaging()
    output.mkdir(parents=True, exist_ok=True)
    cases, rows, measurements = [], [], []
    settings = [("installed_recalibrated", angle) for angle in (0, 1, 3, 5)]
    settings += [("post_calibration_drift", angle) for angle in (0.01, 0.05, 0.1)]
    for scenario, angle in settings:
        calibration = cameras_at_angle(angle if scenario == "installed_recalibrated" else 0)
        measuring = cameras_at_angle(angle)
        _, gap = footprints(measuring)
        case = {"scenario": scenario, "angle_per_camera_deg": angle,
                "measurement_fov_gap_mm": gap, "trials": []}
        cases.append(case)
        print(f"{scenario}: {angle:g} deg per camera, FOV gap={gap:.2f} mm", flush=True)
        folder = None
        if scenario == "installed_recalibrated" and angle in (0, 5):
            folder = output / ("frontal" if angle == 0 else "tilt_5")
            folder.mkdir(exist_ok=True)
        for index in range(trials):
            entry = {"seed": 60000 + index, "status": "success"}
            try:
                result = image_trial(
                    fixture, entry["seed"], imaging,
                    folder if index == 0 else None,
                    cameras=calibration, measurement_cameras=measuring,
                )
                entry["result"] = result
                for sample in result["scenarios"]:
                    for dimension, error in sample["errors_mm"].items():
                        measurements.append({
                            "scenario": scenario, "angle_deg": angle, "seed": entry["seed"],
                            "missing_id": sample["missing_id"], "dimension": dimension,
                            "truth_mm": result["truth_dimensions"][dimension],
                            "measured_mm": sample["measured_dimensions"][dimension],
                            "error_mm": error,
                        })
            except VisionError as error:
                entry.update(status="failed", failure_reason=str(error))
            case["trials"].append(entry)
        rows.extend(summarize(case["trials"], scenario, angle, False))
        rows.extend(summarize(case["trials"], scenario, angle, True))
    report = {
        "experiment": "frontal_vs_installed_tilt_and_post_calibration_drift",
        "trials_per_case": trials, "reference_target_mm": target_mm,
        "fixture": asdict(fixture), "fixture_dimensions": panel_dimensions(fixture),
        "imaging": asdict(imaging), "statistics": rows, "cases": cases,
        "camera_configurations": [
            {"angle_deg": angle, "cameras": [
                {"name": c.name, "center_mm": c.center.tolist(), "rotation": c.rotation.tolist(),
                 "focal_px": c.focal_px, "width": c.width, "height": c.height,
                 "distortion": list(c.distortion)} for c in cameras_at_angle(angle)
            ]} for angle in (0, 1, 3, 5, 0.01, 0.05, 0.1)
        ],
    }
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    write_csv(output / "statistics.csv", rows)
    if measurements:
        write_csv(output / "measurements.csv", measurements)
    export_fixture(output, fixture)
    scene_plot(output, fixture)
    accuracy_plot(output, rows, target_mm)
    # Do not silently substitute another image if an illustrated trial failed.
    illustrated_ok = all(
        case["trials"][0]["status"] == "success"
        for case in cases if case["scenario"] == "installed_recalibrated"
        and case["angle_per_camera_deg"] in (0, 5)
    )
    if illustrated_ok:
        contact_sheet(output)
        write_report(output, report)
    else:
        raise VisionError(f"Illustrated image trial failed; partial data retained in {output}")
    print(f"Report: {(output / 'report.html').resolve()}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("frontal_output"))
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--target-mm", type=float, default=0.3)
    args = parser.parse_args()
    run(args.output, args.trials, args.target_mm)


if __name__ == "__main__":
    main()
