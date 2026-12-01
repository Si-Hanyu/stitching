"""Printed-board error budget for two non-overlapping planar cameras."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from html import escape
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from image_simulation import (
    Imaging, VisionError, detect_markers, detect_workpiece_features,
    estimator_camera, render_fixture, render_workpiece, save_image, undistorted_image,
    verify_marker_handedness,
)
from main import Fixture, fit_homography, transform_points, write_csv
from ruler_experiment import cameras_at_tilt, image_coordinates, move_points
from scheme_comparison import board_points


@dataclass(frozen=True)
class Paper:
    label: str
    global_ppm: float = 0
    local_ppm: float = 0
    patch_x_mm: float = 0
    patch_y_mm: float = 0
    patch_deg: float = 0
    marker_mm: float = 0
    height_mm: float = 0
    lift_mm: float = 0
    curl_mm: float = 0
    survey: bool = False
    match_height: bool = False
    deterministic: bool = False
    ink_gray: int = 25
    blur_px: float = .8
    noise_gray: float = 1.5


REFERENCE = Paper("理想平板")
BONDED = Paper("整幅印刷＋硬背板", global_ppm=200, local_ppm=150,
               marker_mm=.020, height_mm=.15, lift_mm=.05, curl_mm=.08, ink_gray=40)
TILED = Paper("双张纸＋定位贴装", local_ppm=400, patch_x_mm=.20, patch_y_mm=.20,
              patch_deg=.08, marker_mm=.035, height_mm=.20, lift_mm=.10,
              curl_mm=.18, ink_gray=55, blur_px=1)
LOOSE = Paper("双张纸＋手工贴装/翘曲", local_ppm=1200, patch_x_mm=.75, patch_y_mm=.60,
               patch_deg=.30, marker_mm=.10, height_mm=.25, lift_mm=.40,
               curl_mm=.80, ink_gray=75, blur_px=1.2, noise_gray=2)
PRIMARY = {
    "ideal": REFERENCE,
    "bonded": BONDED,
    "tiled": TILED,
    "loose": LOOSE,
    "bonded_same_plane": replace(BONDED, label="整幅硬背板＋同高测量", match_height=True),
    "tiled_survey": replace(TILED, label="定位拼贴＋实测 XY＋同高测量",
                            survey=True, match_height=True),
    "loose_survey": replace(LOOSE, label="手工拼贴＋实测 XY＋同高测量",
                             survey=True, match_height=True),
}
SWEEPS = {}
for key, field, label, values in (
    ("scale", "global_ppm", "固定整幅 X/Y 尺度偏差 (ppm)", (50, 100, 150, 250, 500, 1000, 2000)),
    ("local", "local_ppm", "局部 X/Y 尺度 1σ (ppm)", (100, 400, 1000, 2000)),
    ("tile_dx", "patch_x_mm", "单端横向贴装误差 1σ (mm)", (.05, .10, .25, .50, 1)),
    ("tile_dy", "patch_y_mm", "单端纵向贴装误差 1σ (mm)", (.10, .50, 1)),
    ("tile_rot", "patch_deg", "单端贴装转角 1σ (deg)", (.03, .10, .30)),
    ("marker", "marker_mm", "逐点独立印刷偏移 1σ (mm)", (.01, .025, .05, .10)),
    ("height", "height_mm", "固定纸面高于工件特征面 (mm)", (.10, .20, .50, 1)),
    ("lift", "lift_mm", "单端共模起伏 1σ (mm)", (.05, .20, .50, 1)),
    ("curl", "curl_mm", "局部二次翘曲幅值参数 1σ (mm)", (.05, .20, .50, 1, 2)),
):
    SWEEPS[key] = [
        (f"{key}_{value:g}", replace(REFERENCE, label=f"{label} = {value:g}",
                                     deterministic=key == "scale", **{field: value}), value)
        for value in values
    ]

IDS, NOMINAL = board_points()
DIMENSION_PAIRS = np.array([[2, 0], [3, 1], [3, 0], [2, 1], [1, 0], [3, 2]])


def layout(spec: Paper, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    blocks, bases = [], []
    global_scale = spec.global_ppm * 1e-6 * (
        np.ones(2) if spec.deterministic else rng.standard_normal(2))
    for patch in NOMINAL.reshape(2, 6, 3):
        center = patch[:, :2].mean(axis=0)
        xy = patch[:, :2] - center
        theta = np.deg2rad(spec.patch_deg * rng.standard_normal())
        c, s = np.cos(theta), np.sin(theta)
        affine = np.array([[c, -s], [s, c]]) @ np.diag(
            1 + spec.local_ppm * 1e-6 * rng.standard_normal(2))
        affine = np.diag(1 + global_scale) @ affine
        placed = xy @ affine.T + center * (1 + global_scale)
        placed += [spec.patch_x_mm, spec.patch_y_mm] * rng.standard_normal(2)
        placed += spec.marker_mm * rng.standard_normal((6, 2))
        lift = spec.lift_mm * rng.standard_normal()
        # Random quadratic direction avoids sampling a curl that is constant
        # at the two nominal y rows.
        angle = rng.uniform(0, 2 * np.pi)
        gradient = np.array([np.cos(angle)/75, np.sin(angle)/60])
        phase = xy @ gradient
        curvature = spec.curl_mm * rng.standard_normal()
        z = spec.height_mm + lift + curvature * phase**2
        blocks.extend(np.column_stack((placed, z)))
        bases.extend(np.concatenate((np.broadcast_to(affine, (6, 2, 2)),
                                     (2 * curvature * phase[:, None, None] *
                                      gradient[None, None, :])), axis=1))
    return np.array(blocks), np.array(bases)


def validation_objects(z: float) -> np.ndarray:
    cases = [(1900, 100, x, y, angle)
             for x, angle in ((-20, -1.5), (0, 0), (20, 1.5))
             for y in (-75, 0, 75)]
    cases.extend(((1830, 95, 0, 0, 0), (1960, 115, 0, 0, 0)))
    return np.array([
        move_points(np.array([[-length/2, -width/2, z], [-length/2, width/2, z],
                              [length/2, -width/2, z], [length/2, width/2, z]]),
                    (angle, x, y))
        for length, width, x, y, angle in cases
    ])


def measures(points: np.ndarray) -> np.ndarray:
    # Lower, upper, two diagonals, then the two local widths.
    return np.linalg.norm(points[..., DIMENSION_PAIRS[:, 0], :] -
                          points[..., DIMENSION_PAIRS[:, 1], :], axis=-1)


def fit_maps(observed: list, reference: np.ndarray) -> tuple[list, float]:
    maps, residuals = [], []
    for points, dst in zip(observed, reference[:, :2].reshape(2, -1, 2), strict=True):
        src = points.reshape(-1, 2)
        dst = np.tile(dst, (len(points), 1))
        matrix = fit_homography(src, dst)
        maps.append(matrix)
        residuals.extend(np.linalg.norm(transform_points(matrix, src) - dst, axis=1))
    return maps, float(np.sqrt(np.mean(np.square(residuals))))


def restore(maps: list, points: list) -> np.ndarray:
    return np.concatenate([
        transform_points(m, p.reshape(-1, 2)).reshape(p.shape)
        for m, p in zip(maps, points)
    ], axis=-2)


def metrics(maps: list, image_pts: list, repeats: list, truth: np.ndarray,
            rms: float) -> dict:
    recovered = restore(maps, image_pts)
    nominal, measured = measures(truth[..., :2]), measures(recovered)
    delta = measured - nominal
    run_repeats = measures(restore(maps, repeats))
    return {
        "long_mm": np.max(np.abs(delta[:, :4])),
        "width_mm": np.max(np.abs(delta[:, 4:])),
        "long_ppm": np.max(np.abs(delta[:, :4] / nominal[:, :4])) * 1e6,
        "position_range_mm": np.ptp(measured[:9, 0]),
        "length_delta_error_mm": abs(delta[-1, 0] - delta[-2, 0]),
        "repeat_sigma_mm": run_repeats[:, 0].std(ddof=1),
        "center_signed_mm": delta[4, 0],
        "corner_mm": np.max(np.linalg.norm(recovered - truth[..., :2], axis=-1)),
        "residual_mm": rms,
    }


def projected(camera, model, points, noise):
    pixels = camera.project(points.reshape(-1, 3))
    if not np.all(camera.visible(pixels, margin=5)):
        raise VisionError(f"{camera.name}: projected center/corner outside usable image")
    return image_coordinates(pixels + noise.reshape(-1, 2), model).reshape(noise.shape)


def geometric(spec, cameras, models, seed) -> dict:
    rng = np.random.default_rng(seed)
    actual, _ = layout(spec, rng)
    observed = [
        projected(camera, model, np.broadcast_to(p, (5, 6, 3)),
                  rng.normal(0, .05, (5, 6, 2)))
        for camera, model, p in zip(cameras, models, actual.reshape(2, 6, 3))
    ]
    maps, rms = fit_maps(observed, actual if spec.survey else NOMINAL)
    truth = validation_objects(spec.height_mm if spec.match_height else 0)
    coords, repeats = [], []
    for i, (camera, model) in enumerate(zip(cameras, models)):
        side = truth[:, 2*i:2*i+2]
        noise = rng.normal(0, .07, (len(truth), 2, 2))
        coords.append(projected(camera, model, side, noise))
        ref = np.broadcast_to(side[4], (10, 2, 3))
        repeats.append(projected(camera, model, ref, rng.normal(0, .07, (10, 2, 2))))
    return metrics(maps, coords, repeats, truth, rms)


def pixel_workpieces(cameras, models, z, seed, output=None):
    truth = validation_objects(z)
    points, repeats = [], []
    for i, (camera, model) in enumerate(zip(cameras, models)):
        detected = []
        for j, case in enumerate(np.concatenate((truth, np.repeat(truth[4:5], 5, axis=0)))):
            image = render_workpiece(camera, case, np.random.default_rng(seed+100+i*50+j),
                                     Imaging())
            features = detect_workpiece_features(image, model)
            detected.append((features.corners - model.principal) * [1, -1] / 1000)
            if output is not None and j == 4:
                overlay = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
                # Corners returned by the detector are in corrected pixels.
                corrected = cv2.cvtColor(undistorted_image(image, model), cv2.COLOR_GRAY2BGR)
                for corner in features.corners:
                    cv2.circle(corrected, tuple(np.rint(corner).astype(int)), 7, (0, 0, 255), 2)
                save_image(output/f"workpiece_{camera.name}.png", np.hstack((overlay, corrected)))
        points.append(np.array(detected[:len(truth)]))
        repeats.append(np.array(detected[len(truth):]))
    return points, repeats, truth


def pixel_trial(spec, cameras, models, seed, data, output=None):
    actual, bases = layout(spec, np.random.default_rng(seed))
    evidence = []
    observations = [[], []]
    for k in range(5):
        for i, (camera, model) in enumerate(zip(cameras, models)):
            image = render_fixture(
                camera, Fixture(6, .25, 20), np.random.default_rng(seed+2*k+i+1),
                Imaging(blur_px=spec.blur_px, noise_gray=spec.noise_gray),
                rotation_deg=seed % 360, marker_data=(IDS, actual),
                marker_bases=bases, ink_gray=spec.ink_gray,
            )
            marks, rejected = detect_markers(image)
            decoded = {m.identifier: m for m in marks}
            ids = IDS[6*i:6*i+6]
            if set(decoded) != set(ids) or len(decoded) != len(marks) or rejected:
                raise VisionError(f"{camera.name} exposure {k}: IDs={list(decoded)}; {rejected}")
            verify_marker_handedness(marks)
            pixels = np.array([decoded[j].ellipse_center for j in ids])
            truth_px = camera.project(actual[6*i:6*i+6])
            if np.max(np.linalg.norm(pixels-truth_px, axis=-1)) > 3:
                raise VisionError(f"{camera.name} exposure {k}: decoded ID at wrong location")
            observations[i].append(image_coordinates(pixels, model))
            evidence.extend(np.linalg.norm(pixels - truth_px, axis=-1))
            if output is not None and k == 0:
                overlay = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
                for number, point in zip(ids, pixels):
                    cv2.circle(overlay, tuple(np.rint(point).astype(int)), 5, (0, 0, 255), 1)
                    cv2.putText(overlay, str(number), tuple(np.rint(point+[10, -12]).astype(int)),
                                cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 0, 255), 2)
                save_image(output/f"board_{camera.name}.png", overlay)
    maps, rms = fit_maps([np.array(v) for v in observations],
                         actual if spec.survey else NOMINAL)
    result = metrics(maps, *data, rms)
    return {**result, "center_error_px_p95": float(np.percentile(evidence, 95))}


FIELDS = ("long_mm", "width_mm", "long_ppm", "position_range_mm",
          "length_delta_error_mm", "repeat_sigma_mm", "corner_mm", "residual_mm")


def summarize(rows, spec, key, tilt, correction):
    result = dict(scenario=key, label=spec.label, tilt_deg=tilt, correction=correction,
                  trials=len(rows))
    for field in FIELDS:
        result[field+"_p95"] = float(np.percentile([r[field] for r in rows], 95))
    result["long_mm_median"] = float(np.median([r["long_mm"] for r in rows]))
    result["long_mm_max"] = max(r["long_mm"] for r in rows)
    result["center_signed_mean_mm"] = float(np.mean([r["center_signed_mm"] for r in rows]))
    result["over_0p30_pct"] = float(100*np.mean([r["long_mm"] > .30 for r in rows]))
    result["low_residual_but_over_0p30_pct"] = float(100*np.mean([
        r["long_mm"] > .30 and r["residual_mm"] <= .10 for r in rows
    ]))
    return result


def plot(output, primary, sensitivity):
    x = np.arange(len(primary))
    fig, ax = plt.subplots(figsize=(12, 4.6), layout="constrained")
    for i, (field, label) in enumerate((
        ("long_mm", "Absolute long / diagonal"),
        ("width_mm", "Absolute local width"),
        ("position_range_mm", "Same part, different positions"),
        ("length_delta_error_mm", "Difference between two parts"),
        ("repeat_sigma_mm", "Repeatability (1 sigma)"),
    )):
        ax.bar(x+(i-2)*.15, [r[field+"_p95"] for r in primary], width=.15, label=label)
    ax.axhline(.30, ls="--", color="red", label="0.30 mm reference")
    ax.set(xticks=x, xticklabels=[r["scenario"] for r in primary],
           ylabel="P95 (mm)", yscale="log")
    ax.tick_params(axis="x", rotation=15)
    ax.legend(ncols=2)
    fig.savefig(output/"precision.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(3, 3, figsize=(12, 9), layout="constrained")
    for ax, (key, results) in zip(axes.flat, sensitivity.items()):
        ax.plot([r["level"] for r in results], [r["long_mm_p95"] for r in results],
                "o-", label="long abs.")
        ax.plot([r["level"] for r in results], [r["position_range_mm_p95"] for r in results],
                "s--", label="same part range")
        ax.axhline(.30, ls=":", color="red")
        ax.set(title=key, ylabel="P95 (mm)")
    axes.flat[0].legend()
    fig.savefig(output/"sensitivity.png", dpi=150)
    plt.close(fig)


def write_report(output, report):
    def table(headers, rows):
        def cell(value):
            if value is None:
                return "—"
            if isinstance(value, (float, np.floating)):
                return f"{value:.4f}"
            return escape(str(value))
        return ("<table><thead><tr>" + "".join(f"<th>{escape(h)}</th>" for h in headers)
                + "</tr></thead><tbody>" + "".join(
                    "<tr>" + "".join(f"<td>{cell(v)}</td>" for v in row) + "</tr>"
                    for row in rows) + "</tbody></table>")

    h = ("长边/对角绝对", "局部宽度绝对", "长尺寸误差 ppm", "同件换位极差",
         "两件差值误差", "固定位置重复 1σ", "角点位置绝对", "拟合 RMS")
    primary = report["conditions"]
    result = table(("方案", "倾角", "校正系数比例", *h, "超 0.30 mm (%)",
                    "RMS ≤0.10 且超 0.30 mm (%)"),
                   [(r["label"], r["tilt_deg"], r["correction"],
                     *(r[k+"_p95"] for k in FIELDS),
                     r["over_0p30_pct"], r["low_residual_but_over_0p30_pct"]) for r in primary])
    sensitivity = table(("因素", *h), [
        (r["label"], *(r[k+"_p95"] for k in FIELDS))
        for rows in report["sweeps"].values() for r in rows
    ])
    settings = table(("方案", "全局 ppm", "局部 ppm", "贴装 X/Y mm", "贴装 °",
                      "逐点 mm", "面高 mm", "端高 mm", "曲率幅值 mm", "真值 XY", "同高"),
                     [(s.label, s.global_ppm, s.local_ppm, f"{s.patch_x_mm}/{s.patch_y_mm}",
                       s.patch_deg, s.marker_mm, s.height_mm, s.lift_mm, s.curl_mm,
                       s.survey, s.match_height) for s in PRIMARY.values()])
    pixel = table(("场景", "倾角", "编号", *h[:2], *h[3:], "圆心误差 P95 px", "状态"),
                  [(p["label"], p["tilt_deg"], p["batch"],
                    *(p.get(k, "—") for k in (*FIELDS[:2], *FIELDS[3:], "center_error_px_p95")),
                    p["status"]) for p in report["pixel"]])
    pictures = "".join(
        f'<figure><img src="{p.relative_to(output).as_posix()}"><figcaption>{p.parent.name} · '
        f'{p.stem}</figcaption></figure>' for p in sorted(output.glob("examples/*/*.png")))
    main = {r["scenario"]: r for r in primary if r["tilt_deg"] == 1 and r["correction"] == 1}
    absolute = [main[k]["long_mm_p95"] for k in ("ideal", "bonded", "tiled", "loose", "tiled_survey")]
    decoded_count = sum(p["status"] == "成功" for p in report["pixel"])
    text = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>纸质标定板双相机测量仿真</title>
<style>body{{font:16px/1.6 system-ui,sans-serif;margin:2em;color:#182331}}
table{{border-collapse:collapse;font-size:14px}}td,th{{border:1px solid #ccd4dd;padding:5px 9px}}
th{{background:#eef3f9}}img{{max-width:min(100%,1100px)}}figure{{display:inline-block;margin:.6em}}
figure img{{max-width:min(42vw,600px)}}</style>
<h1>纸质标定板：双相机绝对精度与相对精度</h1>
<p><b>结论：</b>纸作为编码载体，两端实际坐标由背板或装配计量建立。
在每台相机相向 1°、畸变充分校正时，理想平板、整幅印刷硬背板、定位拼贴、手工拼贴的长尺寸最坏误差 P95 分别为
{absolute[0]:.3f}、{absolute[1]:.3f}、{absolute[2]:.3f}、{absolute[3]:.3f} mm。
定位拼贴在精确检定 XY、校准面与特征面标称同高后，降至 {absolute[4]:.3f} mm，
局部宽度为 {main["tiled_survey"]["width_mm_p95"]:.3f} mm，长尺寸与宽度分别评价。
固定位置重复测量对这类静态系统误差不敏感。</p>
<p>2 m 相机间距、550 mm 工作距离、1280×1024、每端 6 个直径 20 mm 编码环、150×120 mm 点阵、5 次静态曝光。
两端名义中心相距 1790 mm，相机中心相距 2000 mm。每种条件 {report['trials']} 块模拟标定板。验证工件包括：
同一 1900×100 mm 件在九个位置及角度、另有 1830×95 和 1960×115 mm 两件。所有条件使用同一视野与匹配的随机种子。</p>
<p><b>绝对精度</b>：每批先取这 11 个场景中各长边及两对角线的最坏绝对误差（宽度另计），再跨批取 P95。
ppm 按最大 |误差|/真值 × 10⁶ 计算。角点位置按公共标定坐标系评价。
<b>相对精度</b>：同一件换位看下长边极差；两件比差看测得下长边之差相对真实 130 mm 差值的误差；固定位置下长边看同次标定后
10 次独立采集的样本标准差。几何表后三项分别跨批取 P95。除注明外单位为 mm。</p>
<h2>纸板模型与综合结果</h2>
<p>全局变形作用于两端间的整个距离；局部应变绕单张纸中心作用，不会复制成 2 m 的统一尺度误差。
各随机输入为零均值高斯的 1σ 压力测试假设，并非实测纸张/打印机公差。固定面高为偏置；端高及二次翘曲跨批随机。
逐点印刷、贴装和翘曲在 5 张照片之间不变；几何层圆心和工件角点噪声分别为 0.05 px、0.07 px / 轴 / 次。
同高仅去除共同平面高度差，真值 XY 是“装好后精确测得每个中心”的理想对照，不包含实物检定不确定度。
校正系数比例 0.8 表示使用真值的 80%。</p>
{settings}{result}<p><img src="precision.png" alt="主要精度指标"></p>
<h2>单因素扫描（相向 1°、充分校正）</h2>
<p>整幅尺度为固定正向偏差，面高为固定正向偏置，其余扫描值为 1σ；其他条件回到理想基线。
横向拼贴输入是每端 1σ，两端独立误差的差为 √2 倍单端 1σ。</p>
{sensitivity}<p><img src="sensitivity.png" alt="单因素精度曲线"></p>
<h2>像素链路：实渲染、解码与找边</h2>
<p>各纸面圆环用局部切平面投影，保留纸面应变、倾斜、镜头畸变、模糊、灰度噪声与墨色对比变化；
工件从灰度轮廓提取边，再由直线交点测量。表中每行是一次渲染标定（5 次曝光），
固定位置重复 σ 来自 5 幅独立噪声图像。共 {decoded_count}/{len(report["pixel"])} 批成功；
手工贴装场景同时设置了较浅墨色和较大模糊。像素样本提供检测、测量和结果图；
清晰度、模糊和灰度噪声按场景配置生成。</p>
{pixel}{pictures}
<h2>现场使用边界</h2>
<p>每端各放一张纸但不建立已知物理跨距和相对方向，无法仅靠无重叠图像得到可信的绝对长尺寸；
这里的拼贴模拟由背板或工装提供名义跨距。统一缩放、端间错位和面高差通过独立尺寸验证。
以 ~1.9 m 工件为例，全幅 100 ppm 就约为 0.19 mm；0.30 mm 对应的 158 ppm 是只给尺度这一项的理论预算，
若目标为 0.30 mm，用独立计量核验装板后的跨距、端间方向和共面性；
再用独立长件在中心与边缘至少各验一处，两端各用独立宽度件核验局部尺度。
建议用实际打印机、纸张、胶层和现场环境复测，并在重贴或环境变化后复验；本模型没有实测温湿度时序或胶层蠕变。</p>
<p><a href="statistics.csv">汇总 CSV</a> · <a href="trials.csv">逐批 CSV</a> ·
<a href="pixel.csv">像素结果 CSV</a> · <a href="report.json">JSON（含参数）</a></p></html>"""
    (output/"report.html").write_text(text, encoding="utf-8")


def run(output: Path, trials: int, pixel_batches: int, seed: int):
    if trials < 2 or pixel_batches < 1 or seed < 0:
        raise ValueError("Require trials >= 2, pixel-batches >= 1, and seed >= 0")
    cv2.setNumThreads(1)
    output.mkdir(parents=True, exist_ok=True)
    records, conditions, sensitivity, pixels = [], [], {}, []

    def evaluate(key, spec, tilt, correction):
        cameras = cameras_at_tilt(tilt)
        models = tuple(estimator_camera(c, correction) for c in cameras)
        rows = [geometric(spec, cameras, models, seed+j) for j in range(trials)]
        records.extend(dict(scenario=key, tilt_deg=tilt, correction=correction,
                            batch=j, **r) for j, r in enumerate(rows))
        return summarize(rows, spec, key, tilt, correction)

    for tilt, correction in ((0, 1), (1, 1), (3, 1), (1, .8)):
        for key, spec in PRIMARY.items():
            conditions.append(evaluate(key, spec, tilt, correction))
    for factor, cases in SWEEPS.items():
        sensitivity[factor] = [dict(evaluate(key, spec, 1, 1), level=level)
                               for key, spec, level in cases]

    for tilt in (0, 1):
        cameras = cameras_at_tilt(tilt)
        models = tuple(estimator_camera(c, 1) for c in cameras)
        for j in range(pixel_batches):
            shot_seed = seed + trials + 800*j
            workpieces, failures = {}, {}
            for key, spec in PRIMARY.items():
                z = spec.height_mm if spec.match_height else 0.0
                row = dict(scenario=key, label=spec.label, tilt_deg=tilt, batch=j)
                example = output/"examples"/f"{key}_{tilt}deg" if j == 0 else None
                if example is not None:
                    example.mkdir(parents=True, exist_ok=True)
                try:
                    evidence = output/"examples"/f"workpieces_{tilt}deg" if j == 0 and z == 0 else None
                    if z not in workpieces and z not in failures:
                        if evidence is not None:
                            evidence.mkdir(parents=True, exist_ok=True)
                        try:
                            workpieces[z] = pixel_workpieces(cameras, models, z, shot_seed, evidence)
                        except VisionError as exc:
                            failures[z] = str(exc)
                    if z in failures:
                        raise VisionError(f"Workpiece detection: {failures[z]}")
                    row.update(pixel_trial(spec, cameras, models, shot_seed, workpieces[z], example))
                    row["status"] = "成功"
                except VisionError as exc:
                    row.update({k: None for k in (*FIELDS, "center_signed_mm", "center_error_px_p95")})
                    row["status"] = str(exc)
                pixels.append(row)
    selected = [r for r in conditions if r["tilt_deg"] == 1 and r["correction"] == 1]
    plot(output, selected, sensitivity)
    report = dict(trials=trials, pixel_batches=pixel_batches, seed=seed,
                  parameters={k: asdict(s) for k, s in PRIMARY.items()},
                  sweep_parameters={key: asdict(s) for cases in SWEEPS.values() for key, s, _ in cases},
                  conditions=conditions, sweeps=sensitivity, pixel=pixels)
    (output/"report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(output/"statistics.csv", conditions)
    write_csv(output/"trials.csv", records)
    write_csv(output/"pixel.csv", pixels)
    write_report(output, report)
    print(f"{len(records)} geometry trials; "
          f"{sum(r['status'] == '成功' for r in pixels)}/{len(pixels)} pixel runs; {output / 'report.html'}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("paper_output"))
    parser.add_argument("--trials", type=int, default=600)
    parser.add_argument("--pixel-batches", type=int, default=3)
    parser.add_argument("--seed", type=int, default=76120)
    options = parser.parse_args()
    run(options.output, options.trials, options.pixel_batches, options.seed)
