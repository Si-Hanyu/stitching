"""Image-driven, unknown-motion collinear ruler calibration of two fixed cameras."""

from __future__ import annotations

import argparse
import html
import json
from dataclasses import replace
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares

from image_simulation import (
    Imaging, VisionError, detect_markers, detect_workpiece_features, estimator_camera,
    render_fixture, render_workpiece, save_image, undistort_pixels, undistorted_image,
    verify_marker_handedness, draw_marker_orientation, CODEBOOK_VERSION,
)
from main import Camera, Fixture, dimensions, make_camera, write_csv


def ruler() -> tuple[np.ndarray, np.ndarray]:
    # One physical line, one surveyed ruler coordinate system, no 2D fiducials.
    x = np.concatenate((np.arange(-970, -819, 30), np.arange(820, 971, 30))).astype(float)
    return np.arange(1, 13), np.column_stack((x, np.zeros(12), np.zeros(12)))


def cameras_at_tilt(angle_deg: float, mode: str = "opposed") -> tuple[Camera, Camera]:
    if mode not in ("opposed", "B_only"):
        raise ValueError("Unknown camera tilt mode")
    cameras = []
    for name, x, sign in (("A", -1000, 1), ("B", 1000, -1)):
        angle = 0 if mode == "B_only" and name == "A" else angle_deg
        base = make_camera(name, [x, 0, 550],
                           [x + sign * 550 * np.tan(np.deg2rad(angle)), 0, 0])
        cameras.append(replace(base, focal_px=1600, width=1280, height=1024))
    return cameras[0], cameras[1]


def move_points(points: np.ndarray, pose: tuple[float, float, float]) -> np.ndarray:
    angle, x, y = pose
    c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    result = points.copy()
    result[:, :2] = points[:, :2] @ np.array([[c, s], [-s, c]]) + [x, y]
    return result


def similarity(parameters: np.ndarray, pixels: np.ndarray) -> np.ndarray:
    a, b, x, y = parameters
    return pixels @ np.array([[a, b], [-b, a]]) + [x, y]


def fit_similarity(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    matrix = np.zeros((2 * len(source), 4))
    matrix[0::2] = np.column_stack((source[:, 0], -source[:, 1], np.ones(len(source)),
                                    np.zeros(len(source))))
    matrix[1::2] = np.column_stack((source[:, 1], source[:, 0], np.zeros(len(source)),
                                    np.ones(len(source))))
    solution, _, rank, _ = np.linalg.lstsq(matrix, target.ravel(), rcond=None)
    if rank != 4:
        raise VisionError("Insufficient independent ruler coordinates")
    return solution


def image_coordinates(pixels: np.ndarray, model: Camera) -> np.ndarray:
    # Pixel callers verify front-face handedness from the decoded ring first.
    # Center-only analytic callers must supply that convention explicitly.
    return (undistort_pixels(model, pixels) - model.principal) * [1, -1] / 1000


def solve_ruler(observations: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
                models: tuple[Camera, Camera], reference: dict[int, float]) -> dict:
    """Only decoded pixels, camera correction models, and 1D ruler coordinates enter."""
    count = len(observations)
    if count < 1:
        raise VisionError("At least one simultaneous two-camera ruler capture required")
    by_pose = []
    for ids_a, pixels_a, packed_b in observations:
        # B is packed as [id,u,v], keeping each exposure explicitly paired.
        ids_b, pixels_b = packed_b[:, 0].astype(int), packed_b[:, 1:]
        pose_data = []
        for ids, pixels, model in zip((ids_a, ids_b), (pixels_a, pixels_b), models):
            if len(ids) < 3 or len(np.unique(ids)) != len(ids):
                raise VisionError("Each camera needs at least 3 unique decoded ruler IDs per exposure")
            if any(int(i) not in reference for i in ids):
                raise VisionError("Unknown ruler ID")
            t = np.array([reference[int(i)] for i in ids])
            if np.ptp(t) < 50:
                raise VisionError("Ruler coordinate span too small")
            pose_data.append((image_coordinates(pixels, model), t))
        if np.intersect1d(ids_a, ids_b).size:
            raise VisionError("This experiment expects disjoint visible ruler IDs")
        by_pose.append(pose_data)
    initial_maps = [fit_similarity(pixels, np.column_stack((t, np.zeros(len(t)))))
                    for pixels, t in by_pose[0]]
    initial_poses = []
    for data in by_pose[1:]:
        target = np.vstack([similarity(initial_maps[i], pixels)
                            for i, (pixels, _) in enumerate(data)])
        t = np.concatenate([t for _, t in data])
        line = fit_similarity(np.column_stack((t, np.zeros(len(t)))), target)
        initial_poses.extend([np.arctan2(line[1], line[0]), line[2], line[3]])
    initial = np.concatenate((*initial_maps, initial_poses))

    def residual(parameters: np.ndarray) -> np.ndarray:
        result = []
        for pose_index, data in enumerate(by_pose):
            angle, x, y = (0, 0, 0) if pose_index == 0 else parameters[
                8 + 3*(pose_index-1): 11 + 3*(pose_index-1)
            ]
            for camera_index, (pixels, t) in enumerate(data):
                expected = np.column_stack((t*np.cos(angle)+x, t*np.sin(angle)+y))
                predicted = similarity(parameters[4*camera_index:4*camera_index+4], pixels)
                result.extend((predicted - expected).ravel())
        return np.array(result)

    result = least_squares(residual, initial, x_scale="jac", max_nfev=300,
                           ftol=1e-10, xtol=1e-10, gtol=1e-10)
    rank = np.linalg.matrix_rank(result.jac, tol=1e-7)
    if not result.success or rank < len(result.x):
        raise VisionError(f"Unobservable or nonconvergent ruler fit: rank {rank}/{len(result.x)}")
    return {
        "maps": result.x[:8].reshape(2, 4).tolist(),
        "estimated_relative_poses": [
            {"angle_deg": float(np.rad2deg(a)), "x_mm": float(x), "y_mm": float(y)}
            for a, x, y in result.x[8:].reshape(-1, 3)
        ],
        "gauge": "First ruler pose is the world frame; known handedness, positive similarity scale",
        "residual_rms_mm": float(np.sqrt(np.mean(result.fun**2))),
        "jacobian_rank": int(rank), "unknowns": len(result.x),
    }


POSES = ((0, 0, 0), (1.5, 5, 50), (-1.5, -5, -50), (0.8, -8, 25), (-0.8, 8, -25))


def trial(seed: int, tilt: float, captures: int, output: Path | None = None,
          distortion_factor: float = 1, tilt_mode: str = "opposed") -> dict:
    cameras = cameras_at_tilt(tilt, tilt_mode)
    models = tuple(estimator_camera(camera, distortion_factor) for camera in cameras)
    ids, points = ruler()
    reference = dict(zip(ids.tolist(), points[:, 0].tolist()))
    observations, decode_logs = [], []
    for pose_index, pose in enumerate(POSES[:captures]):
        moved = move_points(points, pose)
        data = []
        for camera_index, camera in enumerate(cameras):
            rng = np.random.default_rng(seed*100 + pose_index*2 + camera_index)
            image = render_fixture(
                camera, Fixture(6, 0.25, 20), rng, Imaging(), rotation_deg=seed*13,
                marker_data=(ids, moved),
            )
            markers, rejected = detect_markers(image)
            verify_marker_handedness(markers)
            expected = ids[:6] if camera_index == 0 else ids[6:]
            detected_ids = np.array([m.identifier for m in markers])
            pixels = np.array([m.ellipse_center for m in markers])
            if set(detected_ids) != set(expected):
                raise VisionError(f"{camera.name}: wrong/missing decoded IDs: {detected_ids}; {rejected}")
            # Evaluate ID-to-location association without feeding truth to the fit.
            actual = camera.project(moved[detected_ids-1])
            if np.linalg.norm(actual-pixels, axis=1).max() > 3:
                raise VisionError("Decoded IDs do not agree with image locations")
            data.append((detected_ids, pixels))
            decode_logs.append({"pose": pose_index, "camera": camera.name,
                                "ids": detected_ids.tolist(), "rejections": rejected,
                                "orientations": [
                                    {"id":m.identifier,"image_angle_deg":m.orientation_deg,
                                     "is_mirrored":m.is_mirrored,
                                     "direction_margin_bits":m.direction_margin_bits}
                                    for m in markers
                                ]})
            if output is not None:
                save_image(output / f"ruler_{pose_index}_{camera.name}.png", image)
                color = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
                for marker in markers:
                    cv2.putText(color, str(marker.identifier),
                                tuple(np.rint(marker.ellipse_center+[0,-15]).astype(int)),
                                cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 255), 1)
                    draw_marker_orientation(color,marker)
                save_image(output / f"decoded_{pose_index}_{camera.name}.png", color)
        observations.append((data[0][0], data[0][1],
                             np.column_stack((data[1][0], data[1][1]))))
    calibration = solve_ruler(observations, models, reference)
    # Independent workpieces off the calibration line, with multiple positions.
    measurements = []
    for placement, y in enumerate((-55, 0, 55)):
        truth = np.array([[-950, -55+y, 0], [-950, 55+y, 0],
                          [950, -55+y, 0], [950, 55+y, 0]], dtype=float)
        recovered = []
        for index, (camera, model) in enumerate(zip(cameras, models)):
            image = render_workpiece(camera, truth,
                                     np.random.default_rng(seed*100+80+placement*2+index), Imaging())
            detection = detect_workpiece_features(image, model)
            recovered.append(similarity(
                np.array(calibration["maps"][index]),
                (detection.corners - model.principal) * [1, -1] / 1000,
            ))
            if output is not None:
                save_image(output / f"workpiece_{placement}_{camera.name}.png", image)
                color = cv2.cvtColor(undistorted_image(image, model), cv2.COLOR_GRAY2BGR)
                for corner in detection.corners:
                    cv2.drawMarker(color, tuple(np.rint(corner).astype(int)), (0,0,255),
                                   cv2.MARKER_CROSS, 18, 1)
                save_image(output / f"edges_{placement}_{camera.name}.png", color)
        recovered = np.vstack(recovered)
        actual = dimensions(truth[:, :2])
        measured = dimensions(recovered)
        errors = {name: measured[name]-actual[name] for name in actual}
        measurements.append({"placement_y_mm": y, "truth_mm": actual,
                             "measured_mm": measured, "errors_mm": errors,
                             "max_abs_error_mm": max(abs(v) for v in errors.values())})
    return {"seed": seed, "codebook_version":CODEBOOK_VERSION,
            "tilt_deg": tilt, "captures": captures, "calibration": calibration,
            "decode_logs": decode_logs, "measurements": measurements,
            "worst_dimension_error_mm": max(m["max_abs_error_mm"] for m in measurements)}


def summary_rows(records: list[dict]) -> list[dict]:
    rows = []
    keys = list(dict.fromkeys((r["tilt_deg"], r["captures"], r["distortion_factor"],
                              r.get("tilt_mode", "opposed")) for r in records))
    for tilt, captures, factor, mode in keys:
        selected = [r for r in records if (r["tilt_deg"],r["captures"],r["distortion_factor"],
                                           r.get("tilt_mode","opposed"))
                    == (tilt,captures,factor,mode)]
        good = [r for r in selected if r["status"] == "success"]
        worst = np.array([r["result"]["worst_dimension_error_mm"] for r in good])
        rows.append({
            "tilt_deg": tilt, "captures": captures, "distortion_factor": factor,
            "tilt_mode": mode,
            "attempted": len(selected), "succeeded": len(good), "failed": len(selected)-len(good),
            "p95_worst_abs_mm": float(np.percentile(worst,95)) if len(worst) else None,
            "max_abs_mm": float(worst.max()) if len(worst) else None,
            "mean_fit_rms_mm": float(np.mean([r["result"]["calibration"]["residual_rms_mm"]
                                             for r in good])) if good else None,
        })
    return rows


def report_images(output: Path, records: list[dict], rows: list[dict]) -> None:
    fig, axes = plt.subplots(1,2,figsize=(13,5))
    for captures in (1,5):
        selected=[r for r in rows if r["captures"]==captures and r["distortion_factor"]==1
                  and r["tilt_mode"]=="opposed"]
        axes[0].plot([r["tilt_deg"] for r in selected],
                     [r["p95_worst_abs_mm"] if r["p95_worst_abs_mm"] is not None else np.nan
                      for r in selected], "o-", label=f"{captures} ruler poses")
    asymmetric=[r for r in rows if r["tilt_mode"]=="B_only"]
    if asymmetric:
        axes[0].plot([r["tilt_deg"] for r in asymmetric],
                     [r["p95_worst_abs_mm"] for r in asymmetric], "s--",
                     label="5 poses, only B tilted")
    axes[0].axhline(.3,color="red",linestyle="--",label="0.3 mm reference")
    axes[0].set(xlabel="Installed tilt per camera (deg)",ylabel="P95 worst dimension error (mm)",
                title="Similarity model; no known ruler motion")
    axes[0].legend()
    axes[0].grid(alpha=.3)
    ids, points = ruler()
    for pose in POSES:
        moved=move_points(points,pose)
        axes[1].plot(moved[:,0],moved[:,1],"o-",markersize=3,label=str(pose))
    axes[1].set(xlabel="X (mm)",ylabel="Y (mm)",title="One collinear ruler, five separate placements")
    axes[1].legend(fontsize=7,loc="upper center",bbox_to_anchor=(.5,2.1),ncol=2)
    axes[1].set_aspect("equal")
    fig.tight_layout()
    fig.savefig(output/"accuracy.png",dpi=160)
    plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(13,7))
    for ax,path in zip(axes.flat,(
        "example/decoded_0_A.png","example/decoded_0_B.png","example/decoded_1_A.png",
        "example/edges_0_A.png","example/edges_0_B.png","example/edges_2_B.png",
    )):
        image=cv2.imread(str(output/path))
        if image is None:
            raise OSError(f"Missing report image {path}")
        ax.imshow(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
        ax.set_title(path.replace("example/",""),fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(output/"image_results.png",dpi=160)
    plt.close(fig)


def write_report(output: Path, report: dict) -> None:
    rows=report["statistics"]
    frontal_single=next(r for r in rows if r["tilt_deg"]==0 and r["captures"]==1
                         and r["distortion_factor"]==1)
    frontal_multi=next(r for r in rows if r["tilt_deg"]==0 and r["captures"]==5
                        and r["distortion_factor"]==1)
    summarize_result=(
        f'正对、准确畸变校正条件下，单次摆放的最坏尺寸误差 P95 为 '
        f'{frontal_single["p95_worst_abs_mm"]:.5f} mm，五次摆放为 '
        f'{frontal_multi["p95_worst_abs_mm"]:.5f} mm；五次的最大值为 '
        f'{frontal_multi["max_abs_mm"]:.5f} mm。'
    ) if frontal_single["p95_worst_abs_mm"] is not None and frontal_multi["p95_worst_abs_mm"] is not None else (
        "正对组存在无法完成的测量，请检查失败记录，不输出成功结论。"
    )
    table="".join("<tr>"+"".join(f"<td>{html.escape(str(v))}</td>" for v in (
        r["tilt_deg"],r["tilt_mode"],r["captures"],r["distortion_factor"],
        f'{r["succeeded"]}/{r["attempted"]}',
        *(f'{r[k]:.5f}' if r[k] is not None else "—"
          for k in ("mean_fit_rms_mm","p95_worst_abs_mm","max_abs_mm")),
    ))+"</tr>" for r in rows)
    failures=[r for r in report["trials"] if r["status"]!="success"]
    text=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>一维编码标尺多位置双相机测量验证</title>
<style>body{{font-family:Arial,"Microsoft YaHei";max-width:1150px;margin:30px auto;line-height:1.8}}
td,th{{border:1px solid #bbb;padding:6px}}table{{border-collapse:collapse}}img{{max-width:100%}}
.note{{background:#fff1cc;padding:15px}}</style>
<h1>正对＋共线编码标尺＋平面内多次移动：像素级验证</h1>
<h2>本次结论</h2><p><b>{summarize_result}</b></p>
<p>在正对、横纵比例和图像方向已知的条件下，单排尺可以完成平面尺寸测量。
两台相机分别拍摄同一根尺的一段，尺在每组双相机拍摄期间保持静止。
程序由图像估计尺的移动量，并计算两台相机到公共平面的映射。</p>
<h2>实验条件</h2><ul>
<li>相机中心横向间距 2000 mm，工作距离 550 mm，分辨率 1280×1024；
数学焦距设为 1600 px，正对无畸变名义视场 440×352 mm，两侧分别观察工件两端。</li>
<li>尺物理长度 2000 mm，全部圆心共线，两端各 6 个直径 20 mm 的实验圆环；
30 mm 点距，坐标区间 [-970,-820]、[820,970] mm。</li>
<li>五次摆放：{html.escape(str(POSES))}，分别为角度(°)、X 平移(mm)、Y 平移(mm)。
首位置定义公共坐标系，其他位置由图像联合估计，不向求解器传入移动量。</li>
<li>标尺与工件均在 Z=0，图像含畸变、0.8 px 模糊、1.5 灰度级噪声、3倍超采样。
圆环 ID 和圆心从像素检测；工件边缘也从像素检测。
仅使用椭圆中心而非已知圆径约束，避免暗中利用圆周的二维信息。</li>
<li>已知图像轴手性及横纵比例，主模型为正对条件下的二维相似变换。
联合求两台相机各4个映射参数和后续每次尺的3个位姿参数。
首尺位姿固定消除坐标规范自由度，检查雅可比满秩。</li>
<li>待测件为 1900×110 mm，无标记矩形，在 Y=-55、0、55 mm 三处独立测量，
检验上下边、对角线和轴向跨度。端点不都落在首条标尺直线上。</li>
<li>每条件 {report["trials_per_case"]} 次独立标定批次；每批3次工件测量。
统计先取该批所有位置和尺寸的最大绝对误差，再跨批取 P95。</li>
<li>倾角取 0°、0.1°、0.5°、1°、3°，两台各相向转动并重新采尺图，
各组使用相似模型拟合，比较倾斜造成的尺寸偏差。</li>
<li>distortion_factor=1 表示准确畸变参数，0.95 表示校正系数为真值的95%。</li></ul>
<h2>结果统计</h2><p>各组失败次数合计为 {len(failures)} 次。</p>
<table><tr><th>倾角 °</th><th>倾斜方式</th><th>尺摆放数</th><th>校正系数比例</th><th>成功/尝试</th>
<th>平均拟合RMS mm</th><th>最坏尺寸误差P95 mm</th><th>最大 mm</th></tr>{table}</table>
<img src="accuracy.png"><h2>真实像素检测结果（合成图）</h2><img src="image_results.png">
<h2>结果分析</h2><div class="note">
<p>正对条件下，一次共线观测可确定相似映射。多位置采集增加观察范围与重复观测，
尺线外的工件尺寸用于检查横向映射。</p>
<p>相似模型使用已知横纵比例。opposed 表示两相机相向同角度倾斜，B_only 表示相机 B 倾斜。
不同工件位置、方向和相机布置共同影响尺寸偏差。</p></div>
<p><a href="statistics.csv">统计 CSV</a> · <a href="report.json">全部原始结果</a></p>
<pre>.\\.venv\\Scripts\\python.exe ruler_experiment.py --trials {report["trials_per_case"]}</pre></html>"""
    (output/"report.html").write_text(text,encoding="utf-8")


def run(output: Path, trials: int = 20) -> dict:
    if trials<2:
        raise ValueError("At least two independent trials required")
    output.mkdir(parents=True,exist_ok=True)
    records=[]
    settings=[(angle,captures,1.0,"opposed") for angle in (0,.1,.5,1,3) for captures in (1,5)]
    settings += [(0,5,.95,"opposed"),(1,5,1.0,"B_only"),(3,5,1.0,"B_only")]
    for tilt,captures,factor,mode in settings:
        print(f"tilt={tilt}, mode={mode}, ruler poses={captures}, distortion factor={factor}",flush=True)
        for index in range(trials):
            record={"tilt_deg":tilt,"captures":captures,"distortion_factor":factor,
                    "tilt_mode":mode,
                    "seed":110000+index,"status":"success"}
            try:
                record["result"]=trial(record["seed"],tilt,captures,distortion_factor=factor,
                                       tilt_mode=mode)
            except VisionError as error:
                record.update(status="failed",failure_reason=str(error))
            records.append(record)
    report={"trials_per_case":trials,"codebook_version":CODEBOOK_VERSION,
            "statistics":summary_rows(records),"trials":records,
            "ruler_coordinates_mm":ruler()[1].tolist(),"ruler_poses_for_renderer_only":POSES,
            "camera_configurations": [
                {"tilt_deg":angle,"mode":mode,"cameras":[
                    {"name":c.name,"center_mm":c.center.tolist(),"rotation":c.rotation.tolist(),
                     "focal_px":c.focal_px,"width":c.width,"height":c.height,
                     "distortion":list(c.distortion)} for c in cameras_at_tilt(angle,mode)
                ]} for angle,mode in dict.fromkeys((a,m) for a,_,_,m in settings)
            ]}
    (output/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    write_csv(output/"statistics.csv",report["statistics"])
    example=output/"example"
    example.mkdir(exist_ok=True)
    trial(110000,0,5,example)
    report_images(output,records,report["statistics"])
    write_report(output,report)
    print(f"Report: {(output/'report.html').resolve()}")
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials",type=int,default=20)
    parser.add_argument("--output",type=Path,default=Path("ruler_output"))
    args=parser.parse_args()
    run(args.output,args.trials)
