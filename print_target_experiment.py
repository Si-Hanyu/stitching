"""Paired plain-dot and checkerboard imaging plus a paper-print error budget."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from html import escape
import json
from pathlib import Path

import cv2
import numpy as np
from matplotlib import pyplot as plt

from image_simulation import Imaging, VisionError, estimator_camera, finish_image, save_image
from main import write_csv
from paper_board_experiment import (
    fit_maps, metrics, pixel_workpieces, projected, summarize, validation_objects,
)
from ruler_experiment import cameras_at_tilt, image_coordinates


COLS, ROWS = 7, 6
PITCH = np.array([25., 25.])
GRID = (np.stack(np.meshgrid(np.arange(COLS), np.arange(ROWS)), axis=-1).reshape(-1, 2)
        - [(COLS-1)/2, (ROWS-1)/2]) * PITCH
N = len(GRID)
SPARSE = np.array([0, 3, 6, N-7, N-4, N-1])
COUNTS = {"6": SPARSE, "42": np.arange(N)}
CENTERS = (-895., 895.)


@dataclass(frozen=True)
class Print:
    label: str
    scale_x_ppm: float = 0
    scale_y_ppm: float = 0
    humidity_local_ppm: float = 0
    shear_mrad: float = 0
    feed_mm: float = 0
    bow_mm: float = 0
    jitter_mm: float = 0
    dx_mm: float = 0
    dy_mm: float = 0
    turn_deg: float = 0
    height_mm: float = 0
    lift_mm: float = 0
    curl_mm: float = 0
    dpi: int = 0
    ink: int = 25
    bleed_mm: float = 0
    blur: float = .8
    noise: float = 1.5
    xy_survey: bool = False
    span_survey: bool = False


BASE = Print("理想印版")
OFFICE = Print("普通整幅印刷（压力情景）", scale_x_ppm=1000, scale_y_ppm=-500,
               shear_mrad=.7, feed_mm=.08, bow_mm=.08, jitter_mm=.045,
               height_mm=.20, curl_mm=.15, dpi=600, ink=40, bleed_mm=.07)
TILE = Print("办公打印两端拼贴（压力情景）", humidity_local_ppm=800, shear_mrad=.7,
             feed_mm=.08, bow_mm=.08, jitter_mm=.045, dx_mm=.25, dy_mm=.20,
             turn_deg=.08, height_mm=.25, lift_mm=.15, curl_mm=.25,
             dpi=600, ink=55, bleed_mm=.08, blur=1)
CASES = {
    "ideal": BASE,
    "bonded": Print("比例已预检＋平贴（较好情景）", scale_x_ppm=80, scale_y_ppm=-150,
                    shear_mrad=.15, feed_mm=.025, bow_mm=.025, jitter_mm=.02,
                    height_mm=.12, curl_mm=.06, dpi=600, ink=35),
    "office": OFFICE,
    "office_span": replace(OFFICE, label="整印＋检定实际跨距", span_survey=True),
    "tile": TILE,
    "tile_xy": replace(TILE, label="拼贴＋精确检定全部 XY", xy_survey=True),
    "low_contrast": replace(BASE, label="浅印＋失焦（光学压力）", ink=165, blur=1.8, noise=3),
    "dpi300": replace(BASE, label="300 dpi 图元量化＋边缘扩散", dpi=300, bleed_mm=.10),
}
SWEEPS = {
    "scale_x_ppm": (50, 100, 250, 500, 1000, 2000, 5000),
    "scale_y_ppm": (250, 1000, 2000, 5000),
    "humidity_local_ppm": (200, 500, 1000, 2000, 4000),
    "shear_mrad": (.2, .5, 1, 2, 5),
    "feed_mm": (.025, .05, .10, .20),
    "bow_mm": (.025, .05, .10, .20),
    "jitter_mm": (.01, .025, .05, .10, .20),
    "dx_mm": (.05, .10, .25, .50, 1),
    "dy_mm": (.10, .50, 1),
    "turn_deg": (.03, .10, .30),
    "height_mm": (.10, .20, .50, 1),
    "lift_mm": (.05, .20, .50, 1),
    "curl_mm": (.05, .20, .50, 1),
}
LABELS = dict(zip(SWEEPS, (
    "整幅 X 比例（固定 ppm）", "整幅 Y 比例（固定 ppm）", "各端吸湿/局部比例（1σ ppm）",
    "进纸横纵不垂直/剪切（1σ mrad）", "周期进纸波动（峰值 mm）",
    "局部中间弓形偏移（幅值参数 1σ mm）", "局部逐点不规则（每轴 1σ mm）",
    "单端 X 拼贴偏移（1σ mm）", "单端 Y 拼贴偏移（1σ mm）",
    "单端拼贴转角（1σ °）", "共同特征面高度差（固定 mm）",
    "单端离面（1σ mm）", "二次翘曲（幅值参数 1σ mm）",
), strict=True))
NOMINAL = np.concatenate([GRID + [x, 0] for x in CENTERS])


def paper_map(spec: Print, center: float, rng: np.random.Generator):
    unit = 25.4 / spec.dpi if spec.dpi else 0.
    scale = 1 + np.array([spec.scale_x_ppm, spec.scale_y_ppm]) * 1e-6
    local_scale = 1 + spec.humidity_local_ppm * 1e-6 * rng.standard_normal(2)
    shear, angle = spec.shear_mrad * .001 * rng.normal(), np.deg2rad(spec.turn_deg * rng.normal())
    c, s = np.cos(angle), np.sin(angle)
    affine = np.diag(scale) @ np.array([[c, -s], [s, c]]) @ np.array([
        [local_scale[0], shear], [0, local_scale[1]],
    ])
    dt = np.array([spec.dx_mm, spec.dy_mm]) * rng.standard_normal(2)
    bow, lift, curl = np.array([spec.bow_mm, spec.lift_mm, spec.curl_mm]) * rng.standard_normal(3)
    phase = rng.uniform(0, 2*np.pi)
    direction = rng.uniform(0, 2*np.pi)
    curl_axis = np.array([np.cos(direction)/75, np.sin(direction)/62.5])
    raster_phase = rng.uniform(-.5, .5, size=2)
    jitter = rng.normal(0, spec.jitter_mm, (ROWS, COLS, 2))

    def deform(points, *, quantize=False):
        p = np.asarray(points)
        # Rasterized dots remain geometrically centered before detection;
        # checker junctions are snapped with the same device grid as their edges.
        q = (np.round(p/unit+raster_phase)-raster_phase)*unit if unit and quantize else p
        uv = np.clip(p/PITCH + [(COLS-1)/2, (ROWS-1)/2], [0, 0], [COLS-1, ROWS-1])
        i, j = np.minimum(uv.astype(int), [COLS-2, ROWS-2]).T
        u, v = (uv - np.column_stack((i, j))).T[:, :, None]
        warp = ((1-v)*((1-u)*jitter[j, i]+u*jitter[j, i+1])
                + v*((1-u)*jitter[j+1, i]+u*jitter[j+1, i+1]))
        xy = q @ affine.T + [center*scale[0], 0] + dt + warp
        xy[:, 1] += spec.feed_mm*np.sin(2*np.pi*q[:, 1]/68 + phase)
        xy[:, 0] += bow*(q[:, 1]/62.5)**2
        z = spec.height_mm + lift + curl*(q @ curl_axis)**2
        return np.column_stack((xy, z))
    return deform


def physical(spec, seed):
    seeds = np.random.SeedSequence(seed).spawn(2)
    return [paper_map(spec, x, np.random.default_rng(s)) for x, s in zip(CENTERS, seeds)]


def reference_for(spec, actual):
    if spec.xy_survey:
        return actual[:, :2]
    if spec.span_survey:
        # Two center datums measured exactly; local printed pitches still nominal.
        means = actual[:, :2].reshape(2, N, 2).mean(axis=1)
        return np.vstack([GRID+delta for delta in means])
    return NOMINAL


def fit_score(spec, actual, observed, data):
    reference = reference_for(spec, actual).reshape(2, N, 2)
    return {
        size: metrics(*fit_score_inputs(observed, reference, indices, data))
        for size, indices in COUNTS.items()
    }


def fit_score_inputs(observed, reference, indices, data):
    maps, rms = fit_maps([p[:, indices] for p in observed], reference[:, indices].reshape(-1, 2))
    return maps, *data, rms


def geometry(spec, cameras, models, seed, work=None):
    rng = np.random.default_rng(seed+91)
    true = np.vstack([f(GRID) for f in physical(spec, seed)])
    observations = [
        projected(c, m, np.broadcast_to(p, (5, N, 3)), rng.normal(0, .05, (5, N, 2)))
        for c, m, p in zip(cameras, models, true.reshape(2, N, 3))
    ]
    # Consume the same random sequence for every print scenario.
    if work is None:
        work = geometry_work(cameras, models, rng)
    return fit_score(spec, true, observations, work)


def geometry_work(cameras, models, rng):
    truth = validation_objects(0)
    pts, repeats = [], []
    for i, (c, m) in enumerate(zip(cameras, models)):
        side = truth[:, 2*i:2*i+2]
        pts.append(projected(c, m, side, rng.normal(0, .07, (len(truth), 2, 2))))
        repeats.append(projected(c, m, np.broadcast_to(side[4], (10, 2, 3)),
                                 rng.normal(0, .07, (10, 2, 2))))
    return pts, repeats, truth


def polygons(pattern):
    if pattern == "dots":
        a = np.linspace(0, 2*np.pi, 96, endpoint=False)
        return GRID[:, None, :] + 6*np.column_stack((np.cos(a), np.sin(a)))
    nodes = np.stack(np.meshgrid(np.arange(COLS+1), np.arange(ROWS+1)), axis=-1)
    nodes = (nodes - [COLS/2, ROWS/2]) * PITCH
    pieces = []
    for r in range(ROWS+1):
        for c in range(COLS+1):
            if (r+c) % 2:
                continue
            x, y = nodes[r, c]
            p = np.array([[x-.5*PITCH[0], y-.5*PITCH[1]], [x+.5*PITCH[0], y-.5*PITCH[1]],
                          [x+.5*PITCH[0], y+.5*PITCH[1]], [x-.5*PITCH[0], y+.5*PITCH[1]]])
            pieces.append(np.vstack([a + np.linspace(0, 1, 16, endpoint=False)[:, None]*(b-a)
                                     for a, b in zip(p, np.roll(p, -1, axis=0))]))
    return np.array(pieces)


SHAPES = {name: polygons(name) for name in ("dots", "checker")}


def render(pattern, camera, spec, deformed, rng):
    ss = 5
    shape = SHAPES[pattern].shape
    pixels = camera.project(deformed(SHAPES[pattern].reshape(-1, 2), quantize=True)).reshape(shape)
    if not np.all(camera.visible(pixels.reshape(-1, 2), margin=8)):
        raise VisionError("Printed artwork is clipped")
    mask = np.zeros((camera.height*ss, camera.width*ss), dtype=np.uint8)
    for boundary in pixels:
        cv2.fillPoly(mask, [np.rint(((boundary+.5)*ss-.5)*256).astype(np.int32)],
                     255, shift=8)
    bleed_px = int(round(spec.bleed_mm * camera.focal_px / camera.center[2] * ss))
    if bleed_px:
        w = 2*bleed_px+1
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (w, w)))
    coverage = cv2.resize(mask, (camera.width, camera.height), interpolation=cv2.INTER_AREA)
    image = 230. - (230.-spec.ink)*coverage.astype(np.float32)/255
    image += np.linspace(-6, 6, camera.width, dtype=np.float32)
    return finish_image(image, rng, Imaging(blur_px=spec.blur, noise_gray=spec.noise))


def canonical(corners):
    # The keyed fixture supplies the approximate directions: +X right, +Y up.
    grid = corners.reshape(ROWS, COLS, 2)
    if np.mean(grid[:, -1, 0]-grid[:, 0, 0]) < 0:
        grid = grid[:, ::-1]
    if np.mean(grid[-1, :, 1]-grid[0, :, 1]) > 0:
        grid = grid[::-1]
    if (np.any(np.diff(grid[..., 0], axis=1) <= 0)
            or np.any(np.diff(grid[..., 1], axis=0) >= 0)):
        raise VisionError("Grid order violates upright fixture convention")
    return grid.reshape(-1, 2)


def detect(pattern, image):
    if pattern == "checker":
        ok, p = cv2.findChessboardCornersSB(image, (COLS, ROWS), flags=cv2.CALIB_CB_ACCURACY)
    else:
        params = cv2.SimpleBlobDetector_Params()
        params.minArea, params.maxArea = 110, 2400
        params.filterByCircularity, params.minCircularity = True, .55
        params.filterByColor, params.blobColor = True, 0
        params.filterByInertia, params.filterByConvexity = False, False
        ok, p = cv2.findCirclesGrid(image, (COLS, ROWS), flags=cv2.CALIB_CB_SYMMETRIC_GRID,
                                   blobDetector=cv2.SimpleBlobDetector_create(params))
    if not ok or p is None or len(p) != N:
        raise VisionError(f"{pattern}: complete {COLS}×{ROWS} grid not detected")
    return canonical(p.reshape(-1, 2))


def pixel_trial(pattern, spec, cameras, models, seed, work, output):
    deformation = physical(spec, seed)
    actual = [d(GRID, quantize=pattern == "checker") for d in deformation]
    observations, errors, rejected = [], [], []
    for idx, (c, m, d, world) in enumerate(zip(cameras, models, deformation, actual)):
        captures = []
        for frame in range(5):
            image = render(pattern, c, spec, d, np.random.default_rng(seed+30*idx+frame))
            overlay = None if output is None or frame else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            try:
                measured = detect(pattern, image)
                offset = np.linalg.norm(c.project(world)-measured, axis=1)
                if offset.max() > 3:
                    raise VisionError("Detector assigned the wrong grid location")
                errors.extend(offset)
                captures.append(image_coordinates(measured, m))
                if overlay is not None:
                    cv2.drawChessboardCorners(overlay, (COLS, ROWS),
                                              measured.astype(np.float32), True)
            except VisionError as exc:
                rejected.append(f"{c.name}/{frame}: {exc}")
            if overlay is not None:
                save_image(output/f"{c.name}.png", overlay)
        observations.append(np.array(captures))
    if rejected:
        raise VisionError(f"{len(rejected)}/10 images rejected; {rejected[0]}")
    return fit_score(spec, np.vstack(actual), observations, work), float(np.percentile(errors, 95))


def output_report(output, result):
    def table(headers, rows):
        def text(value):
            return escape(f"{value:.4f}" if isinstance(value, float) else str(value))
        def row(tag, cells):
            return "<tr>"+"".join(f"<{tag}>{text(v)}</{tag}>" for v in cells)+"</tr>"
        return "<table>"+row("th", headers)+"".join(row("td", r) for r in rows)+"</table>"

    fields = ("long_mm", "width_mm", "position_range_mm", "length_delta_error_mm", "repeat_sigma_mm")
    labels = ("长尺寸绝对", "宽度绝对", "换位极差", "差值误差", "固定位置 1σ")
    geom = table(("场景", "点数/相机", *labels, "超 0.30 mm (%)"), [
        (r["label"], r["points"], *(r[k+"_p95"] for k in fields), r["over_0p30_pct"])
        for r in result["geometry"] if r["factor"] == "combined"
    ])
    sweep = table(("因素", "水平", "点数/相机", *labels), [
        (LABELS[r["factor"]], r["level"], r["points"], *(r[k+"_p95"] for k in fields))
        for r in result["geometry"] if r["factor"] != "combined"
    ])
    img = table(("图案", "场景", "批", "倾角", "点数/相机", *labels, "特征定位 P95 px", "状态"), [
        (r["pattern"], CASES[r["scenario"]].label, r["batch"], r["tilt"], r["points"],
         *(r.get(k, "—") for k in (*fields, "feature_px")), r["status"]) for r in result["pixel"]
    ])
    evidence = "".join(
        f'<figure><img src="{p.relative_to(output).as_posix()}"><figcaption>{p.parent.name} / {p.stem}'
        '</figcaption></figure>' for p in sorted(output.glob("images/*/*.png"))
    )
    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>圆点与棋盘格纸板对比</title>
<style>body{{font:16px/1.6 system-ui;color:#172331;margin:2em}}table{{border-collapse:collapse}}
td,th{{padding:.25em .55em;border:1px solid #ccd4dd}}th{{background:#eef3f9}}
img{{max-width:95%}}figure{{display:inline-block;margin:.3em}}figure img{{max-width:min(32vw,430px)}}</style>
<h1>普通圆点与棋盘格纸质标定板</h1>
<p>同一 2 m 双相机无重叠系统、550 mm 工作距离、1280×1024。每端使用 7×6 个相同位置的特征，
横纵节距均为 25 mm，覆盖 150×125 mm；点直径 12 mm。五次静态曝光。六点版先检测完整阵列，再挑外侧六点拟合，
用于比较拟合点数的影响。两类图案均使用机械朝向和各端图纸位置确定对应。
ROI 内需看全阵列与周围白边；不假设左右两张照片可以自行推断端间跨距或方向。</p>
<h2>像素对比：实际圆点中心与棋盘角点检测</h2>
<p>同一批、同一纸面形变和工件图。经厚度／离面、打印光栅网格、等效均匀墨点边缘扩张、镜头畸变、模糊与灰度噪声渲染。
棋盘格交点按打印栅格量化；圆点光栅化其边界，检测中心不强制落在打印网格。
定位误差按检测点与模拟物理特征投影之差计算，尺寸误差按测量值与物理尺寸之差计算。</p>
{img}{evidence}
<h2>材料几何：独立蒙特卡洛误差预算</h2>
<p>每条件 {result['trials']} 次（相向 1°、畸变充分校正）；两种图案共享同一几何模型，圆心/角点仅在上面的像素检测对照中区分。
几何层用统一的 0.05 px 特征噪声和 0.07 px 工件角点噪声（每轴每次），不把高斯噪声误认为打印误差。
长尺寸和宽度均先在 11 种工件场景取该类最坏绝对误差，再跨批取 P95。换位是同一 1900 mm 件在 9 个位置下长边的极差；
差值是 1960 和 1830 mm 两件的下长边差值相对真值 130 mm 的误差；重复性是在同次标定下 10 次采集的样本标准差，再跨批取 P95。单位 mm。</p>
{geom}
<p>整幅 X/Y 比例作用于跨端坐标和局部图案；局部比例扰动绕各纸中心，不等价于整跨距缩放。
整幅办公压力档 X=+1000 ppm、Y=−500 ppm；拼贴档每端 dx=0.25 mm、dy=0.20 mm、转角 0.08°（均为 1σ）。
“检定实际跨距”使用准确的端中心二维坐标，仍使用名义局部节距；“精确检定全部 XY”无检定误差，仍存在纸面离面。</p>
<h2>单因素扫描：拟合点数与打印尺度</h2>{sweep}
<img src="sensitivity.png" alt="13类单因素扫描">
<h2>量级依据与边界</h2>
<p>本次按表中参数生成误差。<a href="https://support.hp.com/my-en/document/c00277266">HP DesignJet 4000 线图精度校准</a>
给出了 0.1% 规格及一例校正前约 +0.195% 的长度偏差，且指出走纸、打印介质和环境会改变结果。
<a href="https://doi.org/10.1117/12.2532544">SPIE 商用喷墨/激光打印靶标计量研究</a>
指出介质/工艺敏感以及部分设备的周期性位置误差。本仿真用 50–5000 ppm 整幅比例、0.01–0.20 mm 局部点偏移等作敏感度量级；
高端和低端是工程探测点，不表示某种办公纸的 P95。300/600 dpi 的打印栅距分别为约 0.085/0.042 mm，
全幅比例另外设置。吸湿引起的变化通过横纵局部比例描述。</p>
<p>采购验收应关闭“适应页面”和无边距自动放大，分别量 X/Y 和跨端实际尺寸，用未参与标定的长基准件换位测量，
再用短基准分别核验左右端。打印件需在装贴后与实际使用环境下量测，核验纸面标志与工件被测边同高。</p>
<p><a href="geometry.csv">几何汇总</a> · <a href="pixel.csv">像素数据</a> ·
<a href="report.json">参数与结果 JSON</a></p></html>"""
    (output/"report.html").write_text(html, encoding="utf-8")


def run(output, trials, batches, seed):
    if trials < 2 or batches < 1 or seed < 0:
        raise ValueError("Require trials >= 2, pixel-batches >= 1, seed >= 0")
    cv2.setNumThreads(1)
    output.mkdir(parents=True, exist_ok=True)
    shots, estimates = [], []
    for tilt in (1, 3):
        cameras = cameras_at_tilt(tilt)
        models = tuple(estimator_camera(c, 1) for c in cameras)
        for trial in range(batches):
            shot_seed = seed+trials+101*trial
            example_work = output/"images"/f"workpieces_{tilt}deg" if trial == 0 else None
            if example_work:
                example_work.mkdir(parents=True, exist_ok=True)
            work = pixel_workpieces(cameras, models, 0, shot_seed, example_work)
            for key, spec in CASES.items():
                if tilt == 3 and key not in ("ideal", "tile"):
                    continue
                for pattern in SHAPES:
                    example = output/"images"/f"{pattern}_{key}_{tilt}deg" if trial == 0 else None
                    if example:
                        example.mkdir(parents=True, exist_ok=True)
                    row = dict(pattern=pattern, scenario=key, batch=trial, tilt=tilt)
                    try:
                        stats, error = pixel_trial(pattern, spec, cameras, models, shot_seed, work, example)
                        for size, stat in stats.items():
                            shots.append(dict(**row, points=size, **stat, feature_px=error, status="OK"))
                    except VisionError as exc:
                        shots.append(dict(**row, points="—", status=str(exc)))
        print(f"Finished pixel captures at {tilt} degrees", flush=True)

    cameras = cameras_at_tilt(1)
    models = tuple(estimator_camera(c, 1) for c in cameras)
    cases = [("combined", k, 0, spec) for k, spec in CASES.items()
             if k not in ("low_contrast", "dpi300")]
    cases.extend((key, f"{key}_{v:g}", v, replace(BASE, label=LABELS[key], **{key: v}))
                 for key, levels in SWEEPS.items() for v in levels)
    works = []
    for i in range(trials):
        rng = np.random.default_rng(seed+i+91)
        rng.normal(0, .05, (2, 5, N, 2))
        works.append(geometry_work(cameras, models, rng))
    for factor, key, level, spec in cases:
        samples = [geometry(spec, cameras, models, seed+i, work) for i, work in enumerate(works)]
        estimates.extend(dict(summarize([s[size] for s in samples], spec, key, 1, 1),
                              factor=factor, level=level, points=size) for size in COUNTS)
    fig, axes = plt.subplots(4, 4, figsize=(15, 11), layout="constrained")
    for ax, (factor, levels) in zip(axes.flat, SWEEPS.items()):
        for n in COUNTS:
            selected = [r for r in estimates if r["factor"] == factor and r["points"] == n]
            ax.plot(levels, [r["long_mm_p95"] for r in selected], "o-", label=n)
        ax.axhline(.30, ls=":", color="red")
        ax.set(title=factor, ylabel="Long size P95 (mm)")
    axes.flat[0].legend(title="Points/camera")
    for ax in list(axes.flat)[len(SWEEPS):]:
        ax.set_visible(False)
    fig.savefig(output/"sensitivity.png", dpi=140)
    plt.close(fig)
    result = dict(trials=trials, batches=batches, seed=seed, settings={k: asdict(s) for k, s in CASES.items()},
                  sweep_levels=SWEEPS, geometry=estimates, pixel=shots)
    (output/"report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(output/"geometry.csv", estimates)
    columns = list(dict.fromkeys(k for r in shots for k in r))
    write_csv(output/"pixel.csv", [{k: r.get(k) for k in columns} for r in shots])
    output_report(output, result)
    print(f"{len(cases)*trials} geometry batches; {output/'report.html'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("print_target_output"))
    parser.add_argument("--trials", type=int, default=400)
    parser.add_argument("--pixel-batches", type=int, default=4)
    parser.add_argument("--seed", type=int, default=85720)
    args = parser.parse_args()
    run(args.output, args.trials, args.pixel_batches, args.seed)
