"""Paired sensitivity simulation of paper targets over a use cycle."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from html import escape
import json
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from scipy.signal import find_peaks
from scipy.stats import gaussian_kde, skew

from image_simulation import estimator_camera, undistort_pixels
from main import write_csv
from paper_board_experiment import fit_maps, measures, metrics, projected, restore
from print_target_experiment import BASE, CASES, CENTERS, GRID, N, NOMINAL, TILE, geometry_work, physical
from ruler_experiment import cameras_at_tilt


@dataclass(frozen=True)
class Condition:
    label: str
    board: str = "ideal"
    span_ppm: float = 0
    end_ppm: tuple[float, float] = (0, 0)
    sigma_px: float = .05
    persistent_px: float = 0
    correction: float = 1
    frozen: bool = False
    stage: str = ""


CONDITIONS = {
    "fresh": Condition("理想平板，初始基准"),
    "service_start": Condition("平贴场景：循环前", board="bonded", stage="start"),
    "dist_only": Condition("仅 5% 畸变系数失配", correction=.95),
    "tile": Condition("两端纸拼贴，充分校正", board="tile"),
    "tile_dist": Condition("两端纸拼贴＋5% 畸变系数失配", board="tile", correction=.95),
    "local_same": Condition("端中心固定，两端同向 +0.05%", end_ppm=(500, 500)),
    "local_opposed": Condition("端中心固定，左 +0.05%／右 −0.05%", end_ppm=(500, -500)),
    "local_opposed_dist": Condition("反向端比例＋5% 畸变系数失配",
                                    end_ppm=(500, -500), correction=.95),
    "wear_start": Condition("磨损压力测试：0 次，0.50 px", sigma_px=.5),
    "wear_mid": Condition("磨损压力测试：N/2，0.75 px", sigma_px=.75),
    "wear_end": Condition("磨损压力测试：N，1.00 px", sigma_px=1),
    "wear_persistent": Condition("磨损压力测试：N，1.00 px（含固定点偏）",
                                 sigma_px=1, persistent_px=.5),
}
for peak in (500, 1000):
    for stage, fraction in (("peak", 1), ("return_ideal", 0), ("return_25pct", .25)):
        CONDITIONS[f"cycle_{peak}_{stage}"] = Condition(
            f"整幅循环 +{peak/10000:.2f}%，{stage} 后用旧坐标重标",
            board="bonded", span_ppm=peak*fraction, stage=stage)
    CONDITIONS[f"cycle_{peak}_frozen"] = Condition(
        f"整幅循环 +{peak/10000:.2f}%，继续使用原映射",
        board="bonded", span_ppm=peak, frozen=True, stage="peak")
    CONDITIONS[f"cycle_{peak}_pinned"] = Condition(
        f"刚性端中心固定，循环 +{peak/10000:.2f}% 只改变局部节距",
        board="bonded", end_ppm=(peak, peak), stage="peak")


def deform_cycle(points: np.ndarray, span_ppm: float, end_ppm: tuple) -> np.ndarray:
    moved = points.copy()
    for i, (mid, local) in enumerate(zip(CENTERS, end_ppm, strict=True)):
        side = moved[i*N:(i+1)*N]
        side[:, :2] += side[:, :2]*span_ppm*1e-6
        side[:, :2] += (points[i*N:(i+1)*N, :2]-[mid, 0])*local*1e-6
    return moved


def fit(cameras, models, actual, reference, noise):
    projected_points = [
        projected(c, m, np.broadcast_to(p, (noise.shape[1], N, 3)), eps)
        for c, m, p, eps in zip(cameras, models, actual.reshape(2, N, 3), noise, strict=True)
    ]
    return fit_maps(projected_points, reference)


def assess(cameras, models, condition, actual, noise, fixed, work, frozen):
    active = deform_cycle(actual, condition.span_ppm, condition.end_ppm)
    independent = np.sqrt(condition.sigma_px**2-condition.persistent_px**2)
    if condition.frozen:
        maps, rms = frozen
    else:
        # Hold original surveyed end centers fixed; only printed pitches may drift.
        maps, rms = fit(cameras, models, active, NOMINAL,
                        independent * noise + condition.persistent_px * fixed)
    out = metrics(maps, *work, rms)
    measured = measures(restore(maps, work[0]))
    out["position_a_signed_mm"] = measured[1, 0]-1900
    out["position_b_signed_mm"] = measured[7, 0]-1900
    out["center_span_change_mm"] = np.mean((active-actual)[N:, 0])-np.mean((active-actual)[:N, 0])
    return out, measured


def distribution(values):
    x = np.asarray(values)
    quantiles = np.percentile(x, [1, 5, 50, 95, 99, 99.9])
    return {**dict(zip(("p01", "p05", "p50", "p95", "p99", "p999"), map(float, quantiles))),
            "mean": float(x.mean()), "std": float(x.std(ddof=1)),
            "min": float(x.min()), "max": float(x.max()),
            "skew": float(skew(x, bias=False)) if np.ptp(x) else 0.}


def mode_indicator(values):
    x = np.asarray(values)
    if not np.ptp(x):
        return 1
    density = gaussian_kde(x)
    axis = np.linspace(x.min(), x.max(), 256)
    counts = []
    for bandwidth in (.8, 1., 1.2):
        density.set_bandwidth(density.scotts_factor()*bandwidth)
        y = density(axis)
        peaks, _ = find_peaks(y, prominence=.10*y.max(), distance=12)
        counts.append(len(peaks))
    return min(counts)


def plots(output, samples):
    keys = ("fresh", "cycle_1000_peak", "wear_end", "tile_dist", "local_opposed", "local_same")
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    for ax, key in zip(axes.flat, keys, strict=True):
        values = [r["center_signed_mm"] for r in samples[key]]
        ax.hist(values, bins=40, density=True)
        ax.axvline(0, color="black", lw=.7)
        ax.set(title=key, xlabel="Signed center length error (mm)")
    fig.savefig(output/"signed.png", dpi=140)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    for key in keys:
        x = np.sort([r["long_mm"] for r in samples[key]])
        ax.step(x, np.arange(len(x), 0, -1)/len(x), where="post", label=key)
    ax.axvline(.30, ls=":", color="red")
    ax.set(xlabel="Worst absolute long size error (mm)", ylabel="Empirical exceedance", yscale="log")
    ax.legend()
    fig.savefig(output/"tails.png", dpi=140)
    plt.close(fig)


def report(output, summaries, diagnostic, trials, uses):
    def table(columns, rows):
        def cells(tag, row):
            return "<tr>"+"".join(f"<{tag}>{escape(f'{v:.4f}' if isinstance(v, float) else str(v))}</{tag}>"
                                  for v in row)+"</tr>"
        return "<table>"+cells("th", columns)+"".join(cells("td", r) for r in rows)+"</table>"

    worst = [r for r in summaries if r["metric"] == "long_mm"]
    long = table(("场景", "均值", "σ", "P50", "P95", "P99", "P99.9", "最大", "偏度", ">0.30 mm (%)"),
                 [(r["label"], *(r[k] for k in ("mean", "std", "p50", "p95", "p99",
                                               "p999", "max", "skew", "over_030_pct"))) for r in worst])
    by_key = {(r["scenario"], r["metric"]): r for r in summaries}
    detail = table(("场景", "中心有符号均值", "中心有符号 σ", "中心稳定峰数",
                    "宽度 P95", "换位 P95", "配对漂移 P95", "拟合 RMS P95", "两端中心距增量"),
                   [(r["label"], *(by_key[r["scenario"], "center_signed_mm"][k]
                                    for k in ("mean", "std", "stable_modes")),
                     *(by_key[r["scenario"], k]["p95"] for k in
                       ("width_mm", "position_range_mm", "long_change_mm", "residual_mm")),
                     by_key[r["scenario"], "center_span_change_mm"]["mean"]) for r in worst])
    coupling = table(("对照", "中心交互有符号均值 mm", "长尺寸交互最坏 P95 mm",
                      "板误差下增加畸变的长尺寸变化 P95 mm"),
                     [(k, v["signed_center_mean_mm"], v["max_abs_p95_mm"],
                       v["added_lens_p95_mm"]) for k, v in diagnostic["interaction"].items()])
    (output/"report.html").write_text(f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>纸质靶标长期可用性仿真</title><style>body{{font:16px/1.6 system-ui;margin:2em;color:#182331}}
table{{border-collapse:collapse}}td,th{{border:1px solid #ccd4dd;padding:.25em .5em}}th{{background:#eef3f9}}
img{{max-width:min(100%,1050px)}}</style>
<h1>纸质靶标长期可用性仿真</h1>
<p>沿用普通圆点/棋盘格共用的 7×6 几何，两相机间距 2 m、工作距离 550 mm、相向 1°，每次拟合五张曝光；
11 种工件场景，每种条件 {trials} 批。程序对点坐标加入设定误差，再拟合并计算尺寸。
各条件共用同批噪声和工件，比较系统漂移。</p>
<p>纸张尺度按初始→峰值→回程变化；回程设置完全恢复与残留峰值 25% 两种情况。
初始与整幅循环均用上一实验的平贴预检参数。自由整幅变化会改变端间中心距；刚性固定两端只让局部节距变化。
继续使用旧映射的对照不重新拍板；相机和工件平面假定不动，预期纸张漂移不会传到测量中。</p>
<p>磨损是 0、N/2、N 次（示例 N={uses}）对应每轴每次 σ=0.50、0.75、1.00 px；
固定点偏对照在总 1.00 px 方差中分配 0.50 px 给跨五张保持的逐点误差，
独立项 σ=√(1−0.5²) px。工件找边噪声不随板磨损而改。未模拟缺点、错误匹配和遮挡。</p>
<h2>长尺寸最坏绝对误差分布（mm）</h2>
<p>每批先在 11 个验证场景的两长边及两对角线取最大绝对误差，再跨批统计。σ 是跨批样本标准差；
另列 P99.9、最大值和超过 0.30 mm 的比例。</p>
{long}<p><img src="tails.png" alt="经验生存曲线"></p>
<h2>有符号误差与空间一致性（mm）</h2>
<p>中心指 1900 mm 工件中央位置的下长边。稳定峰数取三个核密度带宽下、至少达到峰高 10% 显著性的峰数最小值。
不把不同温湿度阶段或安装条件混池。配对漂移为 11 场景对应长尺寸相对循环前同批结果的最大变化；
非循环场景以同批理想模型为参照。换位为同件九位置下长边极差；反向端比例通过两端各自的局部节距检查。</p>
{detail}<p><img src="signed.png" alt="有符号误差分布"></p>
<h2>镜头畸变与纸板误差耦合</h2>
<p>用真值 95% 的 k1、k2、p1、p2 同时校正标定观测和工件观测，再重新拟合每端单应。5% 为系数偏差。
均匀满幅采样的校正差 P95={diagnostic['lens_p95_px']:.3f} px、最大={diagnostic['lens_max_px']:.3f} px（不含平面重新拟合的吸收）。
交互按同批同尺寸 (纸板＋镜头) − 纸板 − 镜头 + 理想计算；先逐尺寸有符号相减，再对长尺寸取最坏绝对值与 P95。</p>
{coupling}
<p><a href="statistics.csv">分布统计</a> · <a href="trials.csv">逐批结果</a> · <a href="report.json">参数与结果</a></p></html>""",
                                    encoding="utf-8")


def run(output: Path, trials: int, uses: int, seed: int):
    if trials < 20 or uses < 2 or uses % 2 or seed < 0:
        raise ValueError("Require trials >= 20, even uses >= 2, and nonnegative seed")
    output.mkdir(parents=True, exist_ok=True)
    cameras = cameras_at_tilt(1)
    models = {scale: tuple(estimator_camera(c, scale) for c in cameras) for scale in (1, .95)}
    sensor = np.stack(np.meshgrid(np.linspace(0, 1279, 81), np.linspace(0, 1023, 65)),
                      axis=-1).reshape(-1, 2)
    differences = np.concatenate([np.linalg.norm(undistort_pixels(a, sensor) -
                                                  undistort_pixels(b, sensor), axis=1)
                                  for a, b in zip(models[1], models[.95])])
    specs = {"ideal": BASE, "bonded": CASES["bonded"], "tile": TILE}
    samples = {key: [] for key in CONDITIONS}
    effects = {k: [] for k in ("tile", "local_opposed")}
    for batch in range(trials):
        rng = np.random.default_rng(seed+batch)
        noise = rng.standard_normal((2, 5, N, 2))
        fixed = rng.standard_normal((2, 1, N, 2))
        measurement_seed = int(rng.integers(2**32))
        work = {scale: geometry_work(cameras, model, np.random.default_rng(measurement_seed))
                for scale, model in models.items()}
        actual = {k: np.vstack([f(GRID) for f in physical(p, seed+batch)])
                  for k, p in specs.items()}
        saved = fit(cameras, models[1], actual["bonded"], NOMINAL, .05*noise)
        measured = {}
        for key, cond in CONDITIONS.items():
            row, measured[key] = assess(cameras, models[cond.correction], cond, actual[cond.board],
                                        noise, fixed, work[cond.correction], saved)
            base = "service_start" if cond.stage else "fresh"
            row["long_change_mm"] = float(np.max(np.abs(measured[key][:, :4]-measured[base][:, :4])))
            samples[key].append(dict(scenario=key, batch=batch, **row))
        for key, combined in (("tile", "tile_dist"), ("local_opposed", "local_opposed_dist")):
            additional = measured[combined]-measured[key]
            interaction = additional-(measured["dist_only"]-measured["fresh"])
            effects[key].append((interaction[4, 0], np.max(np.abs(interaction[:, :4])),
                                 np.max(np.abs(additional[:, :4]))))
    diagnostics = {"lens_p95_px": float(np.percentile(differences, 95)),
                   "lens_max_px": float(differences.max()), "interaction": {}}
    for key, values in effects.items():
        a, b, c = np.array(values).T
        diagnostics["interaction"][key] = {
            "signed_center_mean_mm": float(a.mean()), "max_abs_p95_mm": float(np.percentile(b, 95)),
            "added_lens_p95_mm": float(np.percentile(c, 95)),
        }
    summaries = []
    for key, rows in samples.items():
        for name in list(rows[0])[2:]:
            data = np.array([r[name] for r in rows])
            summaries.append(dict(scenario=key, label=CONDITIONS[key].label, metric=name,
                                  **distribution(data),
                                  over_030_pct=float(100*np.mean(data > .30)) if name == "long_mm" else None,
                                  stable_modes=mode_indicator(data) if name == "center_signed_mm" else None))
    write_csv(output/"statistics.csv", summaries)
    write_csv(output/"trials.csv", [r for rows in samples.values() for r in rows])
    data = dict(trials=trials, uses=uses, seed=seed, conditions={k: asdict(c) for k, c in CONDITIONS.items()},
                diagnostics=diagnostics, statistics=summaries)
    (output/"report.json").write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    plots(output, samples)
    report(output, summaries, diagnostics, trials, uses)
    print(f"{trials * len(CONDITIONS)} scenario batches; {output / 'report.html'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("print_lifecycle_output"))
    parser.add_argument("--trials", type=int, default=2000)
    parser.add_argument("--uses", type=int, default=100)
    parser.add_argument("--seed", type=int, default=23814)
    args = parser.parse_args()
    run(args.output, args.trials, args.uses, args.seed)
