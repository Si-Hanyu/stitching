"""Paired image experiment separating layout, model and known-motion constraints."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from image_simulation import (
    Imaging, VisionError, detect_markers, detect_workpiece_features, estimator_camera,
    image_plane_map, render_fixture, render_workpiece, save_image, undistort_pixels,
    verify_marker_handedness, draw_marker_orientation, CODEBOOK_VERSION,
)
from main import Fixture, dimensions, fit_homography, transform_points, write_csv
from ruler_experiment import (
    POSES, cameras_at_tilt, fit_similarity, image_coordinates, move_points,
    ruler, similarity, solve_ruler,
)


METHODS = {
    "line_single_sim": "一维尺·单次·相似",
    "line_unknown_sim": "一维尺·五次未知移动·相似",
    "line_known_sim": "一维尺·五次已知移动·相似（对照）",
    "line_known_H": "一维尺·五次已知移动·单应（对照）",
    "board_sim": "二维板·五次曝光·相似（对照）",
    "board_H_centers": "二维板·五次曝光·单应·圆心",
    "board_H_circles": "二维板·五次曝光·单应·圆周",
}


def board_points() -> tuple[np.ndarray, np.ndarray]:
    points = [(x, y, 0) for center in (-895, 895)
              for y in (-60, 60) for x in (center-75, center, center+75)]
    return np.arange(1, 13), np.array(points, dtype=float)


def metric(xy: np.ndarray) -> dict:
    result = dimensions(xy)
    result.update(
        width_A_mm=float(np.linalg.norm(xy[1]-xy[0])),
        width_B_mm=float(np.linalg.norm(xy[3]-xy[2])),
    )
    return result


def similarity_matrix(parameters: np.ndarray) -> np.ndarray:
    a, b, x, y = parameters
    return np.array([[a, -b, x], [b, a, y], [0, 0, 1]], dtype=float)


def ruler_observations(exposures: list[list[list]]) -> list[tuple]:
    result = []
    for pair in exposures:
        ids = [np.array([m.identifier for m in markers]) for markers in pair]
        pixels = [np.array([m.ellipse_center for m in markers]) for markers in pair]
        result.append((ids[0], pixels[0], np.column_stack((ids[1], pixels[1]))))
    return result


def validate_decoding(camera, ids, points, markers) -> None:
    verify_marker_handedness(markers)
    decoded = np.array([m.identifier for m in markers])
    expected = ids[:6] if camera.name == "A" else ids[6:]
    if set(decoded) != set(expected):
        raise VisionError(f"{camera.name}: wrong/missing decoded IDs: {decoded}")
    expected_pixels = camera.project(points[decoded-1])
    if np.max(np.linalg.norm(expected_pixels - np.array([m.ellipse_center for m in markers]),
                             axis=1)) > 3:
        raise VisionError("Decoded IDs attached to wrong image locations")


def capture(seed: int, tilt: float, mode: str, output: Path | None = None) -> dict:
    cameras = cameras_at_tilt(tilt, mode)
    lines, boards, workpieces = [], [], []
    for geometry, destination, moving in ((ruler(), lines, True),
                                         (board_points(), boards, False)):
        ids, base_points = geometry
        for exposure in range(5):
            points = move_points(base_points, POSES[exposure]) if moving else base_points
            pair = []
            for index, camera in enumerate(cameras):
                image = render_fixture(
                    camera, Fixture(6, .25, 20),
                    np.random.default_rng(seed*100+exposure*2+index), Imaging(),
                    rotation_deg=seed*13, marker_data=(ids, points),
                )
                markers, rejected = detect_markers(image)
                validate_decoding(camera, ids, points, markers)
                if rejected:
                    raise VisionError(f"Unexpected rejected calibration candidates: {rejected}")
                pair.append(markers)
                if output is not None and exposure in (0, 1):
                    label = "line" if moving else "board"
                    save_image(output/f"{label}_{exposure}_{camera.name}.png", image)
                    overlay = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
                    for m in markers:
                        cv2.putText(overlay, str(m.identifier),
                                    tuple(np.rint(m.ellipse_center+[0,-15]).astype(int)),
                                    cv2.FONT_HERSHEY_SIMPLEX, .5, (0,0,255), 1)
                        draw_marker_orientation(overlay,m)
                    save_image(output/f"{label}_{exposure}_{camera.name}_decoded.png", overlay)
            destination.append(pair)
    # Break symmetry: both length and in-plane angle change between validation objects.
    for placement, (length, width, x, y, angle) in enumerate((
        (1900,110,0,-55,0), (1880,100,10,0,.7), (1920,120,-10,50,-.7),
    )):
        truth = np.array([[-length/2,-width/2,0],[-length/2,width/2,0],
                          [length/2,-width/2,0],[length/2,width/2,0]], dtype=float)
        truth = move_points(truth, (angle,x,y))
        pair = [
            render_workpiece(camera, truth,
                             np.random.default_rng(seed*100+80+placement*2+index), Imaging())
            for index,camera in enumerate(cameras)
        ]
        if output is not None:
            for camera,image in zip(cameras,pair):
                save_image(output/f"workpiece_{placement}_{camera.name}.png",image)
        workpieces.append((truth,pair))
    return {"cameras":cameras,"line":lines,"board":boards,"workpieces":workpieces}


def fit_known(exposures: list, models: tuple, geometry: tuple,
              projective: bool, moving: bool) -> tuple[list[np.ndarray], float]:
    ids, points = geometry
    matrices, residuals = [], []
    for camera_index, model in enumerate(models):
        observed, reference = [], []
        for index, pair in enumerate(exposures):
            markers = pair[camera_index]
            world = move_points(points,POSES[index]) if moving else points
            pixels = np.array([m.ellipse_center for m in markers])
            observed.extend(image_coordinates(pixels,model))
            reference.extend(world[[m.identifier-1 for m in markers],:2])
        observed, reference = np.array(observed),np.array(reference)
        matrix = (fit_homography(observed,reference) if projective
                  else similarity_matrix(fit_similarity(observed,reference)))
        matrices.append(matrix)
        residuals.extend((transform_points(matrix,observed)-reference).ravel())
    return matrices,float(np.sqrt(np.mean(np.array(residuals)**2)))


def calibrate_method(method: str, data: dict, models: tuple) -> tuple[list[np.ndarray],float]:
    if method in ("line_single_sim","line_unknown_sim"):
        observations = ruler_observations(data["line"][:1] if method=="line_single_sim"
                                          else data["line"])
        ids,points = ruler()
        solved = solve_ruler(observations,models,dict(zip(ids.tolist(),points[:,0].tolist())))
        return [similarity_matrix(np.array(p)) for p in solved["maps"]],solved["residual_rms_mm"]
    if method in ("line_known_sim","line_known_H"):
        return fit_known(data["line"],models,ruler(),method=="line_known_H",True)
    if method in ("board_sim","board_H_centers"):
        return fit_known(data["board"],models,board_points(),method=="board_H_centers",False)
    if method=="board_H_circles":
        ids,points=board_points()
        reference=dict(zip(ids.tolist(),points))
        matrices,residuals=[],[]
        for camera_index,model in enumerate(models):
            # Multiple independent observations of the same surveyed circles.
            markers=[m for pair in data["board"] for m in pair[camera_index]]
            mapping=image_plane_map(model,markers,reference,20)
            from_pixel=np.array([[.001,0,-model.principal[0]/1000],
                                 [0,-.001,model.principal[1]/1000],[0,0,1]])
            matrices.append(mapping.matrix@np.linalg.inv(from_pixel))
            xy=transform_points(mapping.matrix,undistort_pixels(
                model,np.vstack([m.boundary for m in markers])))
            centers=np.repeat(np.array([reference[m.identifier][:2] for m in markers]),
                              [len(m.boundary) for m in markers],axis=0)
            residuals.extend(np.linalg.norm(xy-centers,axis=1)-10)
        return matrices,float(np.sqrt(np.mean(np.array(residuals)**2)))
    raise ValueError(f"Unknown comparison method: {method}")


def validate_maps(matrices: list, models: tuple, detected: list,
                  truths: list) -> dict:
    cases=[]
    for pair,truth in zip(detected,truths):
        recovered=np.vstack([
            transform_points(matrix,(d.corners-model.principal)*[1,-1]/1000)
            for matrix,model,d in zip(matrices,models,pair)
        ])
        expected,measured=metric(truth[:,:2]),metric(recovered)
        errors={name:measured[name]-expected[name] for name in expected}
        cases.append({
            "truth_mm":expected,"measured_mm":measured,"errors_mm":errors,
            "corner_max_position_error_mm":float(np.linalg.norm(recovered-truth[:,:2],axis=1).max()),
        })
    return {
        "measurements":cases,
        "max_dimension_error_mm":max(abs(v) for c in cases for v in c["errors_mm"].values()),
        "max_width_error_mm":max(abs(c["errors_mm"][k]) for c in cases
                                 for k in ("width_A_mm","width_B_mm")),
        "max_corner_position_error_mm":max(c["corner_max_position_error_mm"] for c in cases),
    }


def gauge_and_ambiguity() -> dict:
    """Analytic controls: coordinate gauge versus a missing transverse constraint."""
    truth=np.array([[-950,-100],[-950,100],[950,-100],[950,100]],dtype=float)
    theta=.3
    rigid=truth@np.array([[np.cos(theta),np.sin(theta)],[-np.sin(theta),np.cos(theta)]])+[250,-80]
    original,changed=metric(truth),metric(rigid)
    lengths=[k for k in original if k!="x_span_mm"]
    ids,line=ruler()
    shear=np.array([[1,.02,0],[0,1.01,0],[0,0,1]],dtype=float)
    return {
        "rigid_frame_change_max_euclidean_dimension_difference_mm":
            max(abs(changed[k]-original[k]) for k in lengths),
        "rigid_frame_change_max_point_displacement_mm":
            float(np.linalg.norm(rigid-truth,axis=1).max()),
        "axis_span_note":"X span is frame-dependent and is intentionally excluded from rigid invariance",
        "projective_constraint_line_fit_error_mm":
            float(np.max(np.abs(transform_points(shear,line[:,:2])-line[:,:2]))),
        "off_line_width_before_mm":original["width_A_mm"],
        "off_line_width_after_mm":metric(transform_points(shear,truth))["width_A_mm"],
        "note":"Shear/unequal scale is disallowed by the frontal similarity assumption; without it a single line does not fix a general 2D map.",
    }


def summarize(records: list[dict]) -> list[dict]:
    rows=[]
    keys=list(dict.fromkeys((r["tilt_deg"],r["tilt_mode"],r["factor"],r["method"])
                           for r in records))
    for angle,mode,factor,method in keys:
        selected=[r for r in records if (r["tilt_deg"],r["tilt_mode"],r["factor"],r["method"])
                  ==(angle,mode,factor,method)]
        good=[r for r in selected if r["status"]=="success"]
        row={"tilt_deg":angle,"tilt_mode":mode,"factor":factor,"method":method,
             "attempted":len(selected),"succeeded":len(good),"failed":len(selected)-len(good)}
        for key in ("dimension","width","corner_position"):
            values=np.array([r["result"][f"max_{key}_error_mm"] for r in good])
            row[f"{key}_p95_mm"]=float(np.percentile(values,95)) if len(values) else None
            row[f"{key}_max_mm"]=float(values.max()) if len(values) else None
        row["mean_fit_rms_mm"]=float(np.mean([r["fit_rms_mm"] for r in good])) if good else None
        rows.append(row)
    return rows


def plot_results(output: Path, rows: list[dict]) -> None:
    selected_methods=("line_unknown_sim","board_sim","board_H_centers","board_H_circles")
    labels=("1D unknown motion / similarity","2D board / similarity",
            "2D board / H centers","2D board / H circles")
    fig,axes=plt.subplots(2,2,figsize=(14,9))
    for ax,factor in zip(axes.flat,(1,.95,.8,0)):
        for method,label in zip(selected_methods,labels):
            group=sorted([r for r in rows if r["method"]==method and r["factor"]==factor
                          and r["tilt_mode"]=="opposed"],key=lambda r:r["tilt_deg"])
            ax.plot([r["tilt_deg"] for r in group],
                    [r["dimension_p95_mm"] if r["dimension_p95_mm"] is not None else np.nan
                     for r in group],"o-",label=label)
            for r in group:
                if r["failed"]:
                    ax.annotate(f'{r["failed"]}/{r["attempted"]} fail',
                                (r["tilt_deg"],.03),xycoords=ax.get_xaxis_transform(),
                                fontsize=7,color="red")
        ax.axhline(.3,color="red",linestyle="--",label="0.3 mm reference")
        ax.set(title=f"Distortion coefficient correction factor = {factor}",
               xlabel="Tilt per camera (deg)",ylabel="P95 worst dimension error (mm)",
               xlim=(-.1,3.1),ylim=(0,None))
        ax.grid(alpha=.3)
        ax.legend(fontsize=7)
    fig.suptitle("Paired images, 6 x 20 mm markers per camera, same workpieces; finite-sample statistics")
    fig.tight_layout()
    fig.savefig(output/"accuracy.png",dpi=160)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(14,5))
    for ax,key,title in ((axes[0],"dimension_p95_mm","Worst dimension error"),
                         (axes[1],"corner_position_p95_mm","Point position error in first-ruler frame")):
        for method in METHODS:
            group=[r for r in rows if r["method"]==method and r["factor"]==1
                   and r["tilt_mode"]=="opposed"]
            ax.plot([r["tilt_deg"] for r in group],
                    [r[key] if r[key] is not None else np.nan for r in group],"o-",label=method)
        ax.set(xlabel="Tilt per camera (deg)",ylabel="P95 (mm)",title=title)
        ax.legend(fontsize=6)
        ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(output/"constraints.png",dpi=160)
    plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,7))
    for ax,name in zip(axes.flat,("line_0_A_decoded.png","board_0_A_decoded.png",
                                "line_1_B_decoded.png","board_1_B_decoded.png")):
        image=cv2.imread(str(output/"example"/name))
        if image is None:
            raise OSError(f"Missing comparison image {name}")
        ax.imshow(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
        ax.set_title(name)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(output/"image_comparison.png",dpi=160)
    plt.close(fig)


def write_report(output: Path, report: dict) -> None:
    rows=report["statistics"]
    def row(angle,factor,method):
        return next(r for r in rows if r["tilt_deg"]==angle and r["factor"]==factor
                    and r["method"]==method and r["tilt_mode"]=="opposed")
    def value(r,key="dimension_p95_mm"):
        return f"{r[key]:.5f}" if r[key] is not None else "失败，无精度值"
    conclusions=[]
    for angle,factor in ((0,1),(.5,1),(1,1),(3,1),(0,.8),(1,.8),(0,0)):
        a,b=row(angle,factor,"line_unknown_sim"),row(angle,factor,"board_H_centers")
        conclusions.append(
            f"<tr><td>{angle:g}°</td><td>{factor:g}</td><td>{value(a)}</td>"
            f"<td>{value(b)}</td></tr>"
        )
    motion_effect=(f'在3°、充分校正条件下，尺的未知运动相似组为'
                   f'{value(row(3,1,"line_unknown_sim"))} mm；将运动真值提供给同一相似模型后为'
                   f'{value(row(3,1,"line_known_sim"))} mm；再允许单应模型后为'
                   f'{value(row(3,1,"line_known_H"))} mm。'
                   '该组误差主要来自相似模型对透视变化的描述。')
    board_effect=(f'同样3°条件，二维板仍限制相似模型时为'
                  f'{value(row(3,1,"board_sim"))} mm，使用圆心单应后为'
                  f'{value(row(3,1,"board_H_centers"))} mm；'
                  '二维布局本身有收益，但更大的收益来自非共线约束允许估计正确的透视关系。')
    table=[]
    for r in rows:
        values=(r["tilt_deg"],r["tilt_mode"],r["factor"],METHODS[r["method"]],
                f'{r["succeeded"]}/{r["attempted"]}',
                *(f'{r[k]:.5f}' if r[k] is not None else "—"
                  for k in ("dimension_p95_mm","dimension_max_mm","width_p95_mm",
                            "corner_position_p95_mm","mean_fit_rms_mm")))
        table.append("<tr>"+"".join(f"<td>{html.escape(str(v))}</td>" for v in values)+"</tr>")
    methods="".join(f"<li><b>{name}</b>：{html.escape(description)}</li>"
                    for name,description in (
        ("line_unknown_sim","一维尺五次未知运动，相似模型；待评估的简化方案。"),
        ("board_H_circles","二维板静止五次曝光，单应模型并使用圆周；对应原板算法。"),
        ("board_H_centers","二维板静止五次曝光，单应模型但只用中心；隔离圆周定位算法的收益。"),
        ("board_sim","与上组完全相同的像素，但限制为相似模型；隔离模型自由度的影响。"),
        ("line_known_sim","完全相同的五次尺观测，但移动位姿精确已知，相似模型；只用于因果对照。"),
        ("line_known_H","移动位姿精确已知，将多条线转换为已知二维点并拟合单应。"),
        ("line_single_sim","使用第一次尺观测，比较单次与多次采集。"),
    ))
    gauge=report["gauge_and_ambiguity"]
    failures=[r for r in report["trials"] if r["status"]!="success"]
    text=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>一维尺与二维板：倾角、畸变残余及二维约束的配对比较</title>
<style>body{{font-family:Arial,"Microsoft YaHei";max-width:1450px;margin:30px auto;line-height:1.8;
padding:15px}}table{{border-collapse:collapse;font-size:12px}}th,td{{border:1px solid #ccc;padding:5px}}
img{{max-width:100%}}.note{{background:#fff1cf;padding:15px}}</style>
<h1>一维尺与二维圆环板的同条件验证</h1>
<h2>本次结果摘要</h2>
<p>下表为每批三个工件位置、六种尺寸的最坏绝对误差，再跨批取P95；单位mm。
二维板圆心单应组与一维尺组都只用圆心，避免把圆周算法收益混入几何布局比较。</p>
<table><tr><th>每台相向倾角</th><th>校正系数比例</th><th>一维尺未知移动·相似</th>
<th>二维板·圆心单应</th></tr>{"".join(conclusions)}</table>
<p><b>{motion_effect}</b></p><p>{board_effect}</p>
<p>正对组误差接近；倾斜条件下，二维板配合单应映射更稳健。轻微畸变残余可能与其他偏差抵消。
本次验证包含偏心、转角、不同长度和局部宽度。</p>
<h2>问题与公平比较条件</h2>
<p>本实验比较同一套固定相机、同一批配对图像噪声、同样的每端6个直径20 mm编码圆环、
同样的5次标定曝光和相同的3个独立工件。比较模型和几何约束，不用前面不同相机条件的数字排名。</p>
<ul><li>相机中心间距2 m，工作距离550 mm，1280×1024，数学焦距1600 px，
方形像素、名义视场440×352 mm。图像按径向和切向畸变模型生成。</li>
<li>一维尺圆心横向覆盖150 mm；二维板两排三列横向同为150 mm，纵向120 mm。
左右两端均使用同一全局计量基准；两者都需要准确的长距离基准。
标尺五次移动仍为前一实验POSES，二维板固定五次曝光，各自每台相机共30个点观测。</li>
<li>主方案不对尺的运动真值提供先验；已知位姿组明确属于额外计量信息的理论对照。
板静止时真实点位已知，假定板和相机不漂移。</li>
<li>验证件分别为1900×110、1880×100、1920×120 mm，位置、转角不同，
不只验证对称长边。检查上下长边、对角线、X跨度、左右局部宽度和角点二维位置。</li>
<li>相机每台相向倾斜0°、0.5°、1°、3°；另设仅B倾斜1°、3°的非对称组。
每种角度都重新标定，不混入标定后松动。</li>
<li>畸变校正系数比例为1、0.95、0.8、0，代表完全校正、残余5%、残余20%、完全不校正。
该比例作用于模型系数，JSON 另列校正后的像素误差。</li>
<li>同一批同一角度的原始图像在不同校正比例下重用，各方法共用完全相同的工件检测。
每条件{report["batches"]}个独立噪声批次；同批三个位置与多个尺寸先取最坏绝对误差，
再跨批统计P95。</li></ul>
<h2>方法分组</h2><ul>{methods}</ul>
<img src="image_comparison.png" alt="同规格圆环的一维与二维图像">
<h2>二维坐标约束究竟是什么</h2><div class="note">
<p>一维尺的ID给出准确尺上位置，首条尺定义X轴与Y=0，正对/比例/手性
先验确定横向尺度关系。二维板额外提供非共线的已知坐标，能约束并检验横向尺度、剪切和透视，
不必把这些自由度完全寄托在正对假设上。</p>
<p>两种器具自身都不天然知道工厂/机器人坐标。缺少外部注册时，只剩公共坐标系整体平移和旋转
的自由，不影响欧氏长度；但影响工作台中的绝对点位。实验将整套结果共同刚性换系后，
欧氏尺寸最大变化为{gauge["rigid_frame_change_max_euclidean_dimension_difference_mm"]:.3e} mm，
而点位可变化{gauge["rigid_frame_change_max_point_displacement_mm"]:.3f} mm。
X方向跨度本来随坐标轴变化，不列入旋转不变的指标。</p>
<p>反例：对平面施加横向剪切和Y尺度变化，首条共线尺拟合仍可完全相同
（最大差{gauge["projective_constraint_line_fit_error_mm"]:.3e} mm），
但尺外宽度由{gauge["off_line_width_before_mm"]:.3f}变成
{gauge["off_line_width_after_mm"]:.3f} mm。相似模型用先验禁止这种变化，
二维非共线点则用观测约束它。这些约束决定尺外的几何关系。</p></div>
<h2>精度、倾角与畸变残余</h2><img src="accuracy.png"><img src="constraints.png">
<p>总共记录{len(report["trials"])}条方法级结果，其中失败{len(failures)}条。
表中给出各方法的完成次数、尺寸误差和拟合残差。</p>
<table><tr><th>角度°</th><th>方式</th><th>校正比例</th><th>方法</th><th>成功/尝试</th>
<th>最坏尺寸P95 mm</th><th>最大 mm</th><th>宽度P95 mm</th><th>角点位置P95 mm</th>
<th>拟合RMS mm</th></tr>{"".join(table)}</table>
<p><a href="statistics.csv">全部统计</a> · <a href="report.json">逐次结果和失败</a></p>
<pre>.\\.venv\\Scripts\\python.exe scheme_comparison.py --batches {report["batches"]}</pre></html>"""
    (output/"report.html").write_text(text,encoding="utf-8")


def run(output: Path, batches: int=12) -> dict:
    if batches<2:
        raise ValueError("At least two independent batches required")
    output.mkdir(parents=True,exist_ok=True)
    example=output/"example"
    example.mkdir(exist_ok=True)
    records,diagnostics=[],[]
    configurations=[(angle,"opposed") for angle in (0,.5,1,3)]
    configurations += [(1,"B_only"),(3,"B_only")]
    for tilt,mode in configurations:
        print(f"Capture tilted {tilt} deg, {mode}",flush=True)
        for batch in range(batches):
            seed=130000+batch
            try:
                data=capture(seed,tilt,mode,example if tilt==0 and batch==0 else None)
            except VisionError as error:
                for factor in (1,.95,.8,0):
                    for method in METHODS:
                        records.append({"tilt_deg":tilt,"tilt_mode":mode,"factor":factor,
                                        "seed":seed,"method":method,"status":"failed",
                                        "failure_reason":f"Calibration image acquisition: {error}"})
                continue
            cameras=data["cameras"]
            for factor in (1,.95,.8,0):
                models=tuple(estimator_camera(camera,factor) for camera in cameras)
                # Direct residual pixel diagnostic: before any fitted planar map.
                if batch==0:
                    for camera,model in zip(cameras,models):
                        u,v=np.meshgrid(np.linspace(80,camera.width-80,15),
                                        np.linspace(80,camera.height-80,13))
                        ideal=np.column_stack((u.ravel(),v.ravel()))
                        raw=camera.distort((ideal-camera.principal)/camera.focal_px)*camera.focal_px+camera.principal
                        error=np.linalg.norm(undistort_pixels(model,raw)-ideal,axis=1)
                        diagnostics.append({"tilt_deg":tilt,"tilt_mode":mode,"factor":factor,
                                            "camera":camera.name,"p95_residual_px":float(np.percentile(error,95)),
                                            "max_residual_px":float(error.max())})
                detected=[]
                detection_failure=None
                try:
                    for _,pair in data["workpieces"]:
                        detected.append([detect_workpiece_features(image,model)
                                         for image,model in zip(pair,models)])
                except VisionError as error:
                    detection_failure=str(error)
                for method in METHODS:
                    entry={"tilt_deg":tilt,"tilt_mode":mode,"factor":factor,"seed":seed,
                           "method":method,"status":"success"}
                    try:
                        if detection_failure:
                            raise VisionError(f"Shared workpiece detector: {detection_failure}")
                        matrices,rms=calibrate_method(method,data,models)
                        entry.update(
                            maps=[m.tolist() for m in matrices],fit_rms_mm=rms,
                            result=validate_maps(matrices,models,detected,
                                                 [truth for truth,_ in data["workpieces"]]),
                        )
                    except (VisionError,np.linalg.LinAlgError) as error:
                        entry.update(status="failed",failure_reason=str(error))
                    records.append(entry)
    report={"batches":batches,"codebook_version":CODEBOOK_VERSION,
            "statistics":summarize(records),"trials":records,
            "distortion_residual_diagnostics":diagnostics,"gauge_and_ambiguity":gauge_and_ambiguity(),
            "line_reference_mm":ruler()[1].tolist(),"board_reference_mm":board_points()[1].tolist(),
            "pose_truth_only_for_rendering_and_known_motion_controls":POSES,
            "camera_configurations":[
                {"tilt_deg":angle,"mode":mode,"cameras":[
                    {"name":c.name,"center_mm":c.center.tolist(),"rotation":c.rotation.tolist(),
                     "focal_px":c.focal_px,"width":c.width,"height":c.height,
                     "distortion":list(c.distortion)} for c in cameras_at_tilt(angle,mode)
                ]} for angle,mode in configurations
            ]}
    (output/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    write_csv(output/"statistics.csv",report["statistics"])
    write_csv(output/"distortion_residual.csv",diagnostics)
    plot_results(output,report["statistics"])
    write_report(output,report)
    print(f"Report: {(output/'report.html').resolve()}")
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches",type=int,default=12)
    parser.add_argument("--output",type=Path,default=Path("comparison_output"))
    args=parser.parse_args()
    run(args.output,args.batches)
