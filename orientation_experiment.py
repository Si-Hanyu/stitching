"""Verify ring identity, image direction and mirror state on actual pixel images."""

from __future__ import annotations

import argparse
import html
import json
from dataclasses import replace
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from image_simulation import (
    CODEBOOK_VERSION, Imaging, VisionError, codebook, detect_markers,
    draw_marker_orientation, frame_mirrored, render_fixture, save_image,
    verify_marker_handedness,
)
from main import Fixture, standard_points, tilt_camera, write_csv
from ruler_experiment import cameras_at_tilt, ruler, trial


def angular_error(measured: float, expected: float) -> float:
    return abs((measured-expected+180) % 360-180)


def expected_angle(camera, point, identifier: int, rotation_deg: float,
                   diameter_mm: float, flip: int | None) -> float:
    theta=np.deg2rad(rotation_deg+identifier*17)
    reference=point+diameter_mm*.3*np.array([np.cos(theta),np.sin(theta),0])
    projected=camera.project(np.array([point,reference]))
    vector=projected[1]-projected[0]
    if flip in (1,-1):
        vector[0]*=-1
    if flip in (0,-1):
        vector[1]*=-1
    return float(np.rad2deg(np.arctan2(-vector[1],vector[0])) % 360)


def run(output: Path) -> dict:
    output.mkdir(parents=True,exist_ok=True)
    tilted=tilt_camera(45)
    setups=(
        ("ruler_frontal",cameras_at_tilt(0),ruler(),20),
        ("ruler_tilt3",cameras_at_tilt(3),ruler(),20),
        ("board_tilt45",(tilted,replace(tilted,center=tilted.center+[1500,0,0])),
         standard_points(Fixture(6,.35,60)),60),
    )
    rows,illustrations=[],[]
    for setup,cameras,geometry,diameter in setups:
        ids,points=geometry
        for camera_index,camera in enumerate(cameras):
            for rotation in (0,37,179):
                image=render_fixture(
                    camera,Fixture(6,.25,diameter),np.random.default_rng(42+rotation),
                    Imaging(),rotation_deg=rotation,marker_data=geometry,
                )
                for label,flip in (("normal",None),("horizontal",1),("vertical",0),("rotate180",-1)):
                    transformed=image if flip is None else cv2.flip(image,flip)
                    mirrored=flip in (0,1)
                    row={"setup":setup,"camera":camera_index,"rotation_deg":rotation,
                         "transform":label,"expected_mirrored":mirrored,
                         "expected_ids":ids[camera_index*6:(camera_index+1)*6].tolist(),
                         "status":"success","markers":[],"rejected":[]}
                    overlay=cv2.cvtColor(transformed,cv2.COLOR_GRAY2BGR)
                    try:
                        markers,rejected=detect_markers(transformed)
                        row["rejected"]=rejected
                        actual_mirror=frame_mirrored(markers)
                        if actual_mirror!=mirrored:
                            raise VisionError("Wrong decoded mirror sign")
                        if {m.identifier for m in markers}!=set(row["expected_ids"]):
                            raise VisionError("Missing or wrong IDs")
                        for marker in markers:
                            angle=expected_angle(camera,points[marker.identifier-1],
                                                 marker.identifier,rotation,diameter,flip)
                            row["markers"].append({
                                "id":marker.identifier,"orientation_deg":marker.orientation_deg,
                                "expected_deg":angle,
                                "angle_error_deg":angular_error(marker.orientation_deg,angle),
                                "center_px":marker.ellipse_center.tolist(),
                                "is_mirrored":marker.is_mirrored,
                                "direction_margin_bits":marker.direction_margin_bits,
                                "bit_errors":marker.bit_errors,
                            })
                            draw_marker_orientation(overlay,marker)
                            cv2.putText(overlay,str(marker.identifier),
                                        tuple(np.rint(marker.ellipse_center+[0,-18]).astype(int)),
                                        cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,255),1)
                        if max(m["angle_error_deg"] for m in row["markers"])>5:
                            raise VisionError("Image direction error exceeds 5-degree verification limit")
                        try:
                            verify_marker_handedness(markers)
                            rejected_as_mirror=False
                        except VisionError:
                            rejected_as_mirror=True
                        if rejected_as_mirror!=mirrored:
                            raise VisionError("Measurement pipeline mirror gate behaved incorrectly")
                        row["measurement_gate_rejected"]=rejected_as_mirror
                    except VisionError as error:
                        row.update(status="failed",failure_reason=str(error))
                    rows.append(row)
                    if camera_index==0 and rotation==37:
                        name=f"{setup}_{label}.png"
                        save_image(output/name,overlay)
                        illustrations.append((setup,label,name))
    # Pixel path now checks code-derived handedness before using its y-axis convention.
    ruler_result=trial(110000,0,5)
    successes=[r for r in rows if r["status"]=="success"]
    errors=[m["angle_error_deg"] for r in successes for m in r["markers"]]
    report={
        "codebook_version":CODEBOOK_VERSION,"codebook":codebook().astype(int).tolist(),
        "angle_convention":"Raw image direction of the sector-zero boundary: 0=right, positive toward image top",
        "mirrored_convention":"False=front-face canonical print; True=opposite angular traversal",
        "attempted_images":len(rows),"successful_images":len(successes),
        "angle_error_p95_deg":float(np.percentile(errors,95)) if errors else None,
        "angle_error_max_deg":float(max(errors)) if errors else None,
        "cases":rows,"ruler_with_handedness_verification":ruler_result,
    }
    (output/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    (output/"codebook.json").write_text(json.dumps({
        "version":CODEBOOK_VERSION,"words":codebook().astype(int).tolist(),
        "mounting_angle_deg":{str(i):i*17 % 360 for i in range(1,13)},
    },indent=2),encoding="utf-8")
    write_csv(output/"detections.csv",[
        {**{k:r[k] for k in ("setup","camera","rotation_deg","transform","status")},
         **marker} for r in rows for marker in r["markers"]
    ])
    fig,axes=plt.subplots(3,4,figsize=(15,10))
    for ax,(setup,label,name) in zip(axes.flat,illustrations):
        image=cv2.imread(str(output/name))
        case=next(r for r in rows if r["setup"]==setup and r["camera"]==0
                  and r["rotation_deg"]==37 and r["transform"]==label)
        if case["markers"]:
            centers=np.array([m["center_px"] for m in case["markers"]])
            x0,y0=np.maximum(np.floor(centers.min(axis=0)-65),0).astype(int)
            x1,y1=np.minimum(np.ceil(centers.max(axis=0)+65),
                             [image.shape[1],image.shape[0]]).astype(int)
            image=image[y0:y1,x0:x1]
        ax.imshow(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
        ax.set_title(f"{setup} / {label}",fontsize=8)
        ax.axis("off")
    fig.suptitle("Green arrows: front-face direction; orange arrows: mirrored print/image")
    fig.tight_layout()
    fig.savefig(output/"directions.png",dpi=160)
    plt.close(fig)
    body="".join(
        "<tr>"+"".join(f"<td>{html.escape(str(v))}</td>" for v in (
            r["setup"],r["camera"],r["rotation_deg"],r["transform"],
            r["status"],r.get("measurement_gate_rejected","—"),
            f'{max(m["angle_error_deg"] for m in r["markers"]):.3f}' if r["markers"] else "—",
            r.get("failure_reason",""),
        ))+"</tr>" for r in rows
    )
    text=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>圆环方向与镜像验证</title>
<style>body{{font-family:Arial,"Microsoft YaHei";max-width:1250px;margin:30px auto;line-height:1.8}}
img{{max-width:100%}}table{{border-collapse:collapse;font-size:12px}}td,th{{border:1px solid #ccc;padding:5px}}
.note{{background:#fff1cc;padding:15px}}</style>
<h1>圆环编码方向、镜像判别及测量入口核验</h1>
<p>码表版本：<b>{CODEBOOK_VERSION}</b>。成功 {len(successes)}/{len(rows)} 张，
成功图中的方向误差P95={report["angle_error_p95_deg"]:.3f}°，
最大={report["angle_error_max_deg"]:.3f}°。方向从像素求出，真值仅用于评价。</p>
<p>12枚16扇区码均要求：非平凡旋转、自身镜像的任意旋转、不同ID的正反遍历之间，
汉明距离不低于4。最多允许1位误码，ID与镜像方向各要求至少2位判别余量；不可靠则拒绝。</p>
<p>报告方向是<b>编码第0扇区起始边界在原图中的投影方向</b>，0°向右、正角朝图像上方，
斜视下采用椭圆仿射归一化。结合已知安装角可换算标尺方向。</p>
<img src="directions.png">
<h2>镜像与旋转不同</h2><p>水平或垂直翻转改变手性，均应读为镜像；180°旋转不改变手性，
只改变方向。两种镜像无法仅凭一个mirror布尔值区分具体是哪种SDK操作，
因此程序<b>不会擅自水平翻转图片后继续测量</b>。测量入口预期正面非镜像，
发现镜像、混合手性或方向判别不足时拒绝，需先统一图像流并使镜头校正参数与之匹配。</p>
<h2>一维尺接入结果</h2><p>五次摆放、两台相机的全部观测已核验非镜像后才进入相似求解。
该示例最坏尺寸误差为{ruler_result["worst_dimension_error_mm"]:.5f} mm；
不把解码角度作为精密二维标定约束。仅用圆心的解析测试仍需明确给定坐标手性约定。</p>
<div class="note"><b>码表：</b>本版通过旋转与镜像之间的编码差异识别方向。
本次使用20 mm尺和60 mm板，图像包含噪声、模糊和倾斜。码表与安装角见 codebook.json。</div>
<table><tr><th>场景</th><th>相机</th><th>附加转角</th><th>图像变换</th><th>解码状态</th>
<th>测量入口拒绝</th><th>最大角误差°</th><th>失败原因</th></tr>{body}</table>
<p><a href="report.json">完整结果</a> · <a href="detections.csv">逐标记数据</a> ·
<a href="codebook.json">本版码表与示例安装角</a></p>
<pre>.\\.venv\\Scripts\\python.exe orientation_experiment.py</pre></html>"""
    (output/"report.html").write_text(text,encoding="utf-8")
    print(f"Decoded {len(successes)}/{len(rows)} images; max direction error "
          f"{report['angle_error_max_deg']:.3f} deg")
    print(f"Report: {(output/'report.html').resolve()}")
    if len(successes)!=len(rows):
        raise VisionError("Orientation verification had failures; see saved report")
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("orientation_output"))
    args=parser.parse_args()
    run(args.output)
