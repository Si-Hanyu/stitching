# 双相机测量仿真

Python 3.10，版本见 `VERSION`。

## 安装与示例

在项目目录打开 PowerShell：

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
.\.venv\Scripts\python.exe -B example.py --output output\example
.\.venv\Scripts\python.exe -B -m unittest discover -v
```

示例生成圆点、棋盘格和工件图片，在 `output\example\result.json` 保存定位与尺寸误差。坐标长度统一使用 mm，像素坐标按 `(u,v)`，图像原点位于左上角。每台相机的平面映射将去畸变像素换算到同一毫米坐标系。

完整叠加实验：

```powershell
.\.venv\Scripts\python.exe unified_print_experiment.py --trials 1000 --pixel-batches 3
```

交付包的 `external\distortion_calibration.py` 提供多图畸变算法。`--algorithm` 可指定其他算法文件，环境变量 `DISTORTION_ALGORITHM` 也可指定路径。

## 文档

| 文件 | 内容 |
| --- | --- |
| `printed-calibration-board-summary.md` | 打印标定板的仿真条件、测量误差和长期一致性 |
| `measurement-scheme-comparison.md` | 双相机测量方案比较 |
| `ruler-vs-board-simulation-comparison.md` | 一维编码尺与二维标定板的仿真对比 |

## 仿真程序与结果

结果目录包含报告、图片和数据。报告文件为 `report.html`，`image_output` 和 `simulation_output` 的结果文件分别为 `image_report.json` 和 `report.json`。

| 程序 | 用途 | 结果目录 |
| --- | --- | --- |
| `unified_print_experiment.py` | 多种误差叠加后的标定与测量仿真 | `unified_print_output` |
| `print_target_experiment.py` | 普通圆点与棋盘格比较、打印误差分析 | `print_target_output` |
| `print_lifecycle_experiment.py` | 纸张伸缩、磨损和重复使用分析 | `print_lifecycle_output` |
| `paper_board_experiment.py` | 编码圆环纸板的打印、拼贴和翘曲分析 | `paper_output` |
| `scheme_comparison.py` | 一维编码尺与二维板的同条件比较 | `comparison_output` |
| `ruler_experiment.py` | 一维编码尺多次平面移动标定 | `ruler_output` |
| `realistic_experiment.py` | 多图畸变标定与工件测量 | `realistic_output` |
| `frontal_experiment.py` | 相机正对、倾斜及标定后漂移比较 | `frontal_output` |
| `orientation_experiment.py` | 编码圆环方向与镜像识别 | `orientation_output` |
| `image_simulation.py` | 图像生成、圆环检测、工件边缘提取与标定板导出 | `image_output` |
| `main.py` | 相机投影、平面映射及基础几何仿真 | `simulation_output` |

`example.py` 为快速示例，`build_delivery.py` 生成四项目交付目录、文件校验清单和压缩包。

## 测试文件

| 文件 | 检查内容 |
| --- | --- |
| `test_simulation.py` | 基础几何、投影、畸变与尺寸计算 |
| `test_image_simulation.py` | 圆环检测、图像测量与图纸导出 |
| `test_marker_orientation.py` | 编码圆环方向与镜像识别 |
| `test_realistic_experiment.py` | 外部畸变参数转换与测量 |
| `test_paper_board_experiment.py` | 纸板尺度、贴装及面高误差 |
| `test_print_target_experiment.py` | 圆点、棋盘格检测及打印比例误差 |
| `test_print_lifecycle_experiment.py` | 纸张循环变化与误差统计 |
| `test_unified_print_experiment.py` | 多因素叠加、相机变化与坐标计算 |
| `test_delivery.py` | 文件清单校验与交付包生成 |

## 环境文件

| 文件或目录 | 用途 |
| --- | --- |
| `requirements.txt` | Python 依赖清单 |
| `requirements.lock.txt` | 验证使用的依赖版本 |

本次示例的图片和计算结果保存在 `examples\results`。
