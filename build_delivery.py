"""Stage four portable projects, manifests and delivery ZIP files."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile


VERSION = "1.0.0"
EXCLUDED = {".venv", "venv", ".idea", "__pycache__", ".pytest_cache",
            ".mypy_cache", ".ruff_cache", ".git", "delivery", "output", ".delivery-check",
            "example_output", "build", "dist"}
HISTORICAL = {"recovery", "精度评估", "精度评估9.15", "运行日志"}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(data)
    return digest.hexdigest()


def copy_tree(source, target, exclude=EXCLUDED):
    for path in sorted(source.iterdir()):
        if path.name in exclude or path.name.endswith((".pyc", ".pyo", ".egg-info")):
            continue
        destination = target / path.name
        if path.is_dir():
            destination.mkdir(parents=True, exist_ok=True)
            copy_tree(path, destination, exclude)
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)


def write_manifest(root):
    files = [
        {"path": str(path.relative_to(root)), "bytes": path.stat().st_size, "sha256": sha256(path)}
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "MANIFEST.json"
        and not any(part in EXCLUDED or part.endswith(".egg-info") for part in path.relative_to(root).parts)
    ]
    (root / "MANIFEST.json").write_text(
        json.dumps({"version": VERSION, "files": files}, ensure_ascii=False, indent=2), encoding="utf-8")


def verify_manifest(root):
    data = json.loads((root / "MANIFEST.json").read_text(encoding="utf-8"))
    for entry in data["files"]:
        path = root / entry["path"]
        if not path.is_file() or path.stat().st_size != entry["bytes"] or sha256(path) != entry["sha256"]:
            raise ValueError(f"Delivery file check failed: {path}")
    return len(data["files"])


def archive(root, destination, prefix):
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for file in sorted(root.rglob("*")):
            relative = file.relative_to(root)
            if (file.is_file()
                    and not any(part in EXCLUDED or part.endswith(".egg-info") for part in relative.parts)):
                z.write(file, str(Path(prefix) / relative))


def stage(output, projects_root):
    sources = {
        "stitching": Path(__file__).resolve().parent,
        "pythonProject": projects_root / "pythonProject",
        "Project2": projects_root / "Project2",
        "PythonProject3_calibborad": projects_root / "PythonProject3_calibborad",
    }
    if output.exists():
        raise FileExistsError(f"Choose an empty delivery directory: {output}")
    for source in sources.values():
        if not source.is_dir():
            raise FileNotFoundError(source)
    # Keep package copies outside source traversals.
    for source in sources.values():
        if output == source or output in source.parents:
            raise ValueError("Delivery directory must be separate from project roots.")
    output.mkdir(parents=True)
    for name, source in sources.items():
        target = output / name
        excluded = EXCLUDED | (HISTORICAL if name == "pythonProject" else set())
        # A delivery path within stitching is excluded by its exact first component.
        if output.is_relative_to(source):
            excluded = excluded | {output.relative_to(source).parts[0]}
        copy_tree(source, target, excluded)
        readme = target / "README.md"
        if readme.exists():
            lines = readme.read_text(encoding="utf-8").splitlines()
            omit = EXCLUDED | (HISTORICAL if name == "pythonProject" else set())
            lines = [line for line in lines if not any(
                line.startswith(f"| `{item}` |") for item in omit)]
            readme.write_text("\n".join(lines)+"\n", encoding="utf-8")
        (target / "VERSION").write_text(VERSION+"\n", encoding="utf-8")
    dependency = sources["pythonProject"] / "main.py"
    bundled = output / "stitching" / "external" / "distortion_calibration.py"
    bundled.parent.mkdir(parents=True)
    shutil.copy2(dependency, bundled)
    (bundled.parent / "SOURCE.json").write_text(json.dumps({
        "project": "pythonProject", "file": "main.py", "sha256": sha256(dependency),
        "version": VERSION,
    }, indent=2), encoding="utf-8")
    archives = output / "archives"
    archives.mkdir()
    with zipfile.ZipFile(archives / "pythonProject-history.zip", "w",
                         compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for name in sorted(HISTORICAL):
            source = sources["pythonProject"] / name
            if source.is_dir():
                for file in sorted(source.rglob("*")):
                    if file.is_file() and "__pycache__" not in file.parts:
                        z.write(file, str(Path(name) / file.relative_to(source)))
    (output / "README.md").write_text(
        "# 标定与双相机测量工具\n\n"
        f"版本：{VERSION}，运行环境：Python 3.10。\n\n"
        "| 目录 | 内容 |\n| --- | --- |\n"
        "| `stitching` | 双相机测量仿真、报告与误差分析 |\n"
        "| `pythonProject` | 多图畸变标定与图形界面 |\n"
        "| `Project2` | 双高度手眼标定和高度补偿 |\n"
        "| `PythonProject3_calibborad` | 编码标定板生成、识别与双相机映射 |\n"
        "| `archives` | 历史精度评估、运行日志与恢复代码 |\n\n"
        "每个项目的 README 列出安装、运行和示例命令。"
        "`MANIFEST.json` 列出交付文件的大小与 SHA256。\n\n"
        "## 离线安装\n\n"
        "安装 Python 3.10 后，在本目录打开 PowerShell：\n\n"
        "```powershell\npy -3.10 install.py\n"
        "py -3.10 install.py --project pythonProject\n```\n\n"
        "`wheelhouse` 提供 Windows x64、Python 3.10 的依赖包。"
        "每个项目的 `requirements.lock.txt` 保存验证时使用的依赖版本。\n\n"
        "## 运行检查\n\n"
        "```powershell\npy -3.10 stitching\\verify_delivery.py --root .\n```\n\n"
        "`VALIDATION.json` 保存运行结果，`verification` 保存检查日志。\n",
        encoding="utf-8")
    shutil.copy2(Path(__file__).with_name("delivery_install.py"), output / "install.py")
    return sources


def finalize(output):
    checksums = {}
    examples = {
        "stitching": Path("output") / "example",
        "pythonProject": Path("example_output"),
        "Project2": Path("output"),
        "PythonProject3_calibborad": Path("example_output"),
    }
    for name in ("stitching", "pythonProject", "Project2", "PythonProject3_calibborad"):
        root = output / name
        reference = root / examples[name]
        if reference.is_dir():
            copy_tree(reference, root / "examples" / "results")
            readme = root / "README.md"
            note = "\n本次示例的图片和计算结果保存在 `examples\\results`。\n"
            text = readme.read_text(encoding="utf-8")
            if note.strip() not in text:
                readme.write_text(text.rstrip()+"\n"+note, encoding="utf-8")
        write_manifest(root)
        count = verify_manifest(root)
        zipped = output / f"{name}-{VERSION}.zip"
        archive(root, zipped, name)
        with zipfile.ZipFile(zipped) as z:
            damaged = z.testzip()
            if damaged:
                raise ValueError(f"ZIP check failed: {damaged}")
        checksums[zipped.name] = sha256(zipped)
        print(f"{name}: {count} files, ZIP {zipped.stat().st_size / 1024**2:.1f} MB", flush=True)
    for zipped in sorted((output / "archives").glob("*.zip")):
        with zipfile.ZipFile(zipped) as z:
            if z.testzip():
                raise ValueError(f"Archive check failed: {zipped}")
        checksums[str(zipped.relative_to(output))] = sha256(zipped)
    if (output / "wheelhouse").is_dir():
        checksums.update({
            str(wheel.relative_to(output)): sha256(wheel)
            for wheel in sorted((output / "wheelhouse").iterdir()) if wheel.is_file()
        })
    bundle = output / f"all-projects-{VERSION}.zip"
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for file in sorted(output.rglob("*")):
            relative = file.relative_to(output)
            if (not file.is_file() or (len(relative.parts) == 1 and file.suffix == ".zip")
                    or file.name == "SHA256SUMS.json"
                    or any(part in EXCLUDED or part.endswith(".egg-info") for part in relative.parts)):
                continue
            z.write(file, str(Path(f"delivery-{VERSION}") / relative))
    with zipfile.ZipFile(bundle) as z:
        if z.testzip():
            raise ValueError(f"Bundle check failed: {bundle}")
    checksums[bundle.name] = sha256(bundle)
    (output / "SHA256SUMS.json").write_text(json.dumps(checksums, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--projects-root", type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "delivery")
    parser.add_argument("--finalize", action="store_true")
    args = parser.parse_args()
    if args.finalize:
        finalize(args.output.resolve())
    else:
        if args.projects_root is None:
            parser.error("--projects-root is required for staging")
        stage(args.output.resolve(), args.projects_root.resolve())
        print(f"Staged delivery at {args.output}")
