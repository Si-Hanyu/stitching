"""Install delivered projects from the local Windows/Python 3.10 wheel folder."""

import argparse
from pathlib import Path
import subprocess
import sys


PROJECTS = ("stitching", "pythonProject", "Project2", "PythonProject3_calibborad")


def install(root: Path, project: str):
    if sys.version_info[:2] != (3, 10):
        raise RuntimeError("Run this installer with Python 3.10.")
    wheels = root / "wheelhouse"
    if not wheels.is_dir():
        raise FileNotFoundError(wheels)
    for name in PROJECTS if project == "all" else (project,):
        target = root / name
        environment = target / ".venv"
        subprocess.run([sys.executable, "-m", "venv", str(environment)], check=True)
        python = environment / "Scripts" / "python.exe"
        pip = [str(python), "-m", "pip", "install", "--no-index",
               "--find-links", str(wheels), "--disable-pip-version-check"]
        subprocess.run([*pip, "--upgrade", "pip", "setuptools", "wheel"], check=True)
        subprocess.run([*pip, "-r", str(target / "requirements.lock.txt")], check=True)
        if name == "PythonProject3_calibborad":
            subprocess.run([*pip, "--no-build-isolation", "--no-deps", str(target)], check=True)
        subprocess.run([str(python), "-m", "pip", "check"], check=True)
        print(f"Ready: {target}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", choices=("all", *PROJECTS), default="all")
    args = parser.parse_args()
    install(Path(__file__).resolve().parent, args.project)
