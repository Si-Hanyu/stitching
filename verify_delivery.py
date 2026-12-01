"""Run delivered tests and examples with separately installed environments."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import time


def verify(root: Path, environments: Path | None = None):
    log_dir = root / "verification"
    log_dir.mkdir(parents=True, exist_ok=True)
    tasks = {
        "stitching": [
            ["-B", "-m", "unittest", "discover", "-v"],
            ["-B", "example.py", "--output", str(Path("output") / "example")],
        ],
        "pythonProject": [
            ["-B", "-m", "unittest", "discover", "-s", "tests", "-v"],
            ["-B", "example.py", "--output-dir", "example_output"],
        ],
        "Project2": [
            ["-B", "-m", "unittest", "discover", "-v"],
            ["-B", "cli.py", "--input", str(Path("examples") / "calibration.json"),
             "--output", str(Path("output") / "mapping.json")],
            ["-B", "verify_synthetic.py", "--output", str(Path("output") / "verification.png"),
             "--json", str(Path("output") / "verification.json")],
            ["-B", "plot_calibration_trajectory.py"],
        ],
        "PythonProject3_calibborad": [
            ["-B", "-m", "pytest", "-q", "-p", "no:cacheprovider"],
            ["-B", str(Path("examples") / "delivery_demo.py")],
            ["-B", str(Path("examples") / "gui_smoke.py")],
        ],
    }
    results = []
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="1", MPLBACKEND="Agg")
    for name, commands in tasks.items():
        interpreter = ((environments / name if environments else root / name / ".venv")
                       / "Scripts" / "python.exe")
        if not interpreter.is_file():
            raise FileNotFoundError(interpreter)
        env["PATH"] = str(interpreter.parent) + os.pathsep + os.environ.get("PATH", "")
        for i, args in enumerate([["-m", "pip", "check"], *commands]):
            started = time.monotonic()
            completed = subprocess.run([str(interpreter), *args], cwd=root / name,
                                       env=env, capture_output=True, timeout=600)
            output = completed.stdout + completed.stderr
            log = log_dir / f"{name}_{i}.log"
            log.write_bytes(output)
            entry = {"project": name, "command": ["python", *args],
                     "exit_code": completed.returncode, "seconds": round(time.monotonic()-started, 2),
                     "log": str(log.relative_to(root))}
            results.append(entry)
            report = {"version": "1.0.0", "python": "3.10", "platform": "Windows x64",
                      "checked_at": datetime.now(timezone.utc).isoformat(), "checks": results}
            (root / "VALIDATION.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(f"{name}: {' '.join(args)} -> {completed.returncode}", flush=True)
            if completed.returncode:
                raise RuntimeError(f"Delivery verification failed: {log}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--environments", type=Path)
    args = parser.parse_args()
    verify(args.root.resolve(), args.environments.resolve() if args.environments else None)
