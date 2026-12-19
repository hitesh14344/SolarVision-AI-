"""PyInstaller Windows desktop packaging script for SolarVision AI."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def build() -> int:
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--windowed",
        "--name",
        "SolarVisionAI",
        "--paths",
        str(ROOT),
        "--hidden-import",
        "pyogrio._geometry",
        "--hidden-import",
        "pyproj",
        "--hidden-import",
        "shapely",
        "--hidden-import",
        "reportlab",
        "--hidden-import",
        "openpyxl",
        str(ROOT / "application" / "main.py"),
    ]
    print("Running:", " ".join(cmd))
    return subprocess.call(cmd, cwd=str(ROOT))


if __name__ == "__main__":
    raise SystemExit(build())
