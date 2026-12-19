"""Verify Python, PyQt5, PyQGIS, GDAL, PROJ, Rasterio, and AI runtime compatibility."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from application.startup import inspect_runtime
from core.memory_manager import MemoryManager


def main() -> int:
    env = inspect_runtime()
    hw = MemoryManager().get_status_dict()
    report = {
        "python_version": env.python_version,
        "pyqt5_available": env.pyqt5_available,
        "pyside6_conflict": env.pyside6_conflict,
        "pyqgis_available": env.pyqgis_available,
        "qgis_version": env.qgis_version,
        "gdal_available": env.gdal_available,
        "rasterio_available": env.rasterio_available,
        "torch_available": env.torch_available,
        "cuda_available": env.cuda_available,
        "hardware_profile": hw,
        "package_versions": env.versions,
    }
    print(json.dumps(report, indent=2))
    if env.pyside6_conflict:
        print("ERROR: Incompatible PySide6 conflict detected.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
