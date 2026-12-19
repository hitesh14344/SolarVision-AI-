"""Environment compatibility check and PyQGIS / PyQt5 runtime bootstrap."""

from __future__ import annotations

import importlib
import os
import sys
from dataclasses import dataclass
from typing import Dict, Optional

from core.logging_system import get_logger

logger = get_logger("startup")


@dataclass
class RuntimeEnvironment:
    python_version: str
    pyqt5_available: bool
    pyside6_conflict: bool
    pyqgis_available: bool
    qgis_version: str
    gdal_available: bool
    rasterio_available: bool
    torch_available: bool
    cuda_available: bool
    versions: Dict[str, str]


def inspect_runtime() -> RuntimeEnvironment:
    """Verify QGIS, PyQt5, GDAL, PROJ, Rasterio, and AI library compatibility."""
    versions: Dict[str, str] = {}
    packages = [
        "PyQt5",
        "qgis.core",
        "osgeo.gdal",
        "rasterio",
        "pyproj",
        "shapely",
        "geopandas",
        "numpy",
        "scipy",
        "cv2",
        "torch",
        "ultralytics",
        "pyqtgraph",
        "matplotlib",
        "reportlab",
        "pandas",
        "openpyxl",
    ]
    for pkg in packages:
        try:
            mod = importlib.import_module(pkg)
            ver = getattr(mod, "__version__", getattr(mod, "QT_VERSION_STR", "installed"))
            versions[pkg] = str(ver)
        except Exception:
            versions[pkg] = "MISSING"

    # Guard against incompatible PySide6 + PyQt5 mixing
    pyside_loaded = "PySide6" in sys.modules
    if pyside_loaded:
        logger.error("Incompatible PySide6 module detected alongside PyQt5!")

    qgis_ver = "N/A"
    pyqgis_ok = versions.get("qgis.core") != "MISSING"
    if pyqgis_ok:
        try:
            from qgis.core import Qgis  # type: ignore

            qgis_ver = Qgis.QGIS_VERSION
        except Exception:
            qgis_ver = "installed"

    cuda_ok = False
    if versions.get("torch") != "MISSING":
        try:
            import torch  # type: ignore

            cuda_ok = bool(torch.cuda.is_available())
        except Exception:
            cuda_ok = False

    return RuntimeEnvironment(
        python_version=sys.version.split()[0],
        pyqt5_available=versions.get("PyQt5") != "MISSING",
        pyside6_conflict=pyside_loaded,
        pyqgis_available=pyqgis_ok,
        qgis_version=qgis_ver,
        gdal_available=versions.get("osgeo.gdal") != "MISSING",
        rasterio_available=versions.get("rasterio") != "MISSING",
        torch_available=versions.get("torch") != "MISSING",
        cuda_available=cuda_ok,
        versions=versions,
    )


def initialize_qgis_runtime(prefix_path: Optional[str] = None) -> Optional[object]:
    """Initialize QgsApplication when running in a QGIS/OSGeo4W Python environment."""
    try:
        from qgis.core import QgsApplication  # type: ignore

        prefix = prefix_path or os.environ.get("QGIS_PREFIX_PATH", "")
        if prefix:
            QgsApplication.setPrefixPath(prefix, True)
        qgs = QgsApplication(sys.argv, True)
        qgs.initQgis()
        logger.info("PyQGIS runtime initialized (prefix=%s)", prefix or "default")
        return qgs
    except Exception as exc:
        logger.info("PyQGIS not active (%s); using standalone PyQt5 GIS canvas engine.", exc)
        return None
