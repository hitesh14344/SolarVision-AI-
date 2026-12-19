"""Desktop application entry point for SolarVision AI – Professional Geospatial Intelligence Platform."""

from __future__ import annotations

import sys

from application.configuration import AppConfig
from application.startup import initialize_qgis_runtime, inspect_runtime
from core.logging_system import get_logger, setup_logging


def main() -> int:
    setup_logging()
    logger = get_logger("main")
    config = AppConfig.load()
    env = inspect_runtime()
    logger.info(
        "Starting %s v%s | Python %s | PyQt5=%s | PyQGIS=%s (%s) | CUDA=%s",
        config.app_name,
        config.version,
        env.python_version,
        env.pyqt5_available,
        env.pyqgis_available,
        env.qgis_version,
        env.cuda_available,
    )

    if env.pyside6_conflict:
        logger.critical("PySide6 conflict detected. Launch SolarVision AI in a clean PyQt5/QGIS environment.")
        return 2

    if not env.pyqt5_available:
        print(
            "ERROR: PyQt5 is not installed in this Python environment.\n"
            "Launch SolarVision AI using QGIS's Python environment (scripts/launch_solarvision.bat) "
            "or install dependencies via requirements.txt."
        )
        return 1

    from PyQt5.QtWidgets import QApplication

    qgs_app = initialize_qgis_runtime(config.qgis_prefix_path or None)
    app = qgs_app if qgs_app is not None else QApplication(sys.argv)
    app.setApplicationName(config.app_name)
    app.setApplicationVersion(config.version)

    from gui.main_window import SolarVisionMainWindow
    from gui.theme import DARK_GIS_QSS

    app.setStyleSheet(DARK_GIS_QSS)
    window = SolarVisionMainWindow(config=config, runtime_env=env)
    window.showMaximized()

    exit_code = app.exec_()
    if qgs_app is not None:
        qgs_app.exitQgis()
    return int(exit_code)


if __name__ == "__main__":
    raise SystemExit(main())
