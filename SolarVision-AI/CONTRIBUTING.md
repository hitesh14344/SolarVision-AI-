# Contributing to SolarVision AI

## Development Rules
1. Keep PyQt5 and QGIS compatibility intact; never introduce PySide6 imports.
2. Never modify original user rasters in place; all processing tools must write to new output paths.
3. Never fabricate GPS coordinates for non-georeferenced imagery or measured temperatures for uncalibrated RGB/JPG files.
4. Never ship untrained AI weights as production-ready; register trained models via `ai/models/model_registry.py` with evaluation metrics.
5. Run `python -m unittest discover -s tests -v` before opening a pull request.
