# Known Limitations & Scientific Safeguards

1. **Radiometric Temperature vs. Relative Intensity**:
   - Standard 8-bit RGB/JPG thermal images (without FLIR/DJI radiometric calibration metadata or floating-point Celsius bands) do **not** contain actual temperature readings. SolarVision AI explicitly marks them as `RELATIVE_INTENSITY_ESTIMATE` and leaves `temperature_value = None` rather than inventing °C values.
2. **Coordinate Reference Systems (CRS)**:
   - Non-georeferenced images are processed strictly in pixel space (`is_georeferenced = False`). GPS coordinates are never fabricated.
3. **AI Model Governance**:
   - Out-of-the-box panel and hotspot analysis uses deterministic local-contrast thermal analysis (`thermal_contrast_v1`).
   - Deep-learning YOLO segmentation (`ai/segmentation/yolo_segmenter.py`) requires a trained weight file registered with `is_trained=True` in `ModelRegistry`; untrained weights raise `UntrainedModelError`.
4. **Windows Packaging with PyQGIS**:
   - PyQGIS links to native C++ QGIS/GDAL/PROJ libraries. For production Windows distribution, prefer running via the OSGeo4W/Conda launcher (`scripts/launch_solarvision.bat`) or packaging with `scripts/build_windows.py` + Inno Setup (`scripts/installer.iss`) from inside a matching Windows QGIS/Conda environment.
