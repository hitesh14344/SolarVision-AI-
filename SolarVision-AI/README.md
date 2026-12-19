# SolarVision AI – Professional Geospatial Intelligence Platform

A modular Windows desktop GIS and thermal solar inspection application built with **Python 3.11**, **PyQt5**, **PyQGIS**, **GDAL/Rasterio**, **GeoPandas/Shapely**, **OpenCV**, **PyTorch/YOLO**, and **SQLite (`.svai`)**, inspired by the desktop workflows of Agisoft Metashape Professional, ArcGIS Pro, and QGIS.

## Key Capabilities

- **Desktop Ribbon & Dockable Workspace**: 10 functional ribbon tabs (`Project`, `Home`, `View`, `Raster`, `Vector`, `Analysis`, `AI Detection`, `Processing`, `Tools`, `Help`), movable/hideable Left/Right/Bottom docks, multi-tab GIS Map Canvas, and a dedicated Side-by-Side Solar AI Inspection Workspace.
- **Native `.svai` Project System**: SQLite-backed project files storing layers, z-order, styling, CRS, map extent, detected panels, fault classifications, processing history, export configs, autosave snapshots, crash recovery, and relative/absolute path repair.
- **Non-Destructive Raster & Thermal Engine**: Windowed reading, overlapping tiles, internal overviews, Ironbow/Inferno/Plasma/White-Hot/Black-Hot colormaps, CLAHE contrast enhancement, local-contrast MAD anomaly detection, and strict separation of calibrated radiometric temperatures (`°C`) vs. relative intensity estimates (`0–255`).
- **Solar Panel AI & Numbering Engine**: Panel boundary detection with partial-edge handling and Shapely IoU NMS deduplication, automatic `U1..U20` / `D1..D20` and custom row/column numbering, duplicate ID checking, 6-class fault classification (`HOTSPOT`, `MULTI CELL`, `UNDERPERFORMING`, `HOTSPOT AREA`, `NORMAL`, `UNKNOWN ANOMALY`), manual verification/correction, YOLO-seg dataset export, model version registry (blocking untrained weights from production inference), and multi-class evaluation metrics.
- **GIS Vector & Processing Toolbox**: Full support for SHP, GeoJSON, GPKG, KML, and CSV with coordinates; buffer, clip, intersect, dissolve, union, merge, spatial join, reproject, and polygonize tools.
- **Geospatial Exports & Reports**: Export to Shapefile, GeoJSON, GeoPackage, CSV, GeoTIFF, Annotated GeoTIFF, PNG, JPEG, multi-sheet styled Excel (`.xlsx`), and ReportLab PDF reports with fault snapshots.

## Quick Start (Windows + QGIS LTR)

1. Install **QGIS 3.34+ LTR** (OSGeo4W) or create the Conda environment:
   ```bash
   conda env create -f environment.yml
   conda activate solarvision-ai
   ```
2. Verify your runtime environment (ensures PyQt5/PyQGIS compatibility with no PySide6 conflict):
   ```bash
   python scripts/verify_environment.py
   ```
3. Launch the desktop application:
   ```bash
   scripts\launch_solarvision.bat
   ```
   Or directly inside your active environment:
   ```bash
   python -m application.main
   ```

## Running the Automated Test Suite

```bash
python -m unittest discover -s tests -v
```

## License

Licensed under **GNU GPL v3.0 or later** (`GPL-3.0-or-later`) for compatibility with PyQt5 and QGIS. See `LICENSE` for details.
