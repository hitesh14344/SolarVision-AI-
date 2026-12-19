"""Geospatial export engine: Shapefile, GeoJSON, GeoPackage, CSV, GeoTIFF, Annotated GeoTIFF, PNG, JPEG."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import geopandas as gpd
import numpy as np
from shapely import wkt as shapely_wkt

from ai.schema import FaultClass, FaultDetection, PanelRecord
from core.logging_system import get_logger
from raster.raster_io import RasterDataset
from thermal.colormaps import apply_thermal_colormap
from thermal.radiometry import RadiometryEngine
from vector.vector_io import VectorIO

logger = get_logger("gis_exporter")

FAULT_COLOR_RGB: Dict[str, Tuple[int, int, int]] = {
    FaultClass.HOTSPOT.value: (255, 59, 48),
    FaultClass.MULTI_CELL.value: (255, 149, 0),
    FaultClass.UNDERPERFORMING.value: (255, 204, 0),
    FaultClass.HOTSPOT_AREA.value: (215, 0, 120),
    FaultClass.NORMAL.value: (52, 199, 89),
    FaultClass.UNKNOWN_ANOMALY.value: (175, 82, 222),
}


class GISExporter:
    """Exports solar inspection detections and panels while strictly preserving CRS, geometry, and attributes."""

    @staticmethod
    def detections_to_geodataframe(
        detections: List[FaultDetection],
        crs_wkt: Optional[str] = None,
    ) -> gpd.GeoDataFrame:
        records = []
        geoms = []
        for d in detections:
            geom = shapely_wkt.loads(d.geometry_wkt) if d.geometry_wkt else None
            geoms.append(geom)
            records.append(
                {
                    "Detect_ID": d.detection_id,
                    "Panel_No": d.panel_no,
                    "Fault_Type": d.fault_type,
                    "Confidence": round(float(d.confidence), 4),
                    "Severity": d.severity,
                    "Fault_Area": round(float(d.fault_area), 4),
                    "Temp_C": d.temperature_value if d.temperature_value is not None else np.nan,
                    "Temp_Mode": d.temperature_mode,
                    "Coord_X": d.coord_x,
                    "Coord_Y": d.coord_y,
                    "GeoRef": bool(d.is_georeferenced),
                    "Model_Ver": d.model_version,
                    "Status": d.verified_status,
                }
            )
        return gpd.GeoDataFrame(records, geometry=geoms, crs=crs_wkt or None)

    @staticmethod
    def export_vector_format(
        detections: List[FaultDetection],
        output_path: str | Path,
        crs_wkt: Optional[str] = None,
    ) -> Path:
        """Export detections to .shp, .geojson, .gpkg, or .csv preserving CRS & attributes."""
        gdf = GISExporter.detections_to_geodataframe(detections, crs_wkt=crs_wkt)
        return VectorIO.save_vector(gdf, output_path, layer_name="solar_fault_detections")

    @staticmethod
    def render_annotated_rgb(
        dataset: RasterDataset,
        panels: List[PanelRecord],
        detections: List[FaultDetection],
        colormap: str = "ironbow",
    ) -> np.ndarray:
        """Render an RGB annotated visualization overlaying panel boundaries, IDs, and fault boxes."""
        profile = RadiometryEngine.detect_profile(dataset)
        arr = dataset.read_window(0, 0, dataset.metadata.width, dataset.metadata.height)
        if arr.shape[0] == 1:
            base_rgb = apply_thermal_colormap(arr[0], colormap=colormap, nodata=dataset.metadata.nodata)
        else:
            rgb = np.transpose(arr[:3], (1, 2, 0))
            if rgb.dtype != np.uint8:
                sig = RadiometryEngine.extract_thermal_signal(arr, profile)
                base_rgb = apply_thermal_colormap(sig, colormap=colormap)
            else:
                base_rgb = rgb.copy()

        canvas = base_rgb.copy()
        det_by_panel = {d.panel_no: d for d in detections}

        for p in panels:
            det = det_by_panel.get(p.panel_no)
            color = FAULT_COLOR_RGB.get(det.fault_type, (52, 199, 89)) if det else (52, 199, 89)
            pts = np.array([[int(round(x)), int(round(y))] for x, y in p.polygon_px], dtype=np.int32)
            if len(pts) >= 3:
                cv2.polylines(canvas, [pts], isClosed=True, color=color, thickness=2)
                cx = int(np.mean(pts[:, 0]))
                cy = int(np.mean(pts[:, 1]))
                label = p.panel_no if (not det or det.fault_type == FaultClass.NORMAL.value) else f"{p.panel_no}:{det.fault_type}"
                cv2.putText(
                    canvas,
                    label,
                    (max(2, cx - 22), max(14, cy)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    canvas,
                    label,
                    (max(2, cx - 22), max(14, cy)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    color,
                    1,
                    cv2.LINE_AA,
                )

        # Highlight hotspot bounding boxes
        for d in detections:
            if d.fault_type == FaultClass.NORMAL.value:
                continue
            x, y, w, h = d.bbox_px
            if w > 0 and h > 0:
                color = FAULT_COLOR_RGB.get(d.fault_type, (255, 59, 48))
                cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 2)

        return canvas

    @staticmethod
    def export_annotated_raster(
        dataset: RasterDataset,
        panels: List[PanelRecord],
        detections: List[FaultDetection],
        output_path: str | Path,
        colormap: str = "ironbow",
    ) -> Path:
        """Export Annotated GeoTIFF, PNG, or JPEG preserving GeoTransform & CRS for GeoTIFF."""
        annotated_rgb = GISExporter.render_annotated_rgb(dataset, panels, detections, colormap=colormap)
        chw = np.transpose(annotated_rgb, (2, 0, 1))
        return RasterDataset.write_raster(
            chw,
            output_path,
            geotransform=dataset.metadata.geotransform,
            crs_wkt=dataset.metadata.crs_info.wkt or None,
            tags={"generated_by": "SolarVision AI", "annotated": "true"},
        )

    @staticmethod
    def export_raw_geotiff(dataset: RasterDataset, output_path: str | Path) -> Path:
        arr = dataset.read_window(0, 0, dataset.metadata.width, dataset.metadata.height)
        return RasterDataset.write_raster(
            arr,
            output_path,
            geotransform=dataset.metadata.geotransform,
            crs_wkt=dataset.metadata.crs_info.wkt or None,
            nodata=dataset.metadata.nodata,
            tags=dataset.metadata.tags,
            build_overviews=True,
        )
