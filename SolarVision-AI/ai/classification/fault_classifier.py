"""Solar thermal fault classifier mapping panel-level thermal signatures to the 6 canonical classes."""

from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional

from shapely.geometry import Point, Polygon

from ai.schema import FaultClass, FaultDetection, PanelRecord, SeverityLevel
from gis.crs_manager import GeoTransformInfo
from thermal.radiometry import RadiometricProfile
from thermal.thermal_analyzer import ThermalAnomalyRegion


class FaultClassifier:
    """Classifies panel thermal anomalies into HOTSPOT, MULTI CELL, UNDERPERFORMING, HOTSPOT AREA, NORMAL, or UNKNOWN ANOMALY."""

    @staticmethod
    def classify_panel(
        panel: PanelRecord,
        panel_stats: Dict[str, Any],
        panel_anomalies: List[ThermalAnomalyRegion],
        site_median_signal: float,
        profile: RadiometricProfile,
        geotransform: Optional[GeoTransformInfo] = None,
        model_version: str = "thermal_contrast_v1",
    ) -> FaultDetection:
        panel_poly_px = Polygon(panel.polygon_px)
        panel_area_px = max(1.0, float(panel_poly_px.area))
        panel_mean = float(panel_stats.get("mean", site_median_signal))
        panel_max = float(panel_stats.get("max", panel_mean))
        delta_from_site = panel_mean - site_median_signal

        # Determine fault class from spatial count, area fraction, and thermal elevation
        anom_count = len(panel_anomalies)
        total_anom_area_px = sum(a.area_px for a in panel_anomalies)
        area_ratio = total_anom_area_px / panel_area_px
        max_local_delta = max((a.local_delta for a in panel_anomalies), default=0.0)
        max_z = max((a.z_score for a in panel_anomalies), default=0.0)

        underperf_thresh = 6.0 if profile.is_radiometric else 22.0

        if anom_count == 0:
            if delta_from_site >= underperf_thresh:
                fault_class = FaultClass.UNDERPERFORMING
                confidence = min(0.92, 0.55 + (delta_from_site / (underperf_thresh * 3.0)))
                fault_area_px = panel_area_px
                geom_wkt = panel.geometry_wkt
                cx, cy = panel.centroid_x, panel.centroid_y
                bbox_px = _poly_bbox(panel_poly_px)
            else:
                fault_class = FaultClass.NORMAL
                confidence = 0.90
                fault_area_px = 0.0
                geom_wkt = panel.geometry_wkt
                cx, cy = panel.centroid_x, panel.centroid_y
                bbox_px = _poly_bbox(panel_poly_px)
        else:
            primary = max(panel_anomalies, key=lambda a: a.local_delta)
            if anom_count >= 2 and area_ratio < 0.35:
                fault_class = FaultClass.MULTI_CELL
            elif area_ratio >= 0.20:
                fault_class = FaultClass.HOTSPOT_AREA
            elif max_z >= 3.2:
                fault_class = FaultClass.HOTSPOT
            else:
                fault_class = FaultClass.UNKNOWN_ANOMALY

            confidence = min(0.97, max(0.45, 0.50 + 0.08 * max_z))
            fault_area_px = total_anom_area_px
            bbox_px = primary.bbox_px
            if geotransform is not None:
                cx, cy = geotransform.pixel_to_map(primary.centroid_px[0], primary.centroid_px[1])
                if len(primary.contour_px) >= 3:
                    geom_wkt = Polygon([geotransform.pixel_to_map(x, y) for x, y in primary.contour_px]).wkt
                else:
                    geom_wkt = Point(cx, cy).wkt
            else:
                cx, cy = primary.centroid_px
                geom_wkt = (
                    Polygon(primary.contour_px).wkt
                    if len(primary.contour_px) >= 3
                    else Point(cx, cy).wkt
                )

        severity = FaultClassifier.compute_severity(
            fault_class=fault_class,
            local_delta=max(max_local_delta, max(0.0, delta_from_site)),
            area_ratio=area_ratio,
            is_radiometric=profile.is_radiometric,
        )

        # Convert fault_area to map units if georeferenced
        if geotransform is not None:
            px_w, px_h = geotransform.pixel_size
            fault_area = fault_area_px * px_w * px_h
        else:
            fault_area = fault_area_px

        return FaultDetection(
            detection_id=f"DET-{str(uuid.uuid4())[:8]}",
            panel_no=panel.panel_no,
            fault_type=fault_class.value,
            confidence=round(float(confidence), 4),
            severity=severity.value,
            fault_area=round(float(fault_area), 4),
            temperature_value=round(panel_max, 2) if profile.is_radiometric else None,
            temperature_mode=profile.mode,
            coord_x=round(float(cx), 6),
            coord_y=round(float(cy), 6),
            is_georeferenced=panel.is_georeferenced,
            geometry_wkt=geom_wkt,
            bbox_px=bbox_px,
            model_version=model_version,
            verified_status="UNREVIEWED",
        )

    @staticmethod
    def compute_severity(
        fault_class: FaultClass,
        local_delta: float,
        area_ratio: float,
        is_radiometric: bool,
    ) -> SeverityLevel:
        if fault_class == FaultClass.NORMAL:
            return SeverityLevel.NORMAL
        if is_radiometric:
            # IEC TS 62446-3 inspired delta-T severity tiers
            if local_delta >= 20.0 or (fault_class == FaultClass.HOTSPOT_AREA and area_ratio >= 0.35):
                return SeverityLevel.CRITICAL
            if local_delta >= 12.0 or fault_class == FaultClass.MULTI_CELL:
                return SeverityLevel.HIGH
            if local_delta >= 6.0:
                return SeverityLevel.MEDIUM
            return SeverityLevel.LOW

        # Relative intensity (0-255) tiers when non-radiometric
        if local_delta >= 65.0 or area_ratio >= 0.35:
            return SeverityLevel.CRITICAL
        if local_delta >= 42.0 or fault_class == FaultClass.MULTI_CELL:
            return SeverityLevel.HIGH
        if local_delta >= 25.0:
            return SeverityLevel.MEDIUM
        return SeverityLevel.LOW


def _poly_bbox(poly: Polygon) -> tuple[int, int, int, int]:
    minx, miny, maxx, maxy = poly.bounds
    return (int(minx), int(miny), max(1, int(maxx - minx)), max(1, int(maxy - miny)))
