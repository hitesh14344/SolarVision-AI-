"""End-to-end solar thermal inspection service linking raster, thermal analysis, panel numbering, and GIS faults."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

import cv2
import numpy as np
from shapely.geometry import Polygon

from ai.classification.fault_classifier import FaultClassifier
from ai.detection.panel_detector import PanelDetector
from ai.schema import FaultClass, FaultDetection, PanelRecord
from core.logging_system import get_logger
from raster.raster_io import RasterDataset
from solar.panel_numbering import NamingConvention, PanelNumberingEngine
from thermal.radiometry import RadiometricProfile, RadiometryEngine
from thermal.thermal_analyzer import ThermalAnalyzer, ThermalAnomalyRegion

logger = get_logger("inspection_service")


@dataclass
class InspectionResult:
    raster_path: str
    radiometric_profile: RadiometricProfile
    panels: List[PanelRecord]
    detections: List[FaultDetection]
    summary: Dict[str, Any]


class SolarInspectionService:
    """Runs complete panel detection, numbering, intra-panel thermal anomaly analysis, and manual verification."""

    @staticmethod
    def _detect_panel_internal_anomalies(
        signal: np.ndarray,
        panel_poly_px: Polygon,
        profile: RadiometricProfile,
        z_threshold: float = 3.2,
    ) -> List[ThermalAnomalyRegion]:
        """Detect hot anomalies strictly relative to the panel's own interior baseline (avoids ground-edge false positives)."""
        h, w = signal.shape[:2]
        minx, miny, maxx, maxy = panel_poly_px.bounds
        x0 = max(0, int(np.floor(minx)))
        y0 = max(0, int(np.floor(miny)))
        x1 = min(w, int(np.ceil(maxx)))
        y1 = min(h, int(np.ceil(maxy)))
        if x1 <= x0 + 4 or y1 <= y0 + 4:
            return []

        sub = signal[y0:y1, x0:x1].astype(np.float32)
        mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        coords = np.array(
            [[int(round(px - x0)), int(round(py - y0))] for px, py in panel_poly_px.exterior.coords],
            dtype=np.int32,
        )
        cv2.fillPoly(mask, [coords], 1)
        # Slightly erode panel mask by 2px to exclude frame-to-ground border artifacts
        eroded = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=1)
        active_mask = eroded if np.any(eroded) else mask

        vals = sub[active_mask == 1]
        vals = vals[np.isfinite(vals)]
        if vals.size < 16:
            return []

        # Baseline is lower-half / median of the panel's own pixels
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med)))
        robust_std = max(1.4826 * mad, 0.8 if profile.is_radiometric else 4.0)

        delta = sub - med
        z_map = delta / robust_std
        min_delta = 5.0 if profile.is_radiometric else 20.0
        anom_mask = ((z_map >= z_threshold) & (delta >= min_delta) & (active_mask == 1)).astype(np.uint8)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        anom_mask = cv2.morphologyEx(anom_mask, cv2.MORPH_OPEN, kernel)

        contours, _ = cv2.findContours(anom_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        regions: List[ThermalAnomalyRegion] = []
        for idx, cnt in enumerate(contours):
            area = float(cv2.contourArea(cnt))
            if area < 12.0:
                continue
            rx, ry, rw, rh = cv2.boundingRect(cnt)
            rmask = np.zeros((rh, rw), dtype=np.uint8)
            cv2.drawContours(rmask, [cnt - np.array([[[rx, ry]]])], -1, 1, -1)
            sel = rmask == 1
            if not np.any(sel):
                continue
            sub_patch = sub[ry : ry + rh, rx : rx + rw]
            peak_val = float(np.max(sub_patch[sel]))
            loc_delta = float(peak_val - med)
            peak_z = float(loc_delta / robust_std)

            M = cv2.moments(cnt)
            cx = (M["m10"] / M["m00"]) if M["m00"] > 0 else (rx + rw / 2.0)
            cy = (M["m01"] / M["m00"]) if M["m00"] > 0 else (ry + rh / 2.0)

            pts_global = [(float(p[0][0] + x0), float(p[0][1] + y0)) for p in cnt]
            regions.append(
                ThermalAnomalyRegion(
                    region_id=f"PANOM-{idx + 1:03d}",
                    bbox_px=(int(rx + x0), int(ry + y0), int(rw), int(rh)),
                    centroid_px=(round(cx + x0, 2), round(cy + y0, 2)),
                    area_px=round(area, 2),
                    local_delta=round(loc_delta, 3),
                    z_score=round(peak_z, 3),
                    peak_value=round(peak_val, 3),
                    background_value=round(med, 3),
                    contour_px=pts_global,
                    is_radiometric=profile.is_radiometric,
                    unit=profile.unit,
                )
            )
        return regions

    @staticmethod
    def run_inspection(
        dataset: RasterDataset,
        convention: Optional[NamingConvention] = None,
        z_threshold: float = 3.2,
        min_panel_area_px: float = 400.0,
        progress_cb: Optional[Callable[[int, str], None]] = None,
    ) -> InspectionResult:
        if progress_cb:
            progress_cb(5, "Detecting radiometric profile")
        profile = RadiometryEngine.detect_profile(dataset)

        if progress_cb:
            progress_cb(15, "Reading thermal raster data")
        arr = dataset.read_window(0, 0, dataset.metadata.width, dataset.metadata.height)
        signal = RadiometryEngine.extract_thermal_signal(arr, profile)

        if progress_cb:
            progress_cb(35, "Segmenting solar panel boundaries")
        panels = PanelDetector.detect_panels(
            arr,
            geotransform=dataset.metadata.geotransform,
            is_georeferenced=dataset.metadata.crs_info.is_georeferenced,
            min_area_px=min_panel_area_px,
        )

        if progress_cb:
            progress_cb(50, "Assigning panel IDs")
        PanelNumberingEngine.auto_number_panels(panels, convention=convention)

        if progress_cb:
            progress_cb(65, "Computing panel-wise thermal baselines")
        panel_stats_list: List[Dict[str, Any]] = []
        for panel in panels:
            p_poly = Polygon(panel.polygon_px)
            p_stats = ThermalAnalyzer.compute_panel_thermal_stats(signal, p_poly, profile)
            panel_stats_list.append(p_stats)

        panel_medians = [s["median"] for s in panel_stats_list if s.get("median") is not None]
        site_panel_median = float(np.median(panel_medians)) if panel_medians else float(np.nanmedian(signal))

        if progress_cb:
            progress_cb(80, "Classifying intra-panel anomalies and severity")
        detections: List[FaultDetection] = []
        for panel, p_stats in zip(panels, panel_stats_list):
            p_poly = Polygon(panel.polygon_px)
            panel.attributes.update(
                {
                    "thermal_mean": p_stats.get("mean"),
                    "thermal_max": p_stats.get("max"),
                    "thermal_mode": profile.mode,
                }
            )
            matched_anoms = SolarInspectionService._detect_panel_internal_anomalies(
                signal, p_poly, profile=profile, z_threshold=z_threshold
            )
            det = FaultClassifier.classify_panel(
                panel=panel,
                panel_stats=p_stats,
                panel_anomalies=matched_anoms,
                site_median_signal=site_panel_median,
                profile=profile,
                geotransform=dataset.metadata.geotransform,
            )
            detections.append(det)

        summary = SolarInspectionService.summarize(panels, detections, profile)
        if progress_cb:
            progress_cb(100, f"Inspection complete: {summary['total_panels']} panels, {summary['faulty_panels']} faulty")
        return InspectionResult(
            raster_path=str(dataset.path),
            radiometric_profile=profile,
            panels=panels,
            detections=detections,
            summary=summary,
        )

    @staticmethod
    def apply_manual_correction(
        detections: List[FaultDetection],
        detection_id: str,
        new_fault_type: Optional[str] = None,
        new_severity: Optional[str] = None,
        verified_status: str = "CORRECTED",
        notes: Optional[str] = None,
    ) -> FaultDetection:
        target = next((d for d in detections if d.detection_id == detection_id), None)
        if target is None:
            raise KeyError(f"Detection '{detection_id}' not found.")
        if new_fault_type:
            target.fault_type = new_fault_type
        if new_severity:
            target.severity = new_severity
        target.verified_status = verified_status
        if notes is not None:
            target.notes = notes
        return target

    @staticmethod
    def summarize(
        panels: List[PanelRecord],
        detections: List[FaultDetection],
        profile: Optional[RadiometricProfile] = None,
    ) -> Dict[str, Any]:
        fault_counts: Dict[str, int] = {}
        severity_counts: Dict[str, int] = {}
        faulty = 0
        normal = 0
        for d in detections:
            fault_counts[d.fault_type] = fault_counts.get(d.fault_type, 0) + 1
            severity_counts[d.severity] = severity_counts.get(d.severity, 0) + 1
            if d.fault_type == FaultClass.NORMAL.value or d.verified_status == "REJECTED":
                normal += 1
            else:
                faulty += 1
        return {
            "total_panels": len(panels),
            "normal_panels": normal,
            "faulty_panels": faulty,
            "fault_categories": fault_counts,
            "severity_distribution": severity_counts,
            "temperature_mode": profile.mode if profile else "UNKNOWN",
            "is_radiometric": profile.is_radiometric if profile else False,
        }
