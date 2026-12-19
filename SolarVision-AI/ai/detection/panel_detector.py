"""Solar panel boundary detection, partial-panel handling, and overlapping IoU deduplication."""

from __future__ import annotations

import uuid
from typing import List, Optional, Tuple

import cv2
import numpy as np
from shapely.geometry import Polygon

from ai.schema import PanelRecord
from core.logging_system import get_logger
from gis.crs_manager import GeoTransformInfo
from thermal.colormaps import normalize_thermal_band

logger = get_logger("panel_detector")


class PanelDetector:
    """Detects individual rectangular/polygonal solar panels from thermal or RGB imagery."""

    @staticmethod
    def detect_panels(
        image: np.ndarray,
        geotransform: Optional[GeoTransformInfo] = None,
        is_georeferenced: bool = False,
        min_area_px: float = 400.0,
        max_area_px: float = 250000.0,
        iou_nms_threshold: float = 0.35,
    ) -> List[PanelRecord]:
        """Segment individual panels using edge/contour geometry with partial-edge & overlap handling."""
        if image.ndim == 3 and image.shape[0] in (1, 3, 4) and image.shape[2] > 4:
            # (C, H, W) -> (H, W, C)
            img_hwc = np.transpose(image, (1, 2, 0))
        else:
            img_hwc = image

        if img_hwc.ndim == 3:
            gray = cv2.cvtColor(
                normalize_thermal_band(img_hwc[:, :, 0]) if img_hwc.dtype != np.uint8 else img_hwc,
                cv2.COLOR_RGB2GRAY,
            ) if img_hwc.shape[2] >= 3 and img_hwc.dtype == np.uint8 else normalize_thermal_band(img_hwc[:, :, 0])
        else:
            gray = normalize_thermal_band(img_hwc)

        h, w = gray.shape[:2]
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        # Adaptive threshold + Otsu fallback to capture dark/bright panel frames
        edges = cv2.Canny(blurred, 30, 110)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)

        # Also segment filled rectangular blobs via adaptive thresholding
        thresh = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, -4
        )
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)

        candidates: List[Tuple[Polygon, float, bool]] = []
        for mask in (thresh, closed):
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                area = float(cv2.contourArea(cnt))
                if area < min_area_px or area > max_area_px:
                    continue
                rect = cv2.minAreaRect(cnt)
                box = cv2.boxPoints(rect)
                box_area = float(rect[1][0] * rect[1][1])
                if box_area <= 0:
                    continue
                rectangularity = area / box_area
                if rectangularity < 0.62:
                    continue
                aspect = max(rect[1][0], rect[1][1]) / max(1e-3, min(rect[1][0], rect[1][1]))
                if aspect > 4.5:
                    continue

                poly_px = Polygon([(float(p[0]), float(p[1])) for p in box])
                if not poly_px.is_valid:
                    poly_px = poly_px.buffer(0)
                if poly_px.is_empty:
                    continue

                # Check if panel touches image border (partially visible panel handling)
                minx, miny, maxx, maxy = poly_px.bounds
                is_partial = minx <= 2 or miny <= 2 or maxx >= (w - 2) or maxy >= (h - 2)
                candidates.append((poly_px, rectangularity * area, is_partial))

        # Suppress overlapping duplicate detections via polygon IoU NMS
        kept = PanelDetector.resolve_overlaps(candidates, iou_threshold=iou_nms_threshold)

        panels: List[PanelRecord] = []
        for idx, (poly_px, _score, is_partial) in enumerate(kept):
            px_coords = [(round(float(x), 2), round(float(y), 2)) for x, y in list(poly_px.exterior.coords)[:-1]]
            if geotransform is not None:
                map_coords = [geotransform.pixel_to_map(x, y) for x, y in px_coords]
                map_poly = Polygon(map_coords)
            else:
                map_poly = poly_px

            c = map_poly.centroid
            panels.append(
                PanelRecord(
                    panel_id=f"PNL-{str(uuid.uuid4())[:8]}",
                    panel_no=f"P{idx + 1}",
                    polygon_px=px_coords,
                    geometry_wkt=map_poly.wkt,
                    centroid_x=round(float(c.x), 6),
                    centroid_y=round(float(c.y), 6),
                    area_units=round(float(map_poly.area), 4),
                    is_georeferenced=is_georeferenced,
                    is_partial=is_partial,
                    attributes={"area_px": round(float(poly_px.area), 2)},
                )
            )
        logger.info("Detected %d solar panels (%d partial)", len(panels), sum(p.is_partial for p in panels))
        return panels

    @staticmethod
    def resolve_overlaps(
        candidates: List[Tuple[Polygon, float, bool]],
        iou_threshold: float = 0.35,
    ) -> List[Tuple[Polygon, float, bool]]:
        """Non-maximum suppression on candidate panel polygons using exact Shapely IoU."""
        ordered = sorted(candidates, key=lambda item: item[1], reverse=True)
        selected: List[Tuple[Polygon, float, bool]] = []
        for poly, score, is_partial in ordered:
            overlap = False
            for kept_poly, _, _ in selected:
                inter = poly.intersection(kept_poly).area
                if inter <= 0:
                    continue
                union = poly.union(kept_poly).area
                iou = inter / union if union > 0 else 0.0
                if iou >= iou_threshold:
                    overlap = True
                    break
            if not overlap:
                selected.append((poly, score, is_partial))
        return selected

    @staticmethod
    def update_panel_boundary(
        panel: PanelRecord,
        new_polygon_px: List[Tuple[float, float]],
        geotransform: Optional[GeoTransformInfo] = None,
    ) -> PanelRecord:
        """Apply manual user boundary edits safely."""
        poly_px = Polygon(new_polygon_px)
        if not poly_px.is_valid:
            poly_px = poly_px.buffer(0)
        map_poly = (
            Polygon([geotransform.pixel_to_map(x, y) for x, y in new_polygon_px])
            if geotransform is not None
            else poly_px
        )
        c = map_poly.centroid
        panel.polygon_px = [(float(x), float(y)) for x, y in new_polygon_px]
        panel.geometry_wkt = map_poly.wkt
        panel.centroid_x = round(float(c.x), 6)
        panel.centroid_y = round(float(c.y), 6)
        panel.area_units = round(float(map_poly.area), 4)
        panel.attributes["manually_edited"] = True
        return panel
