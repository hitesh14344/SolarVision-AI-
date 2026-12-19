"""Thermal image analysis engine: contrast enhancement, local thermal contrast, anomaly detection, panel stats, batch mode."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
from shapely.geometry import Polygon

from core.logging_system import get_logger
from raster.raster_io import RasterDataset
from thermal.colormaps import normalize_thermal_band
from thermal.radiometry import RadiometricProfile, RadiometryEngine

logger = get_logger("thermal_analyzer")


@dataclass
class ThermalAnomalyRegion:
    region_id: str
    bbox_px: Tuple[int, int, int, int]  # x, y, w, h
    centroid_px: Tuple[float, float]
    area_px: float
    local_delta: float
    z_score: float
    peak_value: float
    background_value: float
    contour_px: List[Tuple[float, float]]
    is_radiometric: bool
    unit: str


class ThermalAnalyzer:
    """Performs local-contrast thermal analysis without blindly assuming yellow/red pixels are faults."""

    @staticmethod
    def enhance_contrast_clahe(
        signal: np.ndarray, clip_limit: float = 2.0, grid_size: int = 8
    ) -> np.ndarray:
        u8 = normalize_thermal_band(signal)
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid_size, grid_size))
        return clahe.apply(u8)

    @staticmethod
    def compute_local_contrast(
        signal: np.ndarray, kernel_size: int = 31
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute local thermal elevation above surrounding neighborhood baseline."""
        k = max(5, int(kernel_size) | 1)
        clean = np.nan_to_num(signal.astype(np.float32), nan=float(np.nanmedian(signal)))
        local_bg = cv2.GaussianBlur(clean, (k, k), 0)
        delta = clean - local_bg
        return delta, local_bg

    @staticmethod
    def detect_abnormal_regions(
        signal: np.ndarray,
        profile: RadiometricProfile,
        z_threshold: float = 3.2,
        min_delta: float = 4.0,
        min_area_px: int = 12,
        max_area_px: int = 50000,
        kernel_size: int = 31,
        valid_mask: Optional[np.ndarray] = None,
    ) -> List[ThermalAnomalyRegion]:
        """Detect statistically significant hot anomalies via local contrast + robust MAD z-score.

        Avoids false positives from uniform bright backgrounds or yellow/red colormap styling.
        """
        delta, local_bg = ThermalAnalyzer.compute_local_contrast(signal, kernel_size=kernel_size)
        if valid_mask is not None:
            vals = delta[valid_mask.astype(bool)]
        else:
            vals = delta[np.isfinite(delta)]

        if vals.size == 0:
            return []

        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med)))
        robust_std = max(1.4826 * mad, float(np.std(vals)) * 0.25, 1e-3)
        z_map = (delta - med) / robust_std

        # Effective delta threshold adapts to radiometric °C vs 0-255 intensity
        eff_min_delta = min_delta if profile.is_radiometric else max(min_delta, 18.0)
        anomaly_mask = ((z_map >= z_threshold) & (delta >= eff_min_delta)).astype(np.uint8)
        if valid_mask is not None:
            anomaly_mask &= valid_mask.astype(np.uint8)

        # Morphological cleanup to remove single-pixel sensor noise
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        anomaly_mask = cv2.morphologyEx(anomaly_mask, cv2.MORPH_OPEN, kernel)

        contours, _ = cv2.findContours(anomaly_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        regions: List[ThermalAnomalyRegion] = []
        for idx, cnt in enumerate(contours):
            area = float(cv2.contourArea(cnt))
            if area < min_area_px or area > max_area_px:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            region_mask = np.zeros((h, w), dtype=np.uint8)
            shifted = cnt - np.array([[[x, y]]])
            cv2.drawContours(region_mask, [shifted], -1, 1, thickness=-1)
            sub_sig = signal[y : y + h, x : x + w]
            sub_delta = delta[y : y + h, x : x + w]
            sub_bg = local_bg[y : y + h, x : x + w]
            sub_z = z_map[y : y + h, x : x + w]

            sel = region_mask == 1
            if not np.any(sel):
                continue
            peak_val = float(np.max(sub_sig[sel]))
            bg_val = float(np.mean(sub_bg[sel]))
            loc_delta = float(np.max(sub_delta[sel]))
            peak_z = float(np.max(sub_z[sel]))

            M = cv2.moments(cnt)
            cx = (M["m10"] / M["m00"]) if M["m00"] > 0 else (x + w / 2.0)
            cy = (M["m01"] / M["m00"]) if M["m00"] > 0 else (y + h / 2.0)

            pts = [(float(p[0][0]), float(p[0][1])) for p in cnt]
            regions.append(
                ThermalAnomalyRegion(
                    region_id=f"ANOM-{idx + 1:04d}",
                    bbox_px=(int(x), int(y), int(w), int(h)),
                    centroid_px=(round(cx, 2), round(cy, 2)),
                    area_px=round(area, 2),
                    local_delta=round(loc_delta, 3),
                    z_score=round(peak_z, 3),
                    peak_value=round(peak_val, 3),
                    background_value=round(bg_val, 3),
                    contour_px=pts,
                    is_radiometric=profile.is_radiometric,
                    unit=profile.unit,
                )
            )
        return regions

    @staticmethod
    def compute_panel_thermal_stats(
        signal: np.ndarray,
        panel_polygon_px: Polygon,
        profile: RadiometricProfile,
    ) -> Dict[str, Any]:
        """Compute thermal statistics strictly inside a single solar panel polygon."""
        h, w = signal.shape[:2]
        minx, miny, maxx, maxy = panel_polygon_px.bounds
        x0 = max(0, int(np.floor(minx)))
        y0 = max(0, int(np.floor(miny)))
        x1 = min(w, int(np.ceil(maxx)))
        y1 = min(h, int(np.ceil(maxy)))
        if x1 <= x0 or y1 <= y0:
            return {"valid_pixels": 0, "is_radiometric": profile.is_radiometric, "unit": profile.unit}

        sub = signal[y0:y1, x0:x1]
        mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        coords = np.array(
            [[int(round(px - x0)), int(round(py - y0))] for px, py in panel_polygon_px.exterior.coords],
            dtype=np.int32,
        )
        cv2.fillPoly(mask, [coords], 1)
        vals = sub[mask == 1]
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            return {"valid_pixels": 0, "is_radiometric": profile.is_radiometric, "unit": profile.unit}

        mean_v = float(np.mean(vals))
        med_v = float(np.median(vals))
        max_v = float(np.max(vals))
        min_v = float(np.min(vals))
        std_v = float(np.std(vals))
        return {
            "valid_pixels": int(vals.size),
            "min": round(min_v, 3),
            "max": round(max_v, 3),
            "mean": round(mean_v, 3),
            "median": round(med_v, 3),
            "std": round(std_v, 3),
            "delta_max_median": round(max_v - med_v, 3),
            "is_radiometric": profile.is_radiometric,
            "mode": profile.mode,
            "unit": profile.unit,
        }

    @staticmethod
    def compare_thermal_images(
        signal_a: np.ndarray, signal_b: np.ndarray, profile: RadiometricProfile
    ) -> Dict[str, Any]:
        """Compare two thermal rasters of identical dimensions (e.g., before/after maintenance)."""
        if signal_a.shape != signal_b.shape:
            signal_b = cv2.resize(
                signal_b.astype(np.float32),
                (signal_a.shape[1], signal_a.shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )
        diff = signal_b.astype(np.float32) - signal_a.astype(np.float32)
        finite = diff[np.isfinite(diff)]
        return {
            "mean_diff": round(float(np.mean(finite)), 4) if finite.size else 0.0,
            "max_increase": round(float(np.max(finite)), 4) if finite.size else 0.0,
            "max_decrease": round(float(np.min(finite)), 4) if finite.size else 0.0,
            "std_diff": round(float(np.std(finite)), 4) if finite.size else 0.0,
            "is_radiometric": profile.is_radiometric,
            "unit": profile.unit,
            "diff_array": diff,
        }

    @staticmethod
    def batch_analyze_folder(
        folder_path: str | Path,
        z_threshold: float = 3.2,
        progress_cb: Optional[Callable[[int, str], None]] = None,
    ) -> List[Dict[str, Any]]:
        """Batch-process thermal images in a directory safely."""
        folder = Path(folder_path)
        files = sorted(
            p for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in {".tif", ".tiff", ".jpg", ".jpeg", ".png"}
        )
        results = []
        total = max(1, len(files))
        for idx, fpath in enumerate(files):
            if progress_cb:
                progress_cb(int((idx / total) * 100), f"Analyzing {fpath.name}")
            ds = RasterDataset(fpath)
            prof = RadiometryEngine.detect_profile(ds)
            arr = ds.read_overview(max_dim=1024)
            sig = RadiometryEngine.extract_thermal_signal(arr, prof)
            anoms = ThermalAnalyzer.detect_abnormal_regions(sig, prof, z_threshold=z_threshold)
            results.append(
                {
                    "file": str(fpath),
                    "filename": fpath.name,
                    "is_radiometric": prof.is_radiometric,
                    "mode": prof.mode,
                    "anomaly_count": len(anoms),
                    "max_local_delta": max((a.local_delta for a in anoms), default=0.0),
                }
            )
        if progress_cb:
            progress_cb(100, f"Batch analyzed {len(files)} thermal images")
        return results
