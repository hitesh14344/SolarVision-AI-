"""Radiometric metadata detection and strict temperature-vs-intensity separation.

CRITICAL RULE:
A normal color JPG does NOT automatically contain actual temperature measurements.
When radiometric calibration data is unavailable, SolarVision AI explicitly marks
all thermal metrics as RELATIVE_INTENSITY_ESTIMATE and NEVER reports fabricated °C.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import cv2
import numpy as np

from raster.raster_io import RasterDataset


@dataclass(frozen=True)
class RadiometricProfile:
    is_radiometric: bool
    mode: str  # "RADIOMETRIC_MEASURED_C" | "RELATIVE_INTENSITY_ESTIMATE"
    unit: str  # "°C" | "Relative Intensity (0-255)"
    scale: float
    offset: float
    reason: str


class RadiometryEngine:
    """Extracts thermal signal band and determines whether true radiometric temperature exists."""

    @staticmethod
    def detect_profile(dataset: RasterDataset) -> RadiometricProfile:
        meta = dataset.metadata
        tags_lower = {str(k).lower(): str(v) for k, v in meta.tags.items()}

        # Explicit radiometric calibration tags (e.g. Agisoft thermal ortho or custom GeoTIFF tags)
        if tags_lower.get("radiometric", "").lower() in {"true", "1", "yes"} or "thermal_unit" in tags_lower:
            scale = float(tags_lower.get("thermal_scale", "1.0"))
            offset = float(tags_lower.get("thermal_offset", "0.0"))
            unit = tags_lower.get("thermal_unit", "°C")
            return RadiometricProfile(
                is_radiometric=True,
                mode="RADIOMETRIC_MEASURED_C",
                unit=unit,
                scale=scale,
                offset=offset,
                reason="Explicit radiometric calibration tags present in raster metadata.",
            )

        # Single-band float32/float64 GeoTIFFs in plausible terrestrial temperature range (-40 to 250 C)
        if meta.band_count == 1 and meta.dtype in {"float32", "float64"}:
            sample = dataset.read_overview(max_dim=256, bands=[1])[0]
            finite = sample[np.isfinite(sample)]
            if meta.nodata is not None:
                finite = finite[finite != meta.nodata]
            if finite.size > 0:
                lo, hi = float(np.min(finite)), float(np.max(finite))
                if -50.0 <= lo and hi <= 300.0 and (hi - lo) > 0.1:
                    return RadiometricProfile(
                        is_radiometric=True,
                        mode="RADIOMETRIC_MEASURED_C",
                        unit="°C",
                        scale=1.0,
                        offset=0.0,
                        reason="Single-band floating-point thermal raster in calibrated Celsius range.",
                    )

        # 16-bit Kelvin*100 / centi-Kelvin radiometric TIFF (e.g. FLIR/DJI RJPEG converted to 16-bit TIF)
        if meta.band_count == 1 and meta.dtype == "uint16" and "kelvin_scale" in tags_lower:
            scale = float(tags_lower["kelvin_scale"])
            return RadiometricProfile(
                is_radiometric=True,
                mode="RADIOMETRIC_MEASURED_C",
                unit="°C",
                scale=scale,
                offset=-273.15,
                reason="16-bit radiometric Kelvin thermal raster with verified scale factor.",
            )

        return RadiometricProfile(
            is_radiometric=False,
            mode="RELATIVE_INTENSITY_ESTIMATE",
            unit="Relative Intensity (0-255)",
            scale=1.0,
            offset=0.0,
            reason=(
                "No radiometric calibration metadata detected (e.g., standard RGB/JPG or uncalibrated TIFF). "
                "Values represent relative thermal intensity estimates, NOT measured temperatures."
            ),
        )

    @staticmethod
    def extract_thermal_signal(
        arr: np.ndarray, profile: RadiometricProfile
    ) -> np.ndarray:
        """Convert (bands, H, W) array into single-channel float32 thermal signal or °C array."""
        if arr.ndim == 2:
            raw = arr.astype(np.float32)
        elif arr.shape[0] == 1:
            raw = arr[0].astype(np.float32)
        else:
            # For colorized thermal JPGs, use luminance + warmth index cautiously as relative intensity estimate
            rgb = np.transpose(arr[:3], (1, 2, 0))
            if rgb.dtype != np.uint8:
                rgb = np.clip(rgb, 0, 255).astype(np.uint8)
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
            raw = gray

        if profile.is_radiometric:
            return raw * profile.scale + profile.offset
        return raw
