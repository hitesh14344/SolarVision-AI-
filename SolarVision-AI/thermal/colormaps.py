"""Professional thermal colormaps (Ironbow, Inferno, Plasma, White-Hot, Black-Hot, Rainbow)."""

from __future__ import annotations

import cv2
import numpy as np


def _build_ironbow_lut() -> np.ndarray:
    """256x3 RGB Ironbow LUT inspired by FLIR/Agisoft thermal palettes."""
    anchors = np.array(
        [
            [0, 0, 0],
            [32, 0, 96],
            [128, 0, 148],
            [208, 36, 92],
            [246, 128, 16],
            [255, 224, 64],
            [255, 255, 255],
        ],
        dtype=np.float32,
    )
    positions = np.linspace(0, 255, len(anchors))
    xs = np.arange(256, dtype=np.float32)
    lut = np.stack([np.interp(xs, positions, anchors[:, c]) for c in range(3)], axis=-1)
    return np.clip(lut, 0, 255).astype(np.uint8)


IRONBOW_LUT = _build_ironbow_lut()

AVAILABLE_COLORMAPS = [
    "ironbow",
    "inferno",
    "plasma",
    "white_hot",
    "black_hot",
    "rainbow",
]


def normalize_thermal_band(
    band: np.ndarray,
    nodata: float | None = None,
    p_low: float = 2.0,
    p_high: float = 98.0,
) -> np.ndarray:
    """Percentile-stretch a thermal/intensity band to uint8 [0, 255] without altering source."""
    arr = band.astype(np.float32, copy=False)
    valid = np.isfinite(arr)
    if nodata is not None:
        valid &= arr != nodata
    if not np.any(valid):
        return np.zeros(arr.shape, dtype=np.uint8)
    lo, hi = np.percentile(arr[valid], [p_low, p_high])
    if hi - lo < 1e-6:
        lo, hi = float(np.min(arr[valid])), float(np.max(arr[valid]))
    if hi - lo < 1e-6:
        return np.zeros(arr.shape, dtype=np.uint8)
    norm = np.clip((arr - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)
    norm[~valid] = 0
    return norm


def apply_thermal_colormap(
    band: np.ndarray,
    colormap: str = "ironbow",
    nodata: float | None = None,
    p_low: float = 2.0,
    p_high: float = 98.0,
) -> np.ndarray:
    """Render single-band thermal data into an RGB uint8 image."""
    u8 = normalize_thermal_band(band, nodata=nodata, p_low=p_low, p_high=p_high)
    name = colormap.lower().strip()
    if name == "ironbow":
        return IRONBOW_LUT[u8]
    if name == "white_hot":
        return np.stack([u8, u8, u8], axis=-1)
    if name == "black_hot":
        inv = 255 - u8
        return np.stack([inv, inv, inv], axis=-1)
    if name == "inferno":
        bgr = cv2.applyColorMap(u8, cv2.COLORMAP_INFERNO)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if name == "plasma":
        bgr = cv2.applyColorMap(u8, cv2.COLORMAP_PLASMA)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if name == "rainbow":
        bgr = cv2.applyColorMap(u8, cv2.COLORMAP_TURBO)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return IRONBOW_LUT[u8]
