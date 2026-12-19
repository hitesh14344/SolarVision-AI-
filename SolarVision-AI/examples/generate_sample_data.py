"""Generate synthetic radiometric GeoTIFF and uncalibrated thermal JPG datasets for testing SolarVision AI."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gis.crs_manager import GeoTransformInfo
from raster.raster_io import RasterDataset
from thermal.colormaps import apply_thermal_colormap


def generate_synthetic_solar_orthomosaic(
    output_tif: str | Path,
    rows: int = 2,
    cols: int = 5,
    georeferenced: bool = True,
) -> Path:
    """Create a realistic synthetic radiometric float32 thermal orthomosaic (°C) with known solar faults."""
    h, w = 360, 620
    # Cool ground background ~24 C
    img = np.full((h, w), 24.0, dtype=np.float32)

    panel_w, panel_h = 90, 110
    gap_x, gap_y = 20, 45
    start_x, start_y = 40, 45

    for r in range(rows):
        for c in range(cols):
            x0 = start_x + c * (panel_w + gap_x)
            y0 = start_y + r * (panel_h + gap_y)
            # Normal operating solar panel ~42 C
            panel_temp = 42.0
            # Panel (0, 3) -> UNDERPERFORMING (uniformly warmer ~54 C)
            if r == 0 and c == 3:
                panel_temp = 54.0
            img[y0 : y0 + panel_h, x0 : x0 + panel_w] = panel_temp

            # Panel (0, 1) -> Single Cell HOTSPOT (+26 C local spike)
            if r == 0 and c == 1:
                cv2.circle(img, (x0 + 45, y0 + 55), 8, 68.0, -1)

            # Panel (1, 2) -> MULTI CELL (3 distinct hot cells)
            if r == 1 and c == 2:
                cv2.circle(img, (x0 + 25, y0 + 30), 6, 63.0, -1)
                cv2.circle(img, (x0 + 60, y0 + 50), 6, 65.0, -1)
                cv2.circle(img, (x0 + 35, y0 + 82), 6, 61.0, -1)

            # Panel (1, 4) -> HOTSPOT AREA (large hot region >25% of panel)
            if r == 1 and c == 4:
                img[y0 + 20 : y0 + 85, x0 + 20 : x0 + 70] = 66.0

    # Slight thermal sensor noise
    rng = np.random.default_rng(42)
    img += rng.normal(0.0, 0.25, size=img.shape).astype(np.float32)

    gt = GeoTransformInfo(73.1812, 0.00001, 0.0, 22.3072, 0.0, -0.00001) if georeferenced else None
    crs_wkt = "EPSG:4326" if georeferenced else None
    return RasterDataset.write_raster(
        img,
        output_tif,
        geotransform=gt,
        crs_wkt=crs_wkt,
        tags={"radiometric": "true", "thermal_unit": "°C", "thermal_scale": "1.0", "thermal_offset": "0.0"},
    )


def generate_uncalibrated_jpg(source_tif: str | Path, output_jpg: str | Path) -> Path:
    ds = RasterDataset(source_tif)
    arr = ds.read_window(0, 0, ds.metadata.width, ds.metadata.height)[0]
    rgb = apply_thermal_colormap(arr, colormap="ironbow")
    out = Path(output_jpg)
    cv2.imwrite(str(out), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return out


if __name__ == "__main__":
    out_dir = Path("sample_outputs")
    out_dir.mkdir(exist_ok=True)
    tif = generate_synthetic_solar_orthomosaic(out_dir / "synthetic_thermal_ortho.tif")
    jpg = generate_uncalibrated_jpg(tif, out_dir / "synthetic_thermal_preview.jpg")
    print(f"Created sample thermal data:\n  GeoTIFF: {tif}\n  JPG:     {jpg}")
