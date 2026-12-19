"""Stage 3 Raster Engine Tests: Windowed IO, Tiling, Stats, Histogram, Calculator, Clip, Reclassify, Mask, Resample."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from examples.generate_sample_data import generate_synthetic_solar_orthomosaic
from raster.raster_io import RasterDataset
from raster.raster_ops import RasterOps
from raster.tiling import generate_tile_windows


class TestStage3Raster(unittest.TestCase):
    def test_raster_io_and_non_destructive_ops(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_tif = generate_synthetic_solar_orthomosaic(root / "thermal.tif")
            orig_bytes = src_tif.read_bytes()

            ds = RasterDataset(src_tif)
            self.assertEqual(ds.metadata.width, 620)
            self.assertEqual(ds.metadata.height, 360)
            self.assertTrue(ds.metadata.crs_info.is_georeferenced)

            # Tiling coverage
            tiles = generate_tile_windows(ds.metadata.width, ds.metadata.height, tile_size=256, overlap=32)
            self.assertGreaterEqual(len(tiles), 6)

            # Windowed read & pixel inspector
            win = ds.read_window(40, 45, 50, 50)
            self.assertEqual(win.shape, (1, 50, 50))
            px = ds.inspect_pixel(50, 55)
            self.assertTrue(px["is_georeferenced"])
            self.assertIsNotNone(px["map_coordinates"])

            # Tiled stats & histogram
            stats = RasterOps.compute_statistics(ds, band=1, tile_size=200)
            self.assertGreater(stats["max"], 60.0)
            self.assertLess(stats["min"], 30.0)
            counts, edges = RasterOps.compute_histogram(ds, bins=16)
            self.assertEqual(len(counts), 16)
            self.assertEqual(len(edges), 17)

            # Calculator, Clip, Reclassify, Mask, Resample
            calc_p = RasterOps.raster_calculator(ds, "B1 + 273.15", root / "kelvin.tif")
            self.assertGreater(RasterOps.compute_statistics(RasterDataset(calc_p))["mean"], 290.0)

            clip_p = RasterOps.clip_by_pixel_bounds(ds, 40, 45, 240, 200, root / "clip.tif")
            clip_ds = RasterDataset(clip_p)
            self.assertEqual((clip_ds.metadata.width, clip_ds.metadata.height), (200, 155))

            recls_p = RasterOps.reclassify(ds, [(0, 35, 1), (35, 55, 2), (55, 100, 3)], root / "recls.tif")
            self.assertTrue(recls_p.exists())

            mask = np.ones((ds.metadata.height, ds.metadata.width), dtype=np.uint8)
            mask[:50, :50] = 0
            mask_p = RasterOps.mask_raster(ds, mask, root / "masked.tif", nodata_value=-9999.0)
            self.assertTrue(mask_p.exists())

            resamp_p = RasterOps.resample(ds, 0.5, root / "half.tif")
            resamp_ds = RasterDataset(resamp_p)
            self.assertEqual((resamp_ds.metadata.width, resamp_ds.metadata.height), (310, 180))

            # Verify source raster was NEVER modified
            self.assertEqual(src_tif.read_bytes(), orig_bytes)


if __name__ == "__main__":
    unittest.main()
