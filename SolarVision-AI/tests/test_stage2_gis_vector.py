"""Stage 2 GIS & Vector Engine Tests: CRSManager, VectorIO (SHP/GeoJSON/GPKG/CSV), VectorOps."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from gis.crs_manager import CRSManager, GeoTransformInfo
from vector.vector_io import VectorIO
from vector.vector_ops import VectorOps


class TestStage2GisVector(unittest.TestCase):
    def test_crs_manager_non_georeferenced_guard(self) -> None:
        info = CRSManager.inspect_crs(None)
        self.assertFalse(info.is_georeferenced)
        self.assertEqual(info.axis_units, "pixels")
        self.assertIn("Non-georeferenced", CRSManager.format_coordinate(10, 20, info))

        wgs = CRSManager.inspect_crs("EPSG:4326")
        self.assertTrue(wgs.is_georeferenced)
        self.assertTrue(wgs.is_geographic)
        self.assertEqual(wgs.epsg_code, "EPSG:4326")

        x, y = CRSManager.transform_point(73.1812, 22.3072, "EPSG:4326", "EPSG:3857")
        self.assertGreater(abs(x), 100000)

    def test_vector_io_and_spatial_ops(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            poly_a = VectorIO.create_polygon_layer(
                [{"name": "block1", "group": "A"}],
                [[(0, 0), (10, 0), (10, 10), (0, 10)]],
                crs="EPSG:3857",
            )
            poly_b = VectorIO.create_polygon_layer(
                [{"name": "block2", "group": "A"}],
                [[(5, 0), (15, 0), (15, 10), (5, 10)]],
                crs="EPSG:3857",
            )

            # Save and reload across SHP, GeoJSON, GPKG, CSV
            for ext in (".shp", ".geojson", ".gpkg", ".csv"):
                p = root / f"test_layer{ext}"
                VectorIO.save_vector(poly_a, p)
                loaded = VectorIO.load_vector(p, csv_crs="EPSG:3857")
                self.assertEqual(len(loaded), 1)

            # Spatial operations
            buf = VectorOps.buffer(poly_a, 2.0)
            self.assertGreater(buf.geometry.area.iloc[0], poly_a.geometry.area.iloc[0])

            inter = VectorOps.intersect(poly_a, poly_b)
            self.assertAlmostEqual(inter.geometry.area.iloc[0], 50.0, places=3)

            merged = VectorOps.merge([poly_a, poly_b])
            self.assertEqual(len(merged), 2)
            dissolved = VectorOps.dissolve(merged, by="group")
            self.assertEqual(len(dissolved), 1)
            self.assertAlmostEqual(dissolved.geometry.area.iloc[0], 150.0, places=3)

            reproj = VectorOps.reproject(poly_a, "EPSG:4326")
            self.assertEqual(reproj.crs.to_epsg(), 4326)

            # Polygonize raster mask preserving GeoTransform
            mask = np.zeros((40, 40), dtype=np.uint8)
            mask[10:25, 10:25] = 1
            gt = GeoTransformInfo(100.0, 0.5, 0.0, 200.0, 0.0, -0.5)
            pgdf = VectorOps.polygonize_mask(mask, geotransform=gt, crs_wkt="EPSG:3857")
            self.assertEqual(len(pgdf), 1)


if __name__ == "__main__":
    unittest.main()
