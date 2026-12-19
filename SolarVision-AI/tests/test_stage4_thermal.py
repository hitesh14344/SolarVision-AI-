"""Stage 4 Thermal Engine Tests: Radiometry strictness, Colormaps, Local Contrast, Anomaly Detection, Batch."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from examples.generate_sample_data import (
    generate_synthetic_solar_orthomosaic,
    generate_uncalibrated_jpg,
)
from raster.raster_io import RasterDataset
from thermal.colormaps import apply_thermal_colormap
from thermal.radiometry import RadiometryEngine
from thermal.thermal_analyzer import ThermalAnalyzer


class TestStage4Thermal(unittest.TestCase):
    def test_radiometric_vs_uncalibrated_jpg(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tif = generate_synthetic_solar_orthomosaic(root / "rad.tif")
            jpg = generate_uncalibrated_jpg(tif, root / "preview.jpg")

            rad_ds = RasterDataset(tif)
            rad_prof = RadiometryEngine.detect_profile(rad_ds)
            self.assertTrue(rad_prof.is_radiometric)
            self.assertEqual(rad_prof.mode, "RADIOMETRIC_MEASURED_C")

            jpg_ds = RasterDataset(jpg)
            jpg_prof = RadiometryEngine.detect_profile(jpg_ds)
            self.assertFalse(jpg_prof.is_radiometric)
            self.assertEqual(jpg_prof.mode, "RELATIVE_INTENSITY_ESTIMATE")

            # Colormap & CLAHE
            sig = RadiometryEngine.extract_thermal_signal(
                rad_ds.read_window(0, 0, rad_ds.metadata.width, rad_ds.metadata.height), rad_prof
            )
            rgb = apply_thermal_colormap(sig, colormap="ironbow")
            self.assertEqual(rgb.shape, (360, 620, 3))
            clahe = ThermalAnalyzer.enhance_contrast_clahe(sig)
            self.assertEqual(clahe.shape, (360, 620))

            # Anomaly detection finds injected thermal hotspots
            anoms = ThermalAnalyzer.detect_abnormal_regions(sig, rad_prof, z_threshold=3.0)
            self.assertGreaterEqual(len(anoms), 4)

            # Thermal image comparison
            cmp_res = ThermalAnalyzer.compare_thermal_images(sig, sig + 2.0, rad_prof)
            self.assertAlmostEqual(cmp_res["mean_diff"], 2.0, places=2)

            # Batch folder analysis
            batch = ThermalAnalyzer.batch_analyze_folder(root)
            self.assertEqual(len(batch), 2)


if __name__ == "__main__":
    unittest.main()
