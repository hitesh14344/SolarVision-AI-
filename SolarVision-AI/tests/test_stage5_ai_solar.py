"""Stage 5 & 6 AI & Solar Inspection Tests: Panel Detection, U/D Numbering, Fault Classification, Untrained Guard, Metrics."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from ai.evaluation.metrics import evaluate_predictions
from ai.models.model_registry import ModelRegistry
from ai.schema import ALL_FAULT_CLASSES, FaultClass
from ai.segmentation.yolo_segmenter import UntrainedModelError, YoloSegmenter
from ai.training.dataset_manager import DatasetManager
from examples.generate_sample_data import generate_synthetic_solar_orthomosaic
from raster.raster_io import RasterDataset
from solar.inspection_service import SolarInspectionService
from solar.panel_numbering import NamingConvention, PanelNumberingEngine
from thermal.colormaps import apply_thermal_colormap


class TestStage5AiSolar(unittest.TestCase):
    def test_full_solar_inspection_numbering_and_correction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tif = generate_synthetic_solar_orthomosaic(root / "site.tif", rows=2, cols=5)
            ds = RasterDataset(tif)

            res = SolarInspectionService.run_inspection(
                ds, convention=NamingConvention(row_prefixes=["U", "D"])
            )
            self.assertEqual(len(res.panels), 10)
            panel_ids = sorted(p.panel_no for p in res.panels)
            self.assertEqual(panel_ids, ["D1", "D2", "D3", "D4", "D5", "U1", "U2", "U3", "U4", "U5"])
            self.assertEqual(PanelNumberingEngine.find_duplicates(res.panels), {})

            det_by_panel = {d.panel_no: d for d in res.detections}
            # Verify injected faults are detected accurately
            self.assertEqual(det_by_panel["U2"].fault_type, FaultClass.HOTSPOT.value)
            self.assertEqual(det_by_panel["U4"].fault_type, FaultClass.UNDERPERFORMING.value)
            self.assertEqual(det_by_panel["D3"].fault_type, FaultClass.MULTI_CELL.value)
            self.assertEqual(det_by_panel["D5"].fault_type, FaultClass.HOTSPOT_AREA.value)
            self.assertEqual(det_by_panel["U1"].fault_type, FaultClass.NORMAL.value)

            # Manual correction & active-learning YOLO dataset export
            u2 = det_by_panel["U2"]
            SolarInspectionService.apply_manual_correction(
                res.detections, u2.detection_id, new_fault_type=FaultClass.HOTSPOT.value, verified_status="VERIFIED"
            )
            dm = DatasetManager(root / "yolo_ds")
            rgb = apply_thermal_colormap(ds.read_window(0, 0, ds.metadata.width, ds.metadata.height)[0])
            img_p, lbl_p = dm.export_corrected_detections("site_tile_01", rgb, res.detections)
            self.assertTrue(img_p.exists())
            self.assertTrue(lbl_p.exists())
            summary = dm.summarize_dataset()
            self.assertEqual(summary["train_images"], 1)
            self.assertEqual(summary["class_instances"][FaultClass.HOTSPOT.value], 1)

    def test_untrained_model_guard_and_evaluation_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reg = ModelRegistry(root / "registry")
            dummy_w = root / "untrained.pt"
            dummy_w.write_bytes(b"raw")
            reg.register_model("v0_untrained", "yolov8n-seg.pt", dummy_w, is_trained=False, classes=ALL_FAULT_CLASSES)

            seg = YoloSegmenter(registry=reg)
            with self.assertRaises(UntrainedModelError):
                seg.load_model("v0_untrained")
            self.assertEqual(len(reg.get_production_ready_models()), 0)

            rep = evaluate_predictions(
                ["HOTSPOT", "MULTI CELL", "NORMAL", "NORMAL"],
                ["HOTSPOT", "HOTSPOT", "NORMAL", "NORMAL"],
            )
            self.assertAlmostEqual(rep.accuracy, 0.75)
            self.assertEqual(rep.per_class["NORMAL"]["f1"], 1.0)


if __name__ == "__main__":
    unittest.main()
