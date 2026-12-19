"""Stage 7 Export, Reporting & Toolbox Tests: SHP, GeoJSON, GPKG, CSV, Annotated GeoTIFF/PNG/JPG, PDF, Excel, Toolbox."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from openpyxl import load_workbook

from examples.generate_sample_data import generate_synthetic_solar_orthomosaic
from exports.gis_exporter import GISExporter
from gis.toolbox import ProcessingToolbox
from raster.raster_io import RasterDataset
from reports.excel_report import ExcelReportGenerator
from reports.pdf_report import PDFReportGenerator
from solar.inspection_service import SolarInspectionService


class TestStage7ExportsReports(unittest.TestCase):
    def test_all_exports_reports_and_toolbox(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tif = generate_synthetic_solar_orthomosaic(root / "site.tif", rows=2, cols=5)
            ds = RasterDataset(tif)
            res = SolarInspectionService.run_inspection(ds)

            # Vector exports
            for ext in (".shp", ".geojson", ".gpkg", ".csv"):
                out_v = GISExporter.export_vector_format(
                    res.detections, root / f"faults{ext}", crs_wkt=ds.metadata.crs_info.wkt
                )
                self.assertTrue(out_v.exists())

            # Annotated raster exports
            for ext in (".tif", ".png", ".jpg"):
                out_r = GISExporter.export_annotated_raster(
                    ds, res.panels, res.detections, root / f"annotated{ext}"
                )
                self.assertTrue(out_r.exists())

            # PDF & Excel reports
            pdf_p = PDFReportGenerator.generate(
                root / "inspection_report.pdf", "Test Solar Plant", ds, res.panels, res.detections, res.summary
            )
            self.assertTrue(pdf_p.exists())
            self.assertGreater(pdf_p.stat().st_size, 2000)

            xlsx_p = ExcelReportGenerator.generate(
                root / "inspection_report.xlsx", "Test Solar Plant", res.panels, res.detections, res.summary
            )
            self.assertTrue(xlsx_p.exists())
            wb = load_workbook(xlsx_p)
            self.assertIn("Executive Summary", wb.sheetnames)
            self.assertIn("Panel Inspection", wb.sheetnames)

            # Processing Toolbox validation & execution
            tb = ProcessingToolbox()
            grouped = tb.list_by_category()
            self.assertGreaterEqual(len(grouped["Raster"]), 6)
            self.assertGreaterEqual(len(grouped["Vector"]), 7)
            self.assertGreaterEqual(len(grouped["Solar AI"]), 7)

            bad = tb.run_tool("raster_statistics", {})
            self.assertFalse(bad.success)
            good = tb.run_tool("raster_statistics", {"input_raster": str(tif), "band": 1})
            self.assertTrue(good.success)
            self.assertGreater(good.outputs["max"], 60.0)


if __name__ == "__main__":
    unittest.main()
