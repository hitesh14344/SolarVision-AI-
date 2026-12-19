"""Professional OpenPyXL Excel solar thermal inspection report generator."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

from ai.schema import FaultDetection, PanelRecord
from core.logging_system import get_logger

logger = get_logger("excel_report")


class ExcelReportGenerator:
    """Exports a multi-sheet styled Excel workbook with summary KPIs, distributions, and panel-wise tables."""

    @staticmethod
    def generate(
        output_path: str | Path,
        project_name: str,
        panels: List[PanelRecord],
        detections: List[FaultDetection],
        summary: Dict[str, Any],
        model_info: str = "Thermal Local-Contrast Engine v1",
    ) -> Path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        wb = Workbook()
        header_fill = PatternFill("solid", fgColor="0F2942")
        header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
        bold_font = Font(name="Calibri", size=11, bold=True, color="0F2942")

        # Sheet 1: Executive Summary
        ws_sum = wb.active
        ws_sum.title = "Executive Summary"
        ws_sum.append(["SolarVision AI – Inspection Report Summary", ""])
        ws_sum["A1"].font = Font(name="Calibri", size=14, bold=True, color="0F2942")
        ws_sum.append(["Project Name", project_name])
        ws_sum.append(["Generated At (UTC)", datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")])
        ws_sum.append(["AI / Analysis Engine", model_info])
        ws_sum.append(["Total Inspected Panels", summary.get("total_panels", len(panels))])
        ws_sum.append(["Normal Panels", summary.get("normal_panels", 0)])
        ws_sum.append(["Faulty Panels", summary.get("faulty_panels", 0)])
        ws_sum.append(["Temperature Mode", summary.get("temperature_mode", "UNKNOWN")])
        ws_sum.append([])
        ws_sum.append(["Fault Category", "Panel Count"])
        for cell in ws_sum[10]:
            cell.fill = header_fill
            cell.font = header_font
        for k, v in sorted(summary.get("fault_categories", {}).items()):
            ws_sum.append([k, v])

        ws_sum.append([])
        sev_hdr_row = ws_sum.max_row + 1
        ws_sum.append(["Severity Level", "Panel Count"])
        for cell in ws_sum[sev_hdr_row]:
            cell.fill = header_fill
            cell.font = header_font
        for k, v in sorted(summary.get("severity_distribution", {}).items()):
            ws_sum.append([k, v])

        ws_sum.column_dimensions["A"].width = 30
        ws_sum.column_dimensions["B"].width = 42

        # Sheet 2: Panel-Wise Inspection
        ws_det = wb.create_sheet("Panel Inspection")
        headers = [
            "Detection_ID",
            "Panel_No",
            "Fault_Type",
            "Confidence",
            "Severity",
            "Fault_Area",
            "Temperature_C",
            "Temperature_Mode",
            "Coord_X",
            "Coord_Y",
            "Is_Georeferenced",
            "Model_Version",
            "Verified_Status",
            "Notes",
        ]
        ws_det.append(headers)
        for cell in ws_det[1]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center")

        for d in detections:
            ws_det.append(
                [
                    d.detection_id,
                    d.panel_no,
                    d.fault_type,
                    round(float(d.confidence), 4),
                    d.severity,
                    round(float(d.fault_area), 4),
                    d.temperature_value if d.temperature_value is not None else "N/A",
                    d.temperature_mode,
                    d.coord_x,
                    d.coord_y,
                    "Yes" if d.is_georeferenced else "No",
                    d.model_version,
                    d.verified_status,
                    d.notes,
                ]
            )

        ws_det.freeze_panes = "A2"
        for col in ws_det.columns:
            max_len = max(len(str(c.value or "")) for c in col)
            ws_det.column_dimensions[col[0].column_letter].width = min(40, max(12, max_len + 3))

        wb.save(out)
        logger.info("Generated Excel inspection report at %s", out)
        return out
