"""Professional ReportLab PDF solar thermal inspection report generator."""

from __future__ import annotations

import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from ai.schema import FaultClass, FaultDetection, PanelRecord
from core.logging_system import get_logger
from exports.gis_exporter import GISExporter
from raster.raster_io import RasterDataset

logger = get_logger("pdf_report")


class PDFReportGenerator:
    """Builds a structured solar thermal inspection PDF with KPIs, tables, and fault snapshots."""

    @staticmethod
    def generate(
        output_path: str | Path,
        project_name: str,
        dataset: Optional[RasterDataset],
        panels: List[PanelRecord],
        detections: List[FaultDetection],
        summary: Dict[str, Any],
        model_info: str = "Thermal Local-Contrast Engine v1 (Non-YOLO Heuristic)",
    ) -> Path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        doc = SimpleDocTemplate(
            str(out),
            pagesize=A4,
            leftMargin=16 * mm,
            rightMargin=16 * mm,
            topMargin=16 * mm,
            bottomMargin=16 * mm,
            title=f"SolarVision AI Inspection Report - {project_name}",
        )

        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            "SVTitle",
            parent=styles["Heading1"],
            fontSize=18,
            textColor=colors.HexColor("#0F2942"),
            spaceAfter=6,
        )
        h2_style = ParagraphStyle(
            "SVH2",
            parent=styles["Heading2"],
            fontSize=12,
            textColor=colors.HexColor("#1B4965"),
            spaceBefore=12,
            spaceAfter=6,
        )
        body_style = ParagraphStyle(
            "SVBody",
            parent=styles["Normal"],
            fontSize=9.5,
            leading=13,
            textColor=colors.HexColor("#1E293B"),
        )
        warn_style = ParagraphStyle(
            "SVWarn",
            parent=body_style,
            textColor=colors.HexColor("#92400E"),
            backColor=colors.HexColor("#FEF3C7"),
            borderPadding=6,
        )

        story: List[Any] = []
        story.append(Paragraph("SolarVision AI – Solar Thermal Inspection Report", title_style))
        story.append(
            Paragraph(
                f"<b>Project:</b> {project_name} &nbsp;|&nbsp; "
                f"<b>Processing Date:</b> {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')} &nbsp;|&nbsp; "
                f"<b>AI / Analysis Engine:</b> {model_info}",
                body_style,
            )
        )
        if dataset is not None:
            meta = dataset.metadata
            story.append(
                Paragraph(
                    f"<b>Source Raster:</b> {Path(meta.path).name} "
                    f"({meta.width}x{meta.height} px, {meta.band_count} band(s)) &nbsp;|&nbsp; "
                    f"<b>CRS:</b> {meta.crs_info.epsg_code or meta.crs_info.name}",
                    body_style,
                )
            )
        story.append(Spacer(1, 8))

        if not summary.get("is_radiometric", False):
            story.append(
                Paragraph(
                    "<b>Radiometry Notice:</b> Source imagery does not contain verified radiometric "
                    "temperature calibration metadata. Thermal metrics are reported as relative intensity "
                    "estimates rather than measured °C temperatures.",
                    warn_style,
                )
            )
            story.append(Spacer(1, 8))

        # Executive Summary KPI Table
        story.append(Paragraph("1. Inspection Summary", h2_style))
        kpi_data = [
            ["Total Inspected Panels", "Normal Panels", "Faulty Panels", "Temperature Mode"],
            [
                str(summary.get("total_panels", len(panels))),
                str(summary.get("normal_panels", 0)),
                str(summary.get("faulty_panels", 0)),
                str(summary.get("temperature_mode", "UNKNOWN")),
            ],
        ]
        kpi_tbl = Table(kpi_data, colWidths=[42 * mm, 36 * mm, 36 * mm, 64 * mm])
        kpi_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F2942")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 9),
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#F8FAFC")),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        story.append(kpi_tbl)
        story.append(Spacer(1, 8))

        # Fault Categories & Severity Distribution
        story.append(Paragraph("2. Fault Categories & Severity Distribution", h2_style))
        dist_rows = [["Category / Severity", "Count"]]
        for k, v in sorted(summary.get("fault_categories", {}).items()):
            dist_rows.append([f"Fault: {k}", str(v)])
        for k, v in sorted(summary.get("severity_distribution", {}).items()):
            dist_rows.append([f"Severity: {k}", str(v)])
        dist_tbl = Table(dist_rows, colWidths=[120 * mm, 58 * mm])
        dist_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1B4965")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                    ("ALIGN", (1, 1), (1, -1), "RIGHT"),
                ]
            )
        )
        story.append(dist_tbl)
        story.append(Spacer(1, 8))

        # Annotated Overview & Fault Snapshots
        tmp_files: List[Path] = []
        if dataset is not None:
            story.append(Paragraph("3. Annotated Thermal Map & Fault Snapshots", h2_style))
            annotated = GISExporter.render_annotated_rgb(dataset, panels, detections)
            tmp_dir = Path(tempfile.mkdtemp(prefix="svai_pdf_"))
            ov_path = tmp_dir / "annotated_overview.png"
            cv2.imwrite(str(ov_path), cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))
            tmp_files.append(ov_path)
            h_img, w_img = annotated.shape[:2]
            max_w = 175 * mm
            disp_h = min(95 * mm, max_w * (h_img / max(1, w_img)))
            disp_w = disp_h * (w_img / max(1, h_img))
            story.append(RLImage(str(ov_path), width=disp_w, height=disp_h))
            story.append(Spacer(1, 6))

            # Up to 4 zoomed fault snapshots
            faulty_dets = [d for d in detections if d.fault_type != FaultClass.NORMAL.value][:4]
            if faulty_dets:
                snap_cells = []
                for idx, d in enumerate(faulty_dets):
                    x, y, bw, bh = d.bbox_px
                    pad = 24
                    x0 = max(0, x - pad)
                    y0 = max(0, y - pad)
                    x1 = min(w_img, x + max(bw, 16) + pad)
                    y1 = min(h_img, y + max(bh, 16) + pad)
                    crop = annotated[y0:y1, x0:x1]
                    if crop.size == 0:
                        continue
                    sp = tmp_dir / f"fault_snap_{idx}.png"
                    cv2.imwrite(str(sp), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
                    tmp_files.append(sp)
                    snap_cells.append(
                        [
                            RLImage(str(sp), width=36 * mm, height=30 * mm),
                            Paragraph(f"<b>{d.panel_no}</b><br/>{d.fault_type} ({d.severity})", body_style),
                        ]
                    )
                if snap_cells:
                    snap_tbl = Table([ [c[0] for c in snap_cells], [c[1] for c in snap_cells] ])
                    snap_tbl.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER")]))
                    story.append(snap_tbl)
                    story.append(Spacer(1, 8))

        # Panel-Wise Inspection Table
        story.append(Paragraph("4. Panel-Wise Inspection Table", h2_style))
        tbl_rows = [["Panel No", "Fault Type", "Severity", "Conf.", "Temp (°C)", "Coordinates", "Status"]]
        for d in detections:
            temp_str = f"{d.temperature_value:.1f}" if d.temperature_value is not None else "N/A (Est.)"
            coord_str = f"{d.coord_x:.4f}, {d.coord_y:.4f}" if d.is_georeferenced else f"px({d.coord_x:.0f},{d.coord_y:.0f})"
            tbl_rows.append(
                [
                    d.panel_no,
                    d.fault_type,
                    d.severity,
                    f"{d.confidence:.2f}",
                    temp_str,
                    coord_str,
                    d.verified_status,
                ]
            )
        p_tbl = Table(
            tbl_rows,
            colWidths=[20 * mm, 32 * mm, 20 * mm, 14 * mm, 22 * mm, 44 * mm, 24 * mm],
            repeatRows=1,
        )
        p_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F2942")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8),
                    ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ]
            )
        )
        story.append(p_tbl)

        doc.build(story)
        logger.info("Generated PDF inspection report at %s", out)
        return out
