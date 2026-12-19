"""Dedicated Solar AI Inspection Workspace with side-by-side Original vs AI view and manual correction."""

from __future__ import annotations

from typing import List, Optional

import numpy as np
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ai.schema import ALL_FAULT_CLASSES, FaultDetection


class SolarInspectionWorkspace(QWidget):
    """Side-by-side original thermal vs AI-detected workspace with manual verification & GIS sync."""

    detection_selected = pyqtSignal(str)  # panel_no
    detection_corrected = pyqtSignal(str, str, str, str)  # det_id, fault_type, status, notes

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._detections: List[FaultDetection] = []
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        splitter = QSplitter(Qt.Vertical)

        # Top: Side-by-side Original vs AI-Detected Thermal View
        img_container = QWidget()
        img_row = QHBoxLayout(img_container)

        orig_box = QVBoxLayout()
        orig_box.addWidget(QLabel("Original Thermal Image"))
        self.orig_label = QLabel("Load a thermal raster and run inspection.")
        self.orig_label.setAlignment(Qt.AlignCenter)
        self.orig_label.setMinimumHeight(240)
        self.orig_label.setStyleSheet("background: #11141A; border: 1px solid #334155;")
        orig_box.addWidget(self.orig_label, 1)

        ai_box = QVBoxLayout()
        ai_box.addWidget(QLabel("AI-Detected Thermal Image (Panel & Hotspot Overlays)"))
        self.ai_label = QLabel("AI overlays will appear here after inspection.")
        self.ai_label.setAlignment(Qt.AlignCenter)
        self.ai_label.setMinimumHeight(240)
        self.ai_label.setStyleSheet("background: #11141A; border: 1px solid #334155;")
        ai_box.addWidget(self.ai_label, 1)

        img_row.addLayout(orig_box, 1)
        img_row.addLayout(ai_box, 1)
        splitter.addWidget(img_container)

        # Bottom: Detection table + Manual Correction controls
        ctrl_container = QWidget()
        ctrl_lay = QVBoxLayout(ctrl_container)

        self.table = QTableWidget(0, 8)
        self.table.setHorizontalHeaderLabels(
            ["Detection ID", "Panel No", "Fault Type", "Severity", "Confidence", "Temp (°C)", "Status", "Notes"]
        )
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.itemSelectionChanged.connect(self._on_row_selected)
        ctrl_lay.addWidget(self.table, 1)

        edit_row = QHBoxLayout()
        self.fault_combo = QComboBox()
        self.fault_combo.addItems(ALL_FAULT_CLASSES)
        self.notes_edit = QLineEdit()
        self.notes_edit.setPlaceholderText("Inspector verification notes...")
        btn_verify = QPushButton("Verify")
        btn_reject = QPushButton("Reject (Normal)")
        btn_correct = QPushButton("Apply Correction")

        btn_verify.clicked.connect(lambda: self._emit_correction("VERIFIED"))
        btn_reject.clicked.connect(lambda: self._emit_correction("REJECTED", force_normal=True))
        btn_correct.clicked.connect(lambda: self._emit_correction("CORRECTED"))

        edit_row.addWidget(QLabel("Reclassify:"))
        edit_row.addWidget(self.fault_combo)
        edit_row.addWidget(self.notes_edit, 1)
        edit_row.addWidget(btn_verify)
        edit_row.addWidget(btn_reject)
        edit_row.addWidget(btn_correct)
        ctrl_lay.addLayout(edit_row)

        splitter.addWidget(ctrl_container)
        root.addWidget(splitter)

    def set_comparison_images(self, orig_rgb: np.ndarray, ai_rgb: np.ndarray) -> None:
        self.orig_label.setPixmap(self._rgb_to_pixmap(orig_rgb, self.orig_label))
        self.ai_label.setPixmap(self._rgb_to_pixmap(ai_rgb, self.ai_label))

    def set_detections(self, detections: List[FaultDetection]) -> None:
        self._detections = list(detections)
        self.table.setRowCount(0)
        for row, d in enumerate(self._detections):
            self.table.insertRow(row)
            temp_s = f"{d.temperature_value:.1f}" if d.temperature_value is not None else "Est. Only"
            vals = [
                d.detection_id,
                d.panel_no,
                d.fault_type,
                d.severity,
                f"{d.confidence:.2f}",
                temp_s,
                d.verified_status,
                d.notes,
            ]
            for col, v in enumerate(vals):
                self.table.setItem(row, col, QTableWidgetItem(v))

    def select_panel(self, panel_no: str) -> None:
        for row in range(self.table.rowCount()):
            item = self.table.item(row, 1)
            if item and item.text() == panel_no:
                self.table.selectRow(row)
                break

    def _on_row_selected(self) -> None:
        row = self.table.currentRow()
        if 0 <= row < len(self._detections):
            det = self._detections[row]
            self.fault_combo.setCurrentText(det.fault_type)
            self.notes_edit.setText(det.notes)
            self.detection_selected.emit(det.panel_no)

    def _emit_correction(self, status: str, force_normal: bool = False) -> None:
        row = self.table.currentRow()
        if not (0 <= row < len(self._detections)):
            return
        det = self._detections[row]
        new_fault = "NORMAL" if force_normal else self.fault_combo.currentText()
        notes = self.notes_edit.text().strip()
        self.detection_corrected.emit(det.detection_id, new_fault, status, notes)

    @staticmethod
    def _rgb_to_pixmap(rgb: np.ndarray, target_lbl: QLabel) -> QPixmap:
        h, w = rgb.shape[:2]
        c = np.ascontiguousarray(rgb, dtype=np.uint8)
        qimg = QImage(c.data, w, h, 3 * w, QImage.Format_RGB888)
        return QPixmap.fromImage(qimg.copy()).scaled(
            max(360, target_lbl.width()),
            max(240, target_lbl.height()),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation,
        )
