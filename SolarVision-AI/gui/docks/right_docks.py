"""Right dock panels: Layer Properties, Raster/Vector Properties, AI Parameters, Panel Info, Attributes, Processing Settings."""

from __future__ import annotations

from typing import Any, Dict, Optional

from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from thermal.colormaps import AVAILABLE_COLORMAPS


class RightDockContainer(QTabWidget):
    """Unified Right Dock housing Properties, AI Parameters, Panel Information, Feature Attributes, and Settings."""

    colormap_changed = pyqtSignal(str)
    ai_params_changed = pyqtSignal(dict)
    run_ai_requested = pyqtSignal(dict)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumWidth(290)

        # 1. Layer / Raster / Vector Properties
        self.props_text = QTextEdit()
        self.props_text.setReadOnly(True)
        self.colormap_combo = QComboBox()
        self.colormap_combo.addItems(AVAILABLE_COLORMAPS)
        self.colormap_combo.currentTextChanged.connect(self.colormap_changed.emit)
        props_w = QWidget()
        props_lay = QVBoxLayout(props_w)
        props_form = QFormLayout()
        props_form.addRow("Thermal Colormap:", self.colormap_combo)
        props_lay.addLayout(props_form)
        props_lay.addWidget(QLabel("Active Layer / Raster / Vector Properties:"))
        props_lay.addWidget(self.props_text)
        self.addTab(props_w, "Properties")

        # 2. AI Detection Parameters
        ai_w = QWidget()
        ai_form = QFormLayout(ai_w)
        self.z_thresh_spin = QDoubleSpinBox()
        self.z_thresh_spin.setRange(1.5, 10.0)
        self.z_thresh_spin.setSingleStep(0.1)
        self.z_thresh_spin.setValue(3.2)

        self.min_area_spin = QSpinBox()
        self.min_area_spin.setRange(50, 100000)
        self.min_area_spin.setValue(400)

        self.prefixes_edit = QLineEdit("U,D")
        self.prefer_gpu_chk = QCheckBox("Use NVIDIA GPU (CUDA) if available")
        self.prefer_gpu_chk.setChecked(True)

        self.run_ai_btn = QPushButton("Run Solar AI Inspection")
        self.run_ai_btn.clicked.connect(lambda: self.run_ai_requested.emit(self.get_ai_params()))

        ai_form.addRow("Local Contrast Z-Threshold:", self.z_thresh_spin)
        ai_form.addRow("Min Panel Area (px²):", self.min_area_spin)
        ai_form.addRow("Row Naming Prefixes:", self.prefixes_edit)
        ai_form.addRow(self.prefer_gpu_chk)
        ai_form.addRow(self.run_ai_btn)
        self.addTab(ai_w, "AI Params")

        # 3. Panel Information & Feature Attributes
        self.attr_table = QTableWidget(0, 2)
        self.attr_table.setHorizontalHeaderLabels(["Attribute", "Value"])
        self.attr_table.horizontalHeader().setStretchLastSection(True)
        self.addTab(self.attr_table, "Panel / Attrs")

        # 4. Processing Settings
        proc_w = QWidget()
        proc_form = QFormLayout(proc_w)
        self.tile_size_spin = QSpinBox()
        self.tile_size_spin.setRange(256, 2048)
        self.tile_size_spin.setSingleStep(128)
        self.tile_size_spin.setValue(640)

        self.overlap_spin = QSpinBox()
        self.overlap_spin.setRange(0, 256)
        self.overlap_spin.setSingleStep(16)
        self.overlap_spin.setValue(64)

        proc_form.addRow("Tile Window Size (px):", self.tile_size_spin)
        proc_form.addRow("Tile Overlap (px):", self.overlap_spin)
        self.addTab(proc_w, "Settings")

    def get_ai_params(self) -> Dict[str, Any]:
        prefixes = [p.strip() for p in self.prefixes_edit.text().split(",") if p.strip()] or ["U", "D"]
        return {
            "z_threshold": float(self.z_thresh_spin.value()),
            "min_panel_area_px": float(self.min_area_spin.value()),
            "row_prefixes": prefixes,
            "prefer_gpu": bool(self.prefer_gpu_chk.isChecked()),
            "tile_size": int(self.tile_size_spin.value()),
            "overlap": int(self.overlap_spin.value()),
        }

    def show_properties(self, properties: Dict[str, Any]) -> None:
        lines = [f"{k}: {v}" for k, v in properties.items()]
        self.props_text.setPlainText("\n".join(lines))

    def show_attributes(self, attrs: Dict[str, Any]) -> None:
        self.attr_table.setRowCount(0)
        for row, (k, v) in enumerate(attrs.items()):
            self.attr_table.insertRow(row)
            self.attr_table.setItem(row, 0, QTableWidgetItem(str(k)))
            self.attr_table.setItem(row, 1, QTableWidgetItem(str(v)))
        self.setCurrentWidget(self.attr_table)
