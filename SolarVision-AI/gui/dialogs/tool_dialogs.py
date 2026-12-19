"""Functional dialogs for Processing Toolbox tools, Attribute Table, and GIS/Report Exports."""

from __future__ import annotations

from typing import Any, Dict, List

from PyQt5.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from gis.toolbox import ProcessingTool


class ToolboxParameterDialog(QDialog):
    """Auto-generated parameter input dialog for any ProcessingTool in the GIS Toolbox."""

    def __init__(self, tool: ProcessingTool, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.tool = tool
        self.setWindowTitle(f"SolarVision Toolbox – {tool.name}")
        self.setMinimumWidth(480)
        self._inputs: Dict[str, QLineEdit] = {}

        lay = QVBoxLayout(self)
        desc = QLabel(tool.description)
        desc.setWordWrap(True)
        lay.addWidget(desc)

        form = QFormLayout()
        for param in tool.parameters:
            edit = QLineEdit()
            if param.default is not None:
                edit.setText(str(param.default))
            edit.setPlaceholderText(param.description)
            self._inputs[param.name] = edit

            if param.param_type in {"raster", "vector", "output_file", "folder"}:
                row = QHBoxLayout()
                row.addWidget(edit, 1)
                browse_btn = QPushButton("...")
                browse_btn.setFixedWidth(34)
                browse_btn.clicked.connect(
                    lambda _c=False, e=edit, pt=param.param_type: self._browse(e, pt)
                )
                row.addWidget(browse_btn)
                form.addRow(f"{param.name}:", row)
            else:
                form.addRow(f"{param.name}:", edit)

        lay.addLayout(form)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

    def _browse(self, target: QLineEdit, ptype: str) -> None:
        if ptype == "folder":
            path = QFileDialog.getExistingDirectory(self, "Select Folder")
        elif ptype == "output_file":
            path, _ = QFileDialog.getSaveFileName(self, "Select Output File")
        else:
            path, _ = QFileDialog.getOpenFileName(self, "Select Input File")
        if path:
            target.setText(path)

    def get_parameters(self) -> Dict[str, Any]:
        params: Dict[str, Any] = {}
        for p in self.tool.parameters:
            raw = self._inputs[p.name].text().strip()
            if raw == "" and not p.required:
                params[p.name] = p.default
            elif p.param_type == "int":
                params[p.name] = int(raw)
            elif p.param_type == "float":
                params[p.name] = float(raw)
            elif p.param_type == "list":
                params[p.name] = [x.strip() for x in raw.strip("[]").replace("'", "").split(",") if x.strip()]
            else:
                params[p.name] = raw
        return params


class AttributeTableDialog(QDialog):
    """Searchable GIS Attribute Table dialog linked to map highlighting."""

    def __init__(self, title: str, rows: List[Dict[str, Any]], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Attribute Table – {title}")
        self.resize(780, 440)
        lay = QVBoxLayout(self)

        cols = list(rows[0].keys()) if rows else ["Info"]
        self.table = QTableWidget(len(rows), len(cols))
        self.table.setHorizontalHeaderLabels(cols)
        for r_idx, rec in enumerate(rows):
            for c_idx, col in enumerate(cols):
                self.table.setItem(r_idx, c_idx, QTableWidgetItem(str(rec.get(col, ""))))
        self.table.horizontalHeader().setStretchLastSection(True)
        lay.addWidget(self.table)

        close_btn = QPushButton("Close")
        close_btn.clicked.connect(self.accept)
        lay.addWidget(close_btn)


class ExportDialog(QDialog):
    """Unified dialog for GIS Export (SHP, GeoJSON, GPKG, CSV, GeoTIFF, Annotated GeoTIFF, PNG, JPEG)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("SolarVision AI – Geospatial Export")
        self.setMinimumWidth(440)
        lay = QVBoxLayout(self)
        form = QFormLayout()

        self.format_combo = QComboBox()
        self.format_combo.addItems(
            [
                "GeoPackage (.gpkg)",
                "GeoJSON (.geojson)",
                "ESRI Shapefile (.shp)",
                "CSV with Coordinates (.csv)",
                "Annotated GeoTIFF (.tif)",
                "Annotated PNG (.png)",
                "Annotated JPEG (.jpg)",
            ]
        )
        self.path_edit = QLineEdit()
        browse = QPushButton("Browse...")
        browse.clicked.connect(self._choose_path)
        row = QHBoxLayout()
        row.addWidget(self.path_edit, 1)
        row.addWidget(browse)

        form.addRow("Export Format:", self.format_combo)
        form.addRow("Output Path:", row)
        lay.addLayout(form)

        btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        lay.addWidget(btns)

    def _choose_path(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Choose Export Destination")
        if path:
            self.path_edit.setText(path)

    def get_selection(self) -> tuple[str, str]:
        return self.format_combo.currentText(), self.path_edit.text().strip()
