"""Interactive multi-layer GIS Map Canvas with zoom, pan, extent history, identify, measure, and panel selection."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from PyQt5.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt5.QtGui import QBrush, QColor, QImage, QPainter, QPen, QPixmap, QPolygonF
from PyQt5.QtWidgets import (
    QGraphicsItem,
    QGraphicsPixmapItem,
    QGraphicsPolygonItem,
    QGraphicsScene,
    QGraphicsView,
    QMenu,
    QWidget,
)
from shapely.geometry import Polygon

from ai.schema import FaultClass, FaultDetection, PanelRecord
from gis.crs_manager import CRSInfo, GeoTransformInfo

FAULT_QCOLOR: Dict[str, QColor] = {
    FaultClass.HOTSPOT.value: QColor(255, 59, 48, 190),
    FaultClass.MULTI_CELL.value: QColor(255, 149, 0, 190),
    FaultClass.UNDERPERFORMING.value: QColor(255, 204, 0, 190),
    FaultClass.HOTSPOT_AREA.value: QColor(215, 0, 120, 190),
    FaultClass.NORMAL.value: QColor(52, 199, 89, 140),
    FaultClass.UNKNOWN_ANOMALY.value: QColor(175, 82, 222, 190),
}


class GISMapCanvas(QGraphicsView):
    """High-performance raster & vector GIS canvas with interactive tools and extent navigation."""

    coordinates_moved = pyqtSignal(float, float, str)
    pixel_identified = pyqtSignal(int, int)
    panel_clicked = pyqtSignal(str)
    measurement_updated = pyqtSignal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.scene_obj = QGraphicsScene(self)
        self.setScene(self.scene_obj)
        self.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorUnderMouse)
        self.setMouseTracking(True)
        self.setBackgroundBrush(QBrush(QColor("#11141A")))

        self._mode: str = "pan"  # pan | select | identify | measure_dist | measure_area
        self._extent_history: List[QRectF] = []
        self._extent_idx: int = -1
        self._measure_pts: List[QPointF] = []

        self._raster_item: Optional[QGraphicsPixmapItem] = None
        self._panel_items: Dict[str, QGraphicsPolygonItem] = {}
        self._geotransform: Optional[GeoTransformInfo] = None
        self._crs_info: Optional[CRSInfo] = None

        self.setDragMode(QGraphicsView.ScrollHandDrag)

    def set_tool_mode(self, mode: str) -> None:
        self._mode = mode
        self._measure_pts.clear()
        if mode == "pan":
            self.setDragMode(QGraphicsView.ScrollHandDrag)
            self.setCursor(Qt.OpenHandCursor)
        else:
            self.setDragMode(QGraphicsView.NoDrag)
            self.setCursor(Qt.CrossCursor)

    def display_raster_rgb(
        self,
        rgb: np.ndarray,
        geotransform: Optional[GeoTransformInfo] = None,
        crs_info: Optional[CRSInfo] = None,
    ) -> None:
        h, w = rgb.shape[:2]
        contiguous = np.ascontiguousarray(rgb, dtype=np.uint8)
        qimg = QImage(contiguous.data, w, h, 3 * w, QImage.Format_RGB888)
        pix = QPixmap.fromImage(qimg.copy())
        if self._raster_item is not None:
            self.scene_obj.removeItem(self._raster_item)
        self._raster_item = self.scene_obj.addPixmap(pix)
        self._raster_item.setZValue(0)
        self._geotransform = geotransform
        self._crs_info = crs_info
        self.scene_obj.setSceneRect(0, 0, w, h)
        self.zoom_full_extent()

    def display_panels_and_detections(
        self, panels: List[PanelRecord], detections: List[FaultDetection]
    ) -> None:
        for item in self._panel_items.values():
            self.scene_obj.removeItem(item)
        self._panel_items.clear()

        det_by_panel = {d.panel_no: d for d in detections}
        for p in panels:
            det = det_by_panel.get(p.panel_no)
            color = FAULT_QCOLOR.get(det.fault_type, QColor(52, 199, 89, 140)) if det else QColor(52, 199, 89, 140)
            qpoly = QPolygonF([QPointF(x, y) for x, y in p.polygon_px])
            poly_item = self.scene_obj.addPolygon(
                qpoly,
                QPen(color, 2.0),
                QBrush(QColor(color.red(), color.green(), color.blue(), 45)),
            )
            poly_item.setZValue(10)
            poly_item.setData(0, p.panel_no)
            poly_item.setToolTip(
                f"Panel {p.panel_no}\nFault: {det.fault_type if det else 'NORMAL'}\n"
                f"Severity: {det.severity if det else 'NORMAL'}"
            )
            poly_item.setFlag(QGraphicsItem.ItemIsSelectable, True)
            self._panel_items[p.panel_no] = poly_item

    def highlight_panel(self, panel_no: str) -> None:
        item = self._panel_items.get(panel_no)
        if item is not None:
            self.scene_obj.clearSelection()
            item.setSelected(True)
            self.centerOn(item)
            self._record_extent()

    def zoom_in(self) -> None:
        self.scale(1.25, 1.25)
        self._record_extent()

    def zoom_out(self) -> None:
        self.scale(0.8, 0.8)
        self._record_extent()

    def zoom_full_extent(self) -> None:
        if not self.scene_obj.sceneRect().isNull():
            self.fitInView(self.scene_obj.sceneRect(), Qt.KeepAspectRatio)
            self._record_extent()

    def previous_extent(self) -> None:
        if self._extent_idx > 0:
            self._extent_idx -= 1
            self.fitInView(self._extent_history[self._extent_idx], Qt.KeepAspectRatio)

    def next_extent(self) -> None:
        if self._extent_idx + 1 < len(self._extent_history):
            self._extent_idx += 1
            self.fitInView(self._extent_history[self._extent_idx], Qt.KeepAspectRatio)

    def _record_extent(self) -> None:
        rect = self.mapToScene(self.viewport().rect()).boundingRect()
        if self._extent_idx + 1 < len(self._extent_history):
            self._extent_history = self._extent_history[: self._extent_idx + 1]
        self._extent_history.append(rect)
        self._extent_idx = len(self._extent_history) - 1

    def wheelEvent(self, event) -> None:
        factor = 1.15 if event.angleDelta().y() > 0 else 1.0 / 1.15
        self.scale(factor, factor)

    def mouseMoveEvent(self, event) -> None:
        pt = self.mapToScene(event.pos())
        if self._geotransform is not None and self._crs_info and self._crs_info.is_georeferenced:
            mx, my = self._geotransform.pixel_to_map(pt.x(), pt.y())
            label = f"{self._crs_info.epsg_code or self._crs_info.name}"
            self.coordinates_moved.emit(mx, my, label)
        else:
            self.coordinates_moved.emit(pt.x(), pt.y(), "Pixel Space (Non-georeferenced)")
        super().mouseMoveEvent(event)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.RightButton:
            self._show_context_menu(event.globalPos())
            return

        pt = self.mapToScene(event.pos())
        if self._mode == "identify":
            self.pixel_identified.emit(int(pt.x()), int(pt.y()))
        elif self._mode == "select":
            for item in self.items(event.pos()):
                pno = item.data(0)
                if pno:
                    self.panel_clicked.emit(str(pno))
                    break
        elif self._mode == "measure_dist":
            self._measure_pts.append(pt)
            if len(self._measure_pts) >= 2:
                total = 0.0
                for a, b in zip(self._measure_pts[:-1], self._measure_pts[1:]):
                    if self._geotransform is not None:
                        ax, ay = self._geotransform.pixel_to_map(a.x(), a.y())
                        bx, by = self._geotransform.pixel_to_map(b.x(), b.y())
                        total += math.hypot(bx - ax, by - ay)
                    else:
                        total += math.hypot(b.x() - a.x(), b.y() - a.y())
                unit = self._crs_info.axis_units if (self._crs_info and self._crs_info.is_georeferenced) else "px"
                self.measurement_updated.emit(f"Measured Distance ({len(self._measure_pts)} pts): {total:.3f} {unit}")
        elif self._mode == "measure_area":
            self._measure_pts.append(pt)
            if len(self._measure_pts) >= 3:
                coords = []
                for p in self._measure_pts:
                    coords.append(
                        self._geotransform.pixel_to_map(p.x(), p.y())
                        if self._geotransform is not None
                        else (p.x(), p.y())
                    )
                area = Polygon(coords).area
                unit = f"{self._crs_info.axis_units}²" if (self._crs_info and self._crs_info.is_georeferenced) else "px²"
                self.measurement_updated.emit(f"Measured Area ({len(self._measure_pts)} pts): {area:.3f} {unit}")

        super().mousePressEvent(event)

    def _show_context_menu(self, global_pos) -> None:
        menu = QMenu(self)
        a_full = menu.addAction("Zoom to Full Extent")
        a_pan = menu.addAction("Pan Tool")
        a_id = menu.addAction("Identify Pixel / Panel")
        chosen = menu.exec_(global_pos)
        if chosen == a_full:
            self.zoom_full_extent()
        elif chosen == a_pan:
            self.set_tool_mode("pan")
        elif chosen == a_id:
            self.set_tool_mode("identify")
