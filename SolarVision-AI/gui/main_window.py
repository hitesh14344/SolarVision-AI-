"""Main desktop window for SolarVision AI – Professional Geospatial Intelligence Platform."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import (
    QDockWidget,
    QFileDialog,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QStatusBar,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ai.models.model_registry import ModelRegistry
from ai.schema import FaultDetection, PanelRecord
from ai.training.dataset_manager import DatasetManager
from application.configuration import AppConfig
from application.startup import RuntimeEnvironment, inspect_runtime
from core.layer_manager import LayerManager
from core.logging_system import get_logger, register_log_listener
from core.memory_manager import MemoryManager
from core.project_manager import ProjectManager
from core.task_manager import TaskManager
from exports.gis_exporter import GISExporter
from gis.toolbox import ProcessingToolbox
from gui.dialogs.tool_dialogs import AttributeTableDialog, ExportDialog, ToolboxParameterDialog
from gui.docks.bottom_docks import BottomDockContainer
from gui.docks.left_docks import LeftDockContainer
from gui.docks.right_docks import RightDockContainer
from gui.map_canvas.canvas_widget import GISMapCanvas
from gui.ribbon.ribbon_bar import RibbonBar
from gui.widgets.inspection_workspace import SolarInspectionWorkspace
from raster.raster_io import RasterDataset
from raster.raster_ops import RasterOps
from reports.excel_report import ExcelReportGenerator
from reports.pdf_report import PDFReportGenerator
from solar.inspection_service import InspectionResult, SolarInspectionService
from solar.panel_numbering import NamingConvention, PanelNumberingEngine
from thermal.colormaps import apply_thermal_colormap
from thermal.radiometry import RadiometryEngine
from thermal.thermal_analyzer import ThermalAnalyzer
from vector.vector_io import VectorIO

logger = get_logger("main_window")


class SolarVisionMainWindow(QMainWindow):
    """Professional desktop GIS & Solar AI application window inspired by Agisoft Metashape & ArcGIS Pro."""

    def __init__(
        self,
        config: AppConfig,
        runtime_env: Optional[RuntimeEnvironment] = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.config = config
        self.runtime_env = runtime_env or inspect_runtime()
        self.setWindowTitle(f"{config.app_name} – {config.app_subtitle}")
        self.resize(1480, 900)

        # Core engines
        self.layer_manager = LayerManager()
        self.project_manager = ProjectManager(self.layer_manager)
        self.task_manager = TaskManager(max_workers=config.max_workers)
        self.memory_manager = MemoryManager()
        self.toolbox = ProcessingToolbox()
        self.model_registry = ModelRegistry(Path.home() / ".solarvision_ai" / "models")

        # Active data state
        self._active_dataset: Optional[RasterDataset] = None
        self._current_colormap: str = config.default_colormap
        self._panels: List[PanelRecord] = []
        self._detections: List[FaultDetection] = []
        self._last_summary: Dict[str, Any] = {}

        self._build_ui()
        self._wire_signals()
        self._setup_autosave()
        self._refresh_all_views()

    def _build_ui(self) -> None:
        # Central layout: Top Ribbon + Center Multi-Tab Workspace
        central = QWidget()
        c_lay = QVBoxLayout(central)
        c_lay.setContentsMargins(0, 0, 0, 0)
        c_lay.setSpacing(0)

        self.ribbon = RibbonBar()
        c_lay.addWidget(self.ribbon)

        self.workspace_tabs = QTabWidget()
        self.workspace_tabs.setTabsClosable(False)
        self.map_canvas = GISMapCanvas()
        self.inspection_workspace = SolarInspectionWorkspace()
        self.workspace_tabs.addTab(self.map_canvas, "Map Canvas")
        self.workspace_tabs.addTab(self.inspection_workspace, "Solar AI Inspection")
        c_lay.addWidget(self.workspace_tabs, 1)
        self.setCentralWidget(central)

        # Movable / resizable / hideable docks
        self.left_widget = LeftDockContainer(self.toolbox)
        self.left_dock = QDockWidget("Workspace & Layers", self)
        self.left_dock.setWidget(self.left_widget)
        self.addDockWidget(Qt.LeftDockWidgetArea, self.left_dock)

        self.right_widget = RightDockContainer()
        self.right_dock = QDockWidget("Inspector & Properties", self)
        self.right_dock.setWidget(self.right_widget)
        self.addDockWidget(Qt.RightDockWidgetArea, self.right_dock)

        self.bottom_widget = BottomDockContainer()
        self.bottom_dock = QDockWidget("Processing Console & Tasks", self)
        self.bottom_dock.setWidget(self.bottom_widget)
        self.addDockWidget(Qt.BottomDockWidgetArea, self.bottom_dock)

        # Status Bar: Coordinates, CRS, Raster Resolution
        status = QStatusBar()
        self.coord_lbl = QLabel("Coords: --")
        self.crs_lbl = QLabel("CRS: Non-Georeferenced")
        self.res_lbl = QLabel("Resolution: --")
        status.addPermanentWidget(self.coord_lbl, 2)
        status.addPermanentWidget(self.crs_lbl, 1)
        status.addPermanentWidget(self.res_lbl, 1)
        self.setStatusBar(status)

    def _wire_signals(self) -> None:
        self.ribbon.action_triggered.connect(self.handle_action)

        # Left Dock
        self.left_widget.layer_selected.connect(self._on_layer_selected)
        self.left_widget.layer_visibility_toggled.connect(self.layer_manager.set_visibility)
        self.left_widget.layer_remove_requested.connect(self.layer_manager.remove_layer)
        self.left_widget.layer_move_requested.connect(self._on_layer_move)
        self.left_widget.tool_activated.connect(self._open_toolbox_tool)
        self.left_widget.file_activated.connect(self._open_file_from_browser)
        self.left_widget.recent_project_activated.connect(self._open_project_path)

        # Right Dock
        self.right_widget.colormap_changed.connect(self._on_colormap_changed)
        self.right_widget.run_ai_requested.connect(lambda params: self._run_full_inspection(params))

        # Bottom Dock & Logging
        self.bottom_widget.cancel_task_requested.connect(self.task_manager.cancel)
        register_log_listener(self.bottom_widget.append_log)
        self.task_manager.add_listener(lambda _rec: self.bottom_widget.refresh_tasks(self.task_manager.list_tasks()))
        self.layer_manager.add_listener(self._refresh_all_views)

        # Map Canvas & Inspection Sync
        self.map_canvas.coordinates_moved.connect(
            lambda x, y, crs: self.coord_lbl.setText(f"Coords: {x:.4f}, {y:.4f} | {crs}")
        )
        self.map_canvas.pixel_identified.connect(self._on_pixel_identified)
        self.map_canvas.panel_clicked.connect(self._on_panel_clicked_on_map)
        self.map_canvas.measurement_updated.connect(self.bottom_widget.append_console)
        self.inspection_workspace.detection_selected.connect(self.map_canvas.highlight_panel)
        self.inspection_workspace.detection_corrected.connect(self._on_detection_corrected)

    def _setup_autosave(self) -> None:
        self.autosave_timer = QTimer(self)
        self.autosave_timer.timeout.connect(self._run_autosave)
        self.autosave_timer.start(max(30, self.config.autosave_interval_sec) * 1000)

    def _run_autosave(self) -> None:
        if self.project_manager.is_dirty:
            self.project_manager.autosave()
            self.bottom_widget.append_console("[Autosave] Recovery snapshot updated.")

    def _refresh_all_views(self) -> None:
        layers = self.layer_manager.list_layers()
        self.left_widget.refresh_layers(layers)
        self.left_widget.refresh_project_explorer(
            self.project_manager.project_name,
            len(layers),
            len(self._panels),
            len(self._detections),
        )
        self.left_widget.refresh_recent_projects(self.project_manager.get_recent_projects())

    # ---- RIBBON ACTION DISPATCHER (ZERO FAKE BUTTONS) ----
    def handle_action(self, action_id: str) -> None:
        if action_id.startswith("tool_"):
            self._open_toolbox_tool(action_id[len("tool_") :])
            return

        handlers = {
            "project_new": self._action_new_project,
            "project_open": self._action_open_project,
            "project_save": self._action_save_project,
            "project_save_as": self._action_save_project_as,
            "project_properties": self._action_project_properties,
            "project_history": self._action_project_history,
            "export_gis": self._action_export_gis,
            "export_pdf": self._action_export_pdf,
            "export_excel": self._action_export_excel,
            "add_raster": self._action_add_raster,
            "add_vector": self._action_add_vector,
            "map_pan": lambda: self.map_canvas.set_tool_mode("pan"),
            "map_zoom_in": self.map_canvas.zoom_in,
            "map_zoom_out": self.map_canvas.zoom_out,
            "map_full_extent": self.map_canvas.zoom_full_extent,
            "map_prev_extent": self.map_canvas.previous_extent,
            "map_next_extent": self.map_canvas.next_extent,
            "map_select": lambda: self.map_canvas.set_tool_mode("select"),
            "map_identify": lambda: self.map_canvas.set_tool_mode("identify"),
            "map_measure_dist": lambda: self.map_canvas.set_tool_mode("measure_dist"),
            "map_measure_area": lambda: self.map_canvas.set_tool_mode("measure_area"),
            "view_map_tab": lambda: self.workspace_tabs.setCurrentWidget(self.map_canvas),
            "view_inspection_tab": lambda: self.workspace_tabs.setCurrentWidget(self.inspection_workspace),
            "view_new_map_tab": self._action_new_map_tab,
            "toggle_left_dock": lambda: self.left_dock.setVisible(not self.left_dock.isVisible()),
            "toggle_right_dock": lambda: self.right_dock.setVisible(not self.right_dock.isVisible()),
            "toggle_bottom_dock": lambda: self.bottom_dock.setVisible(not self.bottom_dock.isVisible()),
            "restore_layout": self._action_restore_layout,
            "raster_colormap_ironbow": lambda: self._on_colormap_changed("ironbow"),
            "raster_colormap_inferno": lambda: self._on_colormap_changed("inferno"),
            "raster_colormap_whitehot": lambda: self._on_colormap_changed("white_hot"),
            "raster_histogram": self._action_raster_histogram,
            "raster_stats": self._action_raster_stats,
            "vector_attr_table": self._action_attribute_table,
            "vector_create_polygon": lambda: self._action_create_empty_vector("polygon"),
            "vector_create_point": lambda: self._action_create_empty_vector("point"),
            "vector_calc_geom": self._action_calc_vector_geom,
            "thermal_clahe": self._action_thermal_clahe,
            "thermal_anomalies": self._action_thermal_anomalies,
            "thermal_compare": self._action_thermal_compare,
            "crs_inspect": self._action_crs_inspect,
            "ai_run_inspection": lambda: self._run_full_inspection(self.right_widget.get_ai_params()),
            "ai_number_panels": self._action_auto_number_panels,
            "ai_check_duplicates": self._action_check_duplicates,
            "ai_export_dataset": self._action_export_yolo_dataset,
            "ai_train_model": self._action_train_model_info,
            "ai_model_registry": self._action_show_model_registry,
            "proc_open_toolbox": lambda: (self.left_dock.show(), self.left_widget.setCurrentWidget(self.left_widget.toolbox_tree)),
            "proc_show_tasks": lambda: (self.bottom_dock.show(), self.bottom_widget.setCurrentIndex(2)),
            "proc_cancel_all": self._action_cancel_all_tasks,
            "proc_hardware_status": self._action_hardware_status,
            "tools_env_check": self._action_env_check,
            "tools_repair_paths": self._action_repair_paths,
            "tools_autosave_now": lambda: (self.project_manager.autosave(), self.bottom_widget.append_console("Manual autosave snapshot written.")),
            "tools_release_mem": lambda: (self.memory_manager.release_memory(), self.bottom_widget.append_console("Memory cleanup completed.")),
            "help_about": self._action_about,
            "help_limitations": self._action_limitations,
        }
        fn = handlers.get(action_id)
        if fn:
            fn()
        else:
            self.bottom_widget.append_console(f"[Warning] Unhandled action: {action_id}")

    # ---- PROJECT ACTIONS ----
    def _action_new_project(self) -> None:
        name, ok = QInputDialog.getText(self, "New Project", "Project Name:", text="Solar Site Inspection")
        if ok and name.strip():
            self.project_manager.new_project(name.strip())
            self._panels.clear()
            self._detections.clear()
            self._active_dataset = None
            self.setWindowTitle(f"{self.config.app_name} – {name.strip()}")
            self._refresh_all_views()

    def _action_open_project(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open SolarVision Project", "", "SolarVision Project (*.svai)")
        if path:
            self._open_project_path(path)

    def _open_project_path(self, path: str) -> None:
        try:
            res = self.project_manager.open_project(path)
            self.setWindowTitle(f"{self.config.app_name} – {res['project_name']}")
            self.bottom_widget.append_console(f"Opened project: {path} ({res['layer_count']} layers)")
            if res["missing_layers"]:
                QMessageBox.warning(
                    self,
                    "Missing Layer Sources",
                    "Some layers could not be found:\n" + "\n".join(res["missing_layers"]) + "\nUse Tools -> Repair Missing Paths.",
                )
            self._refresh_all_views()
        except Exception as exc:
            QMessageBox.critical(self, "Open Project Failed", str(exc))

    def _action_save_project(self) -> None:
        if self.project_manager.project_path is None:
            self._action_save_project_as()
            return
        self.project_manager.panels = [p.to_dict() for p in self._panels]
        self.project_manager.detections = [d.to_dict() for d in self._detections]
        saved = self.project_manager.save_project()
        self.bottom_widget.append_console(f"Saved project to {saved}")

    def _action_save_project_as(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save Project As", "", "SolarVision Project (*.svai)")
        if path:
            self.project_manager.panels = [p.to_dict() for p in self._panels]
            self.project_manager.detections = [d.to_dict() for d in self._detections]
            saved = self.project_manager.save_project(path)
            self.bottom_widget.append_console(f"Saved project to {saved}")
            self._refresh_all_views()

    def _action_project_properties(self) -> None:
        QMessageBox.information(
            self,
            "Project Properties",
            json.dumps(
                {
                    "project_name": self.project_manager.project_name,
                    "project_path": str(self.project_manager.project_path or "Unsaved"),
                    "crs_epsg": self.project_manager.crs_epsg or "Not set",
                    "layers": len(self.layer_manager.list_layers()),
                    "panels": len(self._panels),
                    "detections": len(self._detections),
                },
                indent=2,
            ),
        )

    def _action_project_history(self) -> None:
        hist = self.project_manager.get_processing_history()
        dlg = AttributeTableDialog("Processing History", hist or [{"info": "No saved processing history yet."}], self)
        dlg.exec_()

    # ---- DATA LOADING & RENDERING ----
    def _action_add_raster(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Import Raster", "", "Rasters (*.tif *.tiff *.jpg *.jpeg *.png);;All Files (*)"
        )
        if path:
            self._load_raster(path)

    def _load_raster(self, path: str) -> None:
        try:
            ds = RasterDataset(path)
            meta = ds.metadata
            self._active_dataset = ds
            self.layer_manager.add_layer(
                name=Path(path).name,
                layer_type="raster",
                source_path=path,
                crs_wkt=meta.crs_info.wkt,
                epsg_code=meta.crs_info.epsg_code,
                metadata={"width": meta.width, "height": meta.height, "bands": meta.band_count, "dtype": meta.dtype},
                project_dir=self.project_manager.project_path.parent if self.project_manager.project_path else None,
            )
            self.crs_lbl.setText(f"CRS: {meta.crs_info.epsg_code or meta.crs_info.name}")
            self.res_lbl.setText(f"Resolution: {meta.pixel_resolution[0]:.4f} x {meta.pixel_resolution[1]:.4f}")
            self._render_active_raster()
            self.right_widget.show_properties(
                {
                    "File": Path(path).name,
                    "Dimensions": f"{meta.width} x {meta.height}",
                    "Bands": meta.band_count,
                    "DType": meta.dtype,
                    "CRS": meta.crs_info.epsg_code or meta.crs_info.name,
                    "Georeferenced": meta.crs_info.is_georeferenced,
                    "Pixel Resolution": meta.pixel_resolution,
                    "Radiometry": RadiometryEngine.detect_profile(ds).mode,
                }
            )
            self.bottom_widget.append_console(f"Loaded raster: {path}")
        except Exception as exc:
            QMessageBox.critical(self, "Raster Import Error", str(exc))

    def _render_active_raster(self) -> None:
        if self._active_dataset is None:
            return
        ds = self._active_dataset
        arr = ds.read_overview(max_dim=2048)
        if arr.shape[0] == 1:
            rgb = apply_thermal_colormap(arr[0], colormap=self._current_colormap, nodata=ds.metadata.nodata)
        else:
            rgb = np.transpose(arr[:3], (1, 2, 0))
            if rgb.dtype != np.uint8:
                rgb = apply_thermal_colormap(arr[0], colormap=self._current_colormap)
        self.map_canvas.display_raster_rgb(rgb, geotransform=ds.metadata.geotransform, crs_info=ds.metadata.crs_info)
        if self._panels:
            self.map_canvas.display_panels_and_detections(self._panels, self._detections)

    def _action_add_vector(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Import Vector", "", "Vectors (*.shp *.geojson *.gpkg *.kml *.csv);;All Files (*)"
        )
        if not path:
            return
        try:
            gdf = VectorIO.load_vector(path)
            meta = VectorIO.inspect_metadata(gdf)
            self.layer_manager.add_layer(
                name=Path(path).name,
                layer_type="vector",
                source_path=path,
                crs_wkt=meta["crs"].wkt,
                epsg_code=meta["crs"].epsg_code,
                metadata={"feature_count": meta["feature_count"], "geometry_types": meta["geometry_types"]},
            )
            self.bottom_widget.append_console(f"Loaded vector: {path} ({meta['feature_count']} features)")
        except Exception as exc:
            QMessageBox.critical(self, "Vector Import Error", str(exc))

    def _open_file_from_browser(self, fpath: str) -> None:
        ext = Path(fpath).suffix.lower()
        if ext == ".svai":
            self._open_project_path(fpath)
        elif ext in {".tif", ".tiff", ".jpg", ".jpeg", ".png"}:
            self._load_raster(fpath)
        elif ext in {".shp", ".geojson", ".gpkg", ".kml", ".csv"}:
            try:
                gdf = VectorIO.load_vector(fpath)
                self.layer_manager.add_layer(Path(fpath).name, "vector", fpath, metadata={"feature_count": len(gdf)})
            except Exception as exc:
                QMessageBox.critical(self, "Open Error", str(exc))

    # ---- RASTER, VECTOR, THERMAL & AI ACTIONS ----
    def _on_colormap_changed(self, cmap: str) -> None:
        self._current_colormap = cmap
        self._render_active_raster()

    def _on_layer_selected(self, layer_id: str) -> None:
        self.layer_manager.set_active_layer(layer_id)
        lyr = self.layer_manager.get_layer(layer_id)
        if lyr:
            self.right_widget.show_properties(lyr.to_dict())

    def _on_layer_move(self, layer_id: str, delta: int) -> None:
        lyr = self.layer_manager.get_layer(layer_id)
        if lyr:
            self.layer_manager.move_layer(layer_id, lyr.z_order + delta)

    def _on_pixel_identified(self, col: int, row: int) -> None:
        if self._active_dataset is None:
            return
        try:
            info = self._active_dataset.inspect_pixel(col, row)
            prof = RadiometryEngine.detect_profile(self._active_dataset)
            info["radiometric_mode"] = prof.mode
            info["unit"] = prof.unit
            self.right_widget.show_attributes(info)
            self.bottom_widget.append_console(f"Identify ({col},{row}): {info}")
        except IndexError:
            pass

    def _on_panel_clicked_on_map(self, panel_no: str) -> None:
        det = next((d for d in self._detections if d.panel_no == panel_no), None)
        if det:
            self.right_widget.show_attributes(det.to_dict())
            self.inspection_workspace.select_panel(panel_no)
            self.workspace_tabs.setCurrentWidget(self.inspection_workspace)

    def _on_detection_corrected(self, det_id: str, new_fault: str, status: str, notes: str) -> None:
        SolarInspectionService.apply_manual_correction(
            self._detections, det_id, new_fault_type=new_fault, verified_status=status, notes=notes
        )
        self.inspection_workspace.set_detections(self._detections)
        self.map_canvas.display_panels_and_detections(self._panels, self._detections)
        self.project_manager.is_dirty = True
        self.bottom_widget.append_console(f"Updated detection {det_id} -> {new_fault} ({status})")

    def _run_full_inspection(self, params: Dict[str, Any]) -> None:
        if self._active_dataset is None:
            QMessageBox.information(self, "No Raster Loaded", "Import a thermal orthomosaic or image first.")
            return
        ds = self._active_dataset
        conv = NamingConvention(row_prefixes=params.get("row_prefixes", ["U", "D"]))

        def _worker(ctx) -> InspectionResult:
            return SolarInspectionService.run_inspection(
                ds,
                convention=conv,
                z_threshold=float(params.get("z_threshold", 3.2)),
                min_panel_area_px=float(params.get("min_panel_area_px", 400.0)),
                progress_cb=ctx.report_progress,
            )

        def _done(res: InspectionResult) -> None:
            self._panels = res.panels
            self._detections = res.detections
            self._last_summary = res.summary
            self.project_manager.is_dirty = True
            self.project_manager.record_processing("solar_inspection", params, res.summary)
            self.map_canvas.display_panels_and_detections(self._panels, self._detections)
            orig_arr = ds.read_window(0, 0, ds.metadata.width, ds.metadata.height)
            orig_rgb = (
                apply_thermal_colormap(orig_arr[0], colormap=self._current_colormap)
                if orig_arr.shape[0] == 1
                else np.transpose(orig_arr[:3], (1, 2, 0)).astype(np.uint8)
            )
            ai_rgb = GISExporter.render_annotated_rgb(ds, self._panels, self._detections, colormap=self._current_colormap)
            self.inspection_workspace.set_comparison_images(orig_rgb, ai_rgb)
            self.inspection_workspace.set_detections(self._detections)
            self._refresh_all_views()
            self.bottom_widget.append_console(f"Inspection Summary: {json.dumps(res.summary)}")

        self.task_manager.submit("Solar AI Inspection", _worker, on_complete=_done)

    def _open_toolbox_tool(self, tool_id: str) -> None:
        tool = self.toolbox.get_tool(tool_id)
        if tool is None:
            self.bottom_widget.append_console(f"Unknown toolbox tool: {tool_id}")
            return
        dlg = ToolboxParameterDialog(tool, self)
        if dlg.exec_() != dlg.Accepted:
            return
        params = dlg.get_parameters()
        self.task_manager.submit(
            f"Toolbox: {tool.name}",
            lambda ctx: self.toolbox.run_tool(tool_id, params, progress_cb=ctx.report_progress),
            on_complete=lambda res: self.bottom_widget.append_console(
                f"{tool.name} -> success={res.success}, outputs={res.outputs}, error={res.error}"
            ),
        )

    def _action_raster_stats(self) -> None:
        if self._active_dataset is None:
            return
        stats = RasterOps.compute_statistics(self._active_dataset)
        self.right_widget.show_attributes(stats)
        self.bottom_widget.append_console(f"Raster Stats: {stats}")

    def _action_raster_histogram(self) -> None:
        if self._active_dataset is None:
            return
        counts, edges = RasterOps.compute_histogram(self._active_dataset, bins=16)
        self.bottom_widget.append_console(f"Histogram bins={len(counts)}, peak_count={int(counts.max())}, range=[{edges[0]:.2f}, {edges[-1]:.2f}]")

    def _action_attribute_table(self) -> None:
        rows = [d.to_dict() for d in self._detections] if self._detections else [{"info": "No detections yet."}]
        AttributeTableDialog("Solar Detections", rows, self).exec_()

    def _action_create_empty_vector(self, geom_type: str) -> None:
        path, _ = QFileDialog.getSaveFileName(self, f"Create {geom_type.title()} Layer", "", "GeoPackage (*.gpkg);;GeoJSON (*.geojson)")
        if not path:
            return
        if geom_type == "polygon":
            gdf = VectorIO.create_polygon_layer([{"name": "sample_area"}], [[(0, 0), (10, 0), (10, 10), (0, 10)]])
        else:
            gdf = VectorIO.create_point_layer([{"name": "sample_point"}], [(0, 0)])
        VectorIO.save_vector(gdf, path)
        self.layer_manager.add_layer(Path(path).name, "vector", path)

    def _action_calc_vector_geom(self) -> None:
        lyr = self.layer_manager.get_active_layer()
        if not lyr or lyr.layer_type != "vector":
            QMessageBox.information(self, "Select Vector Layer", "Select a vector layer in the Layers panel first.")
            return
        from vector.vector_ops import VectorOps

        gdf = VectorOps.calculate_geometry_metrics(VectorIO.load_vector(lyr.source_path))
        rows = gdf.drop(columns=["geometry"]).to_dict(orient="records")
        AttributeTableDialog(f"{lyr.name} (Area/Length)", rows, self).exec_()

    def _action_thermal_clahe(self) -> None:
        if self._active_dataset is None:
            return
        prof = RadiometryEngine.detect_profile(self._active_dataset)
        arr = self._active_dataset.read_overview(max_dim=1536)
        sig = RadiometryEngine.extract_thermal_signal(arr, prof)
        enh = ThermalAnalyzer.enhance_contrast_clahe(sig)
        rgb = apply_thermal_colormap(enh, colormap=self._current_colormap)
        self.map_canvas.display_raster_rgb(rgb, self._active_dataset.metadata.geotransform, self._active_dataset.metadata.crs_info)

    def _action_thermal_anomalies(self) -> None:
        if self._active_dataset is None:
            return
        prof = RadiometryEngine.detect_profile(self._active_dataset)
        arr = self._active_dataset.read_window(0, 0, self._active_dataset.metadata.width, self._active_dataset.metadata.height)
        sig = RadiometryEngine.extract_thermal_signal(arr, prof)
        anoms = ThermalAnalyzer.detect_abnormal_regions(sig, prof)
        self.bottom_widget.append_console(f"Detected {len(anoms)} abnormal thermal regions ({prof.mode}).")

    def _action_thermal_compare(self) -> None:
        if self._active_dataset is None:
            QMessageBox.information(self, "Load Base Raster", "Load the first thermal raster before comparing.")
            return
        other, _ = QFileDialog.getOpenFileName(self, "Select Second Thermal Image to Compare")
        if not other:
            return
        ds2 = RasterDataset(other)
        prof = RadiometryEngine.detect_profile(self._active_dataset)
        sig1 = RadiometryEngine.extract_thermal_signal(self._active_dataset.read_overview(1024), prof)
        sig2 = RadiometryEngine.extract_thermal_signal(ds2.read_overview(1024), prof)
        cmp_res = ThermalAnalyzer.compare_thermal_images(sig1, sig2, prof)
        cmp_res.pop("diff_array", None)
        self.right_widget.show_attributes(cmp_res)
        self.bottom_widget.append_console(f"Thermal comparison: {cmp_res}")

    def _action_crs_inspect(self) -> None:
        if self._active_dataset is None:
            return
        meta = self._active_dataset.metadata
        self.right_widget.show_attributes(
            {
                "Is Georeferenced": meta.crs_info.is_georeferenced,
                "EPSG": meta.crs_info.epsg_code or "None",
                "CRS Name": meta.crs_info.name,
                "Units": meta.crs_info.axis_units,
                "GeoTransform": meta.geotransform.to_tuple() if meta.geotransform else "None (Pixel Space)",
            }
        )

    def _action_auto_number_panels(self) -> None:
        if not self._panels:
            return
        prefixes = self.right_widget.get_ai_params()["row_prefixes"]
        PanelNumberingEngine.auto_number_panels(self._panels, NamingConvention(row_prefixes=prefixes))
        self.map_canvas.display_panels_and_detections(self._panels, self._detections)
        self.bottom_widget.append_console(f"Re-numbered {len(self._panels)} panels using prefixes {prefixes}")

    def _action_check_duplicates(self) -> None:
        dups = PanelNumberingEngine.find_duplicates(self._panels)
        msg = "No duplicate panel IDs found." if not dups else f"Duplicate Panel IDs: {dups}"
        QMessageBox.information(self, "Duplicate Panel ID Check", msg)

    def _action_export_yolo_dataset(self) -> None:
        if self._active_dataset is None or not self._detections:
            QMessageBox.information(self, "Nothing to Export", "Run inspection and verify/correct detections first.")
            return
        folder = QFileDialog.getExistingDirectory(self, "Select YOLO Dataset Output Folder")
        if not folder:
            return
        dm = DatasetManager(folder)
        arr = self._active_dataset.read_window(0, 0, self._active_dataset.metadata.width, self._active_dataset.metadata.height)
        rgb = apply_thermal_colormap(arr[0]) if arr.shape[0] == 1 else np.transpose(arr[:3], (1, 2, 0)).astype(np.uint8)
        img_p, lbl_p = dm.export_corrected_detections(Path(self._active_dataset.path).stem, rgb, self._detections)
        self.bottom_widget.append_console(f"Exported corrected YOLO annotations: {img_p}, {lbl_p}")

    def _action_train_model_info(self) -> None:
        QMessageBox.information(
            self,
            "Train YOLO Segmentation Model",
            "Use ai.training.trainer.SolarModelTrainer with a verified data.yaml exported via 'Export YOLO Dataset'.\n"
            "Default GTX 1650 safe settings: imgsz=640, batch=4, yolov8n-seg.pt.\n"
            "Untrained weights are strictly blocked from production inference by ModelRegistry.",
        )

    def _action_show_model_registry(self) -> None:
        models = [m.__dict__ for m in self.model_registry.list_models()]
        AttributeTableDialog("AI Model Registry", models or [{"status": "No trained YOLO models registered yet."}], self).exec_()

    # ---- EXPORTS & REPORTS ----
    def _action_export_gis(self) -> None:
        if not self._detections:
            QMessageBox.information(self, "No Detections", "Run Solar AI Inspection before exporting.")
            return
        dlg = ExportDialog(self)
        if dlg.exec_() != dlg.Accepted:
            return
        fmt, path = dlg.get_selection()
        if not path:
            return
        crs_wkt = self._active_dataset.metadata.crs_info.wkt if self._active_dataset else None
        if "Annotated" in fmt and self._active_dataset is not None:
            out = GISExporter.export_annotated_raster(self._active_dataset, self._panels, self._detections, path, self._current_colormap)
        else:
            out = GISExporter.export_vector_format(self._detections, path, crs_wkt=crs_wkt)
        self.bottom_widget.append_console(f"Exported GIS output to {out}")

    def _action_export_pdf(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save PDF Inspection Report", "", "PDF Report (*.pdf)")
        if path:
            out = PDFReportGenerator.generate(
                path, self.project_manager.project_name, self._active_dataset, self._panels, self._detections, self._last_summary
            )
            self.bottom_widget.append_console(f"Generated PDF report: {out}")

    def _action_export_excel(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save Excel Inspection Report", "", "Excel Workbook (*.xlsx)")
        if path:
            out = ExcelReportGenerator.generate(
                path, self.project_manager.project_name, self._panels, self._detections, self._last_summary
            )
            self.bottom_widget.append_console(f"Generated Excel report: {out}")

    # ---- VIEW / PROCESSING / TOOLS / HELP ----
    def _action_new_map_tab(self) -> None:
        idx = self.workspace_tabs.count()
        self.workspace_tabs.addTab(GISMapCanvas(), f"Map View {idx}")
        self.workspace_tabs.setCurrentIndex(idx)

    def _action_restore_layout(self) -> None:
        self.left_dock.show()
        self.right_dock.show()
        self.bottom_dock.show()
        self.addDockWidget(Qt.LeftDockWidgetArea, self.left_dock)
        self.addDockWidget(Qt.RightDockWidgetArea, self.right_dock)
        self.addDockWidget(Qt.BottomDockWidgetArea, self.bottom_dock)

    def _action_cancel_all_tasks(self) -> None:
        for t in self.task_manager.list_tasks():
            if t.status.value in {"QUEUED", "RUNNING"}:
                self.task_manager.cancel(t.task_id)

    def _action_hardware_status(self) -> None:
        status = self.memory_manager.get_status_dict()
        QMessageBox.information(self, "Hardware & Tile Budget", json.dumps(status, indent=2))

    def _action_env_check(self) -> None:
        env = inspect_runtime()
        QMessageBox.information(self, "Runtime Environment", json.dumps(env.versions, indent=2))

    def _action_repair_paths(self) -> None:
        missing = self.layer_manager.missing_layers()
        if not missing:
            QMessageBox.information(self, "Path Integrity", "All loaded layer source files exist.")
            return
        for lyr in missing:
            new_p, _ = QFileDialog.getOpenFileName(self, f"Locate Missing Layer: {lyr.name}")
            if new_p:
                self.layer_manager.repair_layer_source(lyr.layer_id, new_p)

    def _action_about(self) -> None:
        QMessageBox.about(
            self,
            f"About {self.config.app_name}",
            f"<b>{self.config.app_name}</b> v{self.config.version}<br>"
            f"{self.config.app_subtitle}<br><br>"
            "License: GNU General Public License v3.0 (GPL-3.0)<br>"
            "Architecture: PyQt5 + PyQGIS + GDAL/Rasterio + PyTorch/YOLO + SQLite (.svai)",
        )

    def _action_limitations(self) -> None:
        QMessageBox.information(
            self,
            "Scientific & Engineering Safeguards",
            "1. Non-radiometric JPG/RGB thermal images are analyzed as relative intensity estimates, never measured °C.\n"
            "2. Non-georeferenced images remain strictly in pixel space; GPS coordinates are never fabricated.\n"
            "3. Untrained YOLO weights are blocked from production inference until trained and registered.",
        )

    def closeEvent(self, event) -> None:
        self.task_manager.shutdown(wait=False)
        super().closeEvent(event)
