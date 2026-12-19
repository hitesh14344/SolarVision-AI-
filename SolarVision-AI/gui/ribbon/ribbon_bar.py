"""ArcGIS Pro / Agisoft-style 10-tab professional Ribbon interface."""

from __future__ import annotations

from typing import Dict, List, Tuple

from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

# (action_id, label, tooltip) grouped into Ribbon groups for all 10 required tabs
RIBBON_SPEC: List[Tuple[str, List[Tuple[str, List[Tuple[str, str, str]]]]]] = [
    (
        "Project",
        [
            (
                "Project",
                [
                    ("project_new", "New Project", "Create a new .svai SolarVision project"),
                    ("project_open", "Open Project", "Open an existing .svai project"),
                    ("project_save", "Save", "Save current project"),
                    ("project_save_as", "Save As", "Save current project to a new .svai file"),
                    ("project_properties", "Properties", "Inspect and edit project metadata and CRS"),
                    ("project_history", "History", "View processing history stored in project"),
                ],
            ),
            (
                "Export",
                [
                    ("export_gis", "GIS Export", "Export detections to SHP, GeoJSON, GPKG, CSV, GeoTIFF"),
                    ("export_pdf", "PDF Report", "Generate professional PDF solar inspection report"),
                    ("export_excel", "Excel Report", "Generate multi-sheet Excel inspection workbook"),
                ],
            ),
        ],
    ),
    (
        "Home",
        [
            (
                "Add Data",
                [
                    ("add_raster", "Add Raster", "Import GeoTIFF, TIFF, or thermal/RGB JPG raster"),
                    ("add_vector", "Add Vector", "Import SHP, GeoJSON, GPKG, KML, or CSV vector layer"),
                ],
            ),
            (
                "Navigate",
                [
                    ("map_pan", "Pan", "Pan map canvas"),
                    ("map_zoom_in", "Zoom In", "Zoom in on map canvas"),
                    ("map_zoom_out", "Zoom Out", "Zoom out on map canvas"),
                    ("map_full_extent", "Full Extent", "Zoom to full layer extent"),
                    ("map_prev_extent", "Prev Extent", "Return to previous map extent"),
                    ("map_next_extent", "Next Extent", "Advance to next map extent"),
                ],
            ),
            (
                "Inspect",
                [
                    ("map_select", "Select", "Select features or solar panels"),
                    ("map_identify", "Identify", "Inspect pixel value, temperature, and attributes"),
                    ("map_measure_dist", "Measure Dist", "Measure geodesic/planar distance"),
                    ("map_measure_area", "Measure Area", "Measure polygon area"),
                ],
            ),
        ],
    ),
    (
        "View",
        [
            (
                "Workspaces",
                [
                    ("view_map_tab", "Map Canvas", "Switch to GIS Map Canvas tab"),
                    ("view_inspection_tab", "AI Inspection", "Switch to Solar AI Inspection Workspace"),
                    ("view_new_map_tab", "New Map Tab", "Open an additional map workspace tab"),
                ],
            ),
            (
                "Panels",
                [
                    ("toggle_left_dock", "Left Dock", "Show or hide Project/Layer/Toolbox dock"),
                    ("toggle_right_dock", "Right Dock", "Show or hide Properties/Inspector dock"),
                    ("toggle_bottom_dock", "Bottom Dock", "Show or hide Console/Logs/Task dock"),
                    ("restore_layout", "Restore Layout", "Restore default dock layout"),
                ],
            ),
        ],
    ),
    (
        "Raster",
        [
            (
                "Visualization",
                [
                    ("raster_colormap_ironbow", "Ironbow", "Render thermal band with Ironbow colormap"),
                    ("raster_colormap_inferno", "Inferno", "Render thermal band with Inferno colormap"),
                    ("raster_colormap_whitehot", "White-Hot", "Render thermal band in White-Hot grayscale"),
                    ("raster_histogram", "Histogram", "Compute and display raster band histogram"),
                    ("raster_stats", "Statistics", "Compute tiled raster band statistics"),
                ],
            ),
            (
                "Processing",
                [
                    ("tool_raster_calculator", "Calculator", "Open Raster Calculator"),
                    ("tool_raster_clip", "Clip Raster", "Clip raster to bounds"),
                    ("tool_raster_reclassify", "Reclassify", "Reclassify raster ranges"),
                    ("tool_raster_mask", "Mask", "Mask raster by threshold"),
                    ("tool_raster_resample", "Resample", "Resample raster to a new output file"),
                ],
            ),
        ],
    ),
    (
        "Vector",
        [
            (
                "Create & Edit",
                [
                    ("vector_attr_table", "Attribute Table", "Open feature attribute table"),
                    ("vector_create_polygon", "New Polygon", "Create polygon vector layer"),
                    ("vector_create_point", "New Point", "Create point vector layer"),
                    ("vector_calc_geom", "Area/Length", "Calculate geometry area and length"),
                ],
            ),
            (
                "Geoprocessing",
                [
                    ("tool_vector_buffer", "Buffer", "Buffer vector features"),
                    ("tool_vector_clip", "Clip", "Clip vector by mask polygon"),
                    ("tool_vector_intersect", "Intersect", "Intersect two vector layers"),
                    ("tool_vector_dissolve", "Dissolve", "Dissolve vector geometries"),
                    ("tool_vector_merge", "Merge", "Merge multiple vector layers"),
                    ("tool_vector_reproject", "Reproject", "Reproject vector layer to target CRS"),
                ],
            ),
        ],
    ),
    (
        "Analysis",
        [
            (
                "Thermal Analysis",
                [
                    ("thermal_clahe", "Contrast CLAHE", "Enhance thermal contrast"),
                    ("thermal_anomalies", "Detect Anomalies", "Run local-contrast thermal anomaly detection"),
                    ("thermal_compare", "Compare Thermal", "Compare two thermal images"),
                    ("tool_solar_batch_inspection", "Batch Thermal", "Batch-analyze folder of thermal images"),
                ],
            ),
            (
                "Spatial",
                [
                    ("tool_vector_polygonize", "Polygonize", "Convert thresholded raster to polygons"),
                    ("crs_inspect", "CRS Inspector", "Inspect active layer CRS and GeoTransform"),
                ],
            ),
        ],
    ),
    (
        "AI Detection",
        [
            (
                "Solar AI Pipeline",
                [
                    ("ai_run_inspection", "Run Full Inspection", "Detect panels, number IDs, and classify thermal faults"),
                    ("ai_number_panels", "Auto-Number (U/D)", "Assign U1..U20 / D1..D20 or custom panel IDs"),
                    ("ai_check_duplicates", "Check Duplicates", "Detect duplicate solar panel IDs"),
                ],
            ),
            (
                "Training & Evaluation",
                [
                    ("ai_export_dataset", "Export YOLO Dataset", "Save verified/corrected annotations for training"),
                    ("ai_train_model", "Train YOLO Model", "Configure and train YOLO-seg model"),
                    ("ai_model_registry", "Model Registry", "View trained/untrained model versions and metrics"),
                ],
            ),
        ],
    ),
    (
        "Processing",
        [
            (
                "Execution",
                [
                    ("proc_open_toolbox", "Open Toolbox", "Focus Processing Toolbox panel"),
                    ("proc_show_tasks", "Task Manager", "Focus background Task Manager"),
                    ("proc_cancel_all", "Cancel Active", "Cancel running background tasks"),
                    ("proc_hardware_status", "GPU / RAM Status", "Inspect GPU VRAM, RAM, and tile budget"),
                ],
            ),
        ],
    ),
    (
        "Tools",
        [
            (
                "Utilities",
                [
                    ("tools_env_check", "Check Environment", "Verify QGIS, PyQt5, GDAL, PROJ, and PyTorch versions"),
                    ("tools_repair_paths", "Repair Missing Paths", "Relink missing raster/vector layer sources"),
                    ("tools_autosave_now", "Autosave Snapshot", "Write immediate recovery snapshot"),
                    ("tools_release_mem", "Free Memory", "Run garbage collection and clear CUDA cache"),
                ],
            ),
        ],
    ),
    (
        "Help",
        [
            (
                "Documentation",
                [
                    ("help_about", "About SolarVision AI", "Version, license (GPL-3.0), and architecture info"),
                    ("help_limitations", "Known Limitations", "View radiometry, CRS, and AI governance policies"),
                ],
            ),
        ],
    ),
]


class RibbonBar(QTabWidget):
    """10-tab desktop GIS ribbon emitting action_triggered(action_id)."""

    action_triggered = pyqtSignal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(108)
        self.buttons: Dict[str, QToolButton] = {}
        self._build_tabs()

    def _build_tabs(self) -> None:
        for tab_name, groups in RIBBON_SPEC:
            tab_widget = QWidget()
            tab_layout = QHBoxLayout(tab_widget)
            tab_layout.setContentsMargins(6, 4, 6, 4)
            tab_layout.setSpacing(8)

            for group_name, actions in groups:
                grp_box = QFrame()
                grp_box.setFrameShape(QFrame.StyledPanel)
                grp_vbox = QVBoxLayout(grp_box)
                grp_vbox.setContentsMargins(6, 3, 6, 2)
                grp_vbox.setSpacing(2)

                btn_row = QHBoxLayout()
                btn_row.setSpacing(4)
                for action_id, label, tooltip in actions:
                    btn = QToolButton()
                    btn.setText(label)
                    btn.setToolTip(tooltip)
                    btn.setMinimumHeight(34)
                    btn.clicked.connect(lambda _checked=False, aid=action_id: self.action_triggered.emit(aid))
                    btn_row.addWidget(btn)
                    self.buttons[action_id] = btn

                grp_vbox.addLayout(btn_row)
                lbl = QLabel(group_name)
                lbl.setStyleSheet("color: #94A3B8; font-size: 7.5pt;")
                grp_vbox.addWidget(lbl)
                tab_layout.addWidget(grp_box)

            tab_layout.addStretch(1)
            self.addTab(tab_widget, tab_name)
