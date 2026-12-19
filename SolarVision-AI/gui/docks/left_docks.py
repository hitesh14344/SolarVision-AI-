"""Left dock panels: Project Explorer, Layer Manager, File Browser, Processing Toolbox, Favorites, Recent Projects."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QDirModel,
    QFileSystemModel,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QTabWidget,
    QTreeView,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from core.layer_manager import LayerItem
from gis.toolbox import ProcessingToolbox


class LeftDockContainer(QTabWidget):
    """Unified Left Dock housing Project Explorer, Layer Manager, File Browser, Toolbox, Favorites, Recent Projects."""

    layer_selected = pyqtSignal(str)
    layer_visibility_toggled = pyqtSignal(str, bool)
    layer_remove_requested = pyqtSignal(str)
    layer_move_requested = pyqtSignal(str, int)
    tool_activated = pyqtSignal(str)
    file_activated = pyqtSignal(str)
    recent_project_activated = pyqtSignal(str)

    def __init__(self, toolbox: ProcessingToolbox, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.toolbox = toolbox
        self.setMinimumWidth(260)

        self.layer_list = QListWidget()
        self.layer_list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.layer_list.customContextMenuRequested.connect(self._show_layer_context_menu)
        self.layer_list.itemChanged.connect(self._on_layer_item_changed)
        self.layer_list.currentItemChanged.connect(self._on_layer_selection_changed)

        self.project_tree = QTreeWidget()
        self.project_tree.setHeaderLabels(["Project Item", "Details"])

        self.fs_model = QFileSystemModel()
        self.fs_model.setRootPath(str(Path.home()))
        self.file_tree = QTreeView()
        self.file_tree.setModel(self.fs_model)
        self.file_tree.setRootIndex(self.fs_model.index(str(Path.home())))
        for col in (1, 2, 3):
            self.file_tree.hideColumn(col)
        self.file_tree.doubleClicked.connect(self._on_file_double_clicked)

        self.toolbox_tree = QTreeWidget()
        self.toolbox_tree.setHeaderLabels(["Processing Toolbox"])
        self._populate_toolbox()
        self.toolbox_tree.itemDoubleClicked.connect(self._on_tool_double_clicked)

        self.favorites_list = QListWidget()
        self.favorites_list.addItems(["Home Directory", "Desktop", "Documents"])
        self.favorites_list.itemDoubleClicked.connect(self._on_favorite_clicked)

        self.recent_list = QListWidget()
        self.recent_list.itemDoubleClicked.connect(
            lambda item: self.recent_project_activated.emit(item.text())
        )

        self.addTab(self.layer_list, "Layers")
        self.addTab(self.project_tree, "Project")
        self.addTab(self.toolbox_tree, "Toolbox")
        self.addTab(self.file_tree, "Browser")
        self.addTab(self.favorites_list, "Favorites")
        self.addTab(self.recent_list, "Recent")

        self._syncing_layers = False

    def _populate_toolbox(self) -> None:
        self.toolbox_tree.clear()
        grouped = self.toolbox.list_by_category()
        for cat, tools in grouped.items():
            cat_item = QTreeWidgetItem([cat])
            for t in tools:
                child = QTreeWidgetItem([t.name])
                child.setData(0, Qt.UserRole, t.tool_id)
                child.setToolTip(0, t.description)
                cat_item.addChild(child)
            self.toolbox_tree.addTopLevelItem(cat_item)
        self.toolbox_tree.expandAll()

    def refresh_layers(self, layers: List[LayerItem]) -> None:
        self._syncing_layers = True
        self.layer_list.clear()
        for lyr in reversed(layers):
            label = f"[{lyr.layer_type.upper()}] {lyr.name}"
            if lyr.source_missing:
                label += " (MISSING)"
            item = QListWidgetItem(label)
            item.setData(Qt.UserRole, lyr.layer_id)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if lyr.visible else Qt.Unchecked)
            self.layer_list.addItem(item)
        self._syncing_layers = False

    def refresh_project_explorer(
        self, project_name: str, layer_count: int, panel_count: int, detection_count: int
    ) -> None:
        self.project_tree.clear()
        root = QTreeWidgetItem([project_name, ".svai"])
        root.addChild(QTreeWidgetItem(["Layers", str(layer_count)]))
        root.addChild(QTreeWidgetItem(["Detected Panels", str(panel_count)]))
        root.addChild(QTreeWidgetItem(["Fault Detections", str(detection_count)]))
        self.project_tree.addTopLevelItem(root)
        self.project_tree.expandAll()

    def refresh_recent_projects(self, paths: List[str]) -> None:
        self.recent_list.clear()
        for p in paths:
            self.recent_list.addItem(p)

    def _on_layer_item_changed(self, item: QListWidgetItem) -> None:
        if self._syncing_layers:
            return
        lid = item.data(Qt.UserRole)
        if lid:
            self.layer_visibility_toggled.emit(lid, item.checkState() == Qt.Checked)

    def _on_layer_selection_changed(self, current: QListWidgetItem | None, _prev: QListWidgetItem | None) -> None:
        if current is not None:
            lid = current.data(Qt.UserRole)
            if lid:
                self.layer_selected.emit(lid)

    def _show_layer_context_menu(self, pos) -> None:
        item = self.layer_list.itemAt(pos)
        if item is None:
            return
        lid = item.data(Qt.UserRole)
        menu = QMenu(self)
        act_up = menu.addAction("Move Up")
        act_down = menu.addAction("Move Down")
        act_remove = menu.addAction("Remove Layer")
        chosen = menu.exec_(self.layer_list.mapToGlobal(pos))
        if chosen == act_remove:
            self.layer_remove_requested.emit(lid)
        elif chosen == act_up:
            self.layer_move_requested.emit(lid, 1)
        elif chosen == act_down:
            self.layer_move_requested.emit(lid, -1)

    def _on_tool_double_clicked(self, item: QTreeWidgetItem, _col: int) -> None:
        tid = item.data(0, Qt.UserRole)
        if tid:
            self.tool_activated.emit(tid)

    def _on_file_double_clicked(self, index) -> None:
        fpath = self.fs_model.filePath(index)
        if Path(fpath).is_file():
            self.file_activated.emit(fpath)

    def _on_favorite_clicked(self, item: QListWidgetItem) -> None:
        mapping: Dict[str, Path] = {
            "Home Directory": Path.home(),
            "Desktop": Path.home() / "Desktop",
            "Documents": Path.home() / "Documents",
        }
        target = mapping.get(item.text(), Path.home())
        if target.exists():
            self.file_tree.setRootIndex(self.fs_model.index(str(target)))
            self.setCurrentWidget(self.file_tree)
