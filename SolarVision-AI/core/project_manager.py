"""Project lifecycle management for native .svai projects with autosave, recovery, and recent history."""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from core.layer_manager import LayerManager
from core.logging_system import get_logger
from database.svai_store import SvaiStore

logger = get_logger("project_manager")


class ProjectManager:
    """Handles New, Open, Save, Save As, Autosave, Recovery, and Recent Projects."""

    def __init__(
        self,
        layer_manager: LayerManager,
        config_dir: Optional[Path] = None,
    ) -> None:
        self.layer_manager = layer_manager
        self.config_dir = Path(config_dir) if config_dir else (Path.home() / ".solarvision_ai")
        self.config_dir.mkdir(parents=True, exist_ok=True)
        self.recent_file = self.config_dir / "recent_projects.json"

        self.project_path: Optional[Path] = None
        self.project_name: str = "Untitled SolarVision Project"
        self.crs_epsg: str = ""
        self.map_extent: Optional[Tuple[float, float, float, float]] = None
        self.metadata: Dict[str, Any] = {}
        self.panels: List[Dict[str, Any]] = []
        self.detections: List[Dict[str, Any]] = []
        self.export_configs: Dict[str, Dict[str, Any]] = {}
        self.is_dirty: bool = False
        self._store: Optional[SvaiStore] = None

    def new_project(
        self,
        name: str,
        save_path: Optional[str | Path] = None,
        crs_epsg: str = "",
        extra_meta: Optional[Dict[str, Any]] = None,
    ) -> Path | None:
        self.layer_manager.clear()
        self.project_name = name.strip() or "Untitled SolarVision Project"
        self.crs_epsg = crs_epsg
        self.map_extent = None
        self.panels = []
        self.detections = []
        self.export_configs = {}
        self.metadata = {
            "project_name": self.project_name,
            "crs_epsg": crs_epsg,
            "created_at": datetime.utcnow().isoformat(),
            **(extra_meta or {}),
        }
        self.is_dirty = True

        if save_path:
            p = Path(save_path)
            if p.suffix.lower() != ".svai":
                p = p.with_suffix(".svai")
            self.project_path = p
            self._store = SvaiStore(p)
            self._store.initialize(self.project_name, crs_epsg=crs_epsg, extra_meta=extra_meta)
            self._add_recent_project(p)
            self.is_dirty = False
            logger.info("Created new project '%s' at %s", self.project_name, p)
            return p

        self.project_path = None
        self._store = None
        logger.info("Created unsaved in-memory project '%s'", self.project_name)
        return None

    def save_project(self, target_path: Optional[str | Path] = None) -> Path:
        if target_path:
            p = Path(target_path)
            if p.suffix.lower() != ".svai":
                p = p.with_suffix(".svai")
            self.project_path = p
            self._store = SvaiStore(p)
            if not p.exists():
                self._store.initialize(self.project_name, crs_epsg=self.crs_epsg)
        elif self.project_path is None:
            raise ValueError("No project path specified. Use save_project(target_path) for Save As.")

        assert self.project_path is not None
        if self._store is None:
            self._store = SvaiStore(self.project_path)
            if not self.project_path.exists():
                self._store.initialize(self.project_name, crs_epsg=self.crs_epsg)

        project_dir = self.project_path.parent
        self._store.set_metadata("project_name", self.project_name)
        self._store.set_metadata("crs_epsg", self.crs_epsg)
        self._store.set_metadata("map_extent", self.map_extent)
        for k, v in self.metadata.items():
            if k not in {"project_name", "crs_epsg", "map_extent"}:
                self._store.set_metadata(k, v)

        self._store.save_layers(self.layer_manager.to_dicts(project_dir=project_dir))
        self._store.save_panels(self.panels)
        self._store.save_detections(self.detections)
        for cfg_name, cfg in self.export_configs.items():
            self._store.save_export_config(cfg_name, cfg)

        self._add_recent_project(self.project_path)
        self.is_dirty = False
        self._remove_recovery_file()
        logger.info("Saved project '%s' to %s", self.project_name, self.project_path)
        return self.project_path

    def open_project(self, path: str | Path) -> Dict[str, Any]:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Project file not found: {p}")

        store = SvaiStore(p)
        meta = store.get_all_metadata()
        self.project_path = p
        self._store = store
        self.project_name = meta.get("project_name", p.stem)
        self.crs_epsg = meta.get("crs_epsg", "")
        raw_ext = meta.get("map_extent", "null")
        try:
            ext = json.loads(raw_ext)
            self.map_extent = tuple(ext) if isinstance(ext, list) and len(ext) == 4 else None
        except Exception:
            self.map_extent = None
        self.metadata = dict(meta)

        layers = store.load_layers()
        self.layer_manager.load_from_dicts(layers, project_dir=p.parent)
        self.panels = store.load_panels()
        self.detections = store.load_detections()
        self.export_configs = store.load_export_configs()
        self.is_dirty = False
        self._add_recent_project(p)

        missing = [l.name for l in self.layer_manager.missing_layers()]
        logger.info(
            "Opened project '%s' (%d layers, %d panels, %d detections, %d missing)",
            self.project_name,
            len(layers),
            len(self.panels),
            len(self.detections),
            len(missing),
        )
        return {
            "project_name": self.project_name,
            "layer_count": len(layers),
            "panel_count": len(self.panels),
            "detection_count": len(self.detections),
            "missing_layers": missing,
        }

    def autosave(self) -> Optional[Path]:
        if self.project_path is None:
            recovery = self.config_dir / "autosave_untitled.svai"
        else:
            recovery = self.project_path.with_suffix(".svai.autosave")

        tmp_store = SvaiStore(recovery)
        tmp_store.initialize(self.project_name, crs_epsg=self.crs_epsg)
        tmp_store.set_metadata("map_extent", self.map_extent)
        proj_dir = self.project_path.parent if self.project_path else self.config_dir
        tmp_store.save_layers(self.layer_manager.to_dicts(project_dir=proj_dir))
        tmp_store.save_panels(self.panels)
        tmp_store.save_detections(self.detections)
        logger.debug("Autosave snapshot written to %s", recovery)
        return recovery

    def check_recovery_snapshot(self, project_path: Optional[Path] = None) -> Optional[Path]:
        candidate = (
            project_path.with_suffix(".svai.autosave")
            if project_path
            else self.config_dir / "autosave_untitled.svai"
        )
        return candidate if candidate.exists() else None

    def recover_from_snapshot(self, snapshot_path: Path, restore_to: Path) -> Dict[str, Any]:
        shutil.copy2(snapshot_path, restore_to)
        res = self.open_project(restore_to)
        try:
            snapshot_path.unlink(missing_ok=True)
        except Exception:
            pass
        return res

    def record_processing(
        self,
        tool_name: str,
        parameters: Dict[str, Any],
        outputs: Dict[str, Any],
        status: str = "SUCCESS",
        duration_sec: float = 0.0,
    ) -> None:
        self.is_dirty = True
        if self._store is not None:
            self._store.append_history(tool_name, parameters, outputs, status, duration_sec)

    def get_processing_history(self) -> List[Dict[str, Any]]:
        if self._store is None:
            return []
        return self._store.load_history()

    def get_recent_projects(self, limit: int = 10) -> List[str]:
        if not self.recent_file.exists():
            return []
        try:
            data = json.loads(self.recent_file.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return [str(p) for p in data[:limit]]
        except Exception:
            pass
        return []

    def _add_recent_project(self, path: Path) -> None:
        p_str = str(path.resolve())
        items = [p for p in self.get_recent_projects(limit=25) if p != p_str]
        items.insert(0, p_str)
        self.recent_file.write_text(json.dumps(items[:15], indent=2), encoding="utf-8")

    def _remove_recovery_file(self) -> None:
        if self.project_path:
            rec = self.project_path.with_suffix(".svai.autosave")
            rec.unlink(missing_ok=True)
