"""Layer registry, ordering, visibility, styling, and missing-source tracking."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from core.logging_system import get_logger

logger = get_logger("layer_manager")


@dataclass
class LayerItem:
    layer_id: str
    name: str
    layer_type: str  # "raster" | "vector" | "detection"
    source_path: str
    relative_path: str = ""
    crs_wkt: str = ""
    epsg_code: str = ""
    visible: bool = True
    opacity: float = 1.0
    z_order: int = 0
    style: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    source_missing: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "layer_id": self.layer_id,
            "name": self.name,
            "layer_type": self.layer_type,
            "source_path": self.source_path,
            "relative_path": self.relative_path,
            "crs_wkt": self.crs_wkt,
            "epsg_code": self.epsg_code,
            "visible": self.visible,
            "opacity": self.opacity,
            "z_order": self.z_order,
            "style": self.style,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LayerItem":
        return cls(
            layer_id=data["layer_id"],
            name=data["name"],
            layer_type=data["layer_type"],
            source_path=data["source_path"],
            relative_path=data.get("relative_path", ""),
            crs_wkt=data.get("crs_wkt", ""),
            epsg_code=data.get("epsg_code", ""),
            visible=bool(data.get("visible", True)),
            opacity=float(data.get("opacity", 1.0)),
            z_order=int(data.get("z_order", 0)),
            style=dict(data.get("style", {})),
            metadata=dict(data.get("metadata", {})),
        )


class LayerManager:
    """Manages ordered GIS raster and vector layers independently of GUI toolkit."""

    def __init__(self) -> None:
        self._layers: List[LayerItem] = []
        self._active_layer_id: Optional[str] = None
        self._listeners: List[Callable[[], None]] = []

    def add_listener(self, cb: Callable[[], None]) -> None:
        if cb not in self._listeners:
            self._listeners.append(cb)

    def _notify(self) -> None:
        for cb in list(self._listeners):
            try:
                cb()
            except Exception as exc:
                logger.warning("Layer listener error: %s", exc)

    def add_layer(
        self,
        name: str,
        layer_type: str,
        source_path: str,
        crs_wkt: str = "",
        epsg_code: str = "",
        style: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        project_dir: Optional[Path] = None,
    ) -> LayerItem:
        src = Path(source_path)
        rel = ""
        if project_dir:
            try:
                rel = str(src.resolve().relative_to(project_dir.resolve()))
            except Exception:
                rel = ""
        item = LayerItem(
            layer_id=str(uuid.uuid4())[:10],
            name=name,
            layer_type=layer_type,
            source_path=str(src),
            relative_path=rel,
            crs_wkt=crs_wkt,
            epsg_code=epsg_code,
            z_order=len(self._layers),
            style=style or {},
            metadata=metadata or {},
            source_missing=not src.exists(),
        )
        self._layers.append(item)
        self._active_layer_id = item.layer_id
        self._reindex()
        self._notify()
        logger.info("Added %s layer '%s' (%s)", layer_type, name, source_path)
        return item

    def remove_layer(self, layer_id: str) -> bool:
        before = len(self._layers)
        self._layers = [l for l in self._layers if l.layer_id != layer_id]
        if len(self._layers) == before:
            return False
        if self._active_layer_id == layer_id:
            self._active_layer_id = self._layers[-1].layer_id if self._layers else None
        self._reindex()
        self._notify()
        return True

    def move_layer(self, layer_id: str, new_index: int) -> bool:
        idx = next((i for i, l in enumerate(self._layers) if l.layer_id == layer_id), -1)
        if idx < 0:
            return False
        new_index = max(0, min(len(self._layers) - 1, new_index))
        item = self._layers.pop(idx)
        self._layers.insert(new_index, item)
        self._reindex()
        self._notify()
        return True

    def set_visibility(self, layer_id: str, visible: bool) -> bool:
        lyr = self.get_layer(layer_id)
        if not lyr:
            return False
        lyr.visible = bool(visible)
        self._notify()
        return True

    def set_opacity(self, layer_id: str, opacity: float) -> bool:
        lyr = self.get_layer(layer_id)
        if not lyr:
            return False
        lyr.opacity = max(0.0, min(1.0, float(opacity)))
        self._notify()
        return True

    def update_style(self, layer_id: str, style_updates: Dict[str, Any]) -> bool:
        lyr = self.get_layer(layer_id)
        if not lyr:
            return False
        lyr.style.update(style_updates)
        self._notify()
        return True

    def repair_layer_source(self, layer_id: str, new_source_path: str) -> bool:
        lyr = self.get_layer(layer_id)
        if not lyr:
            return False
        p = Path(new_source_path)
        lyr.source_path = str(p)
        lyr.source_missing = not p.exists()
        self._notify()
        return not lyr.source_missing

    def get_layer(self, layer_id: str) -> Optional[LayerItem]:
        return next((l for l in self._layers if l.layer_id == layer_id), None)

    def get_active_layer(self) -> Optional[LayerItem]:
        if self._active_layer_id:
            return self.get_layer(self._active_layer_id)
        return self._layers[-1] if self._layers else None

    def set_active_layer(self, layer_id: str) -> None:
        if self.get_layer(layer_id):
            self._active_layer_id = layer_id
            self._notify()

    def list_layers(self, layer_type: Optional[str] = None) -> List[LayerItem]:
        if layer_type is None:
            return list(self._layers)
        return [l for l in self._layers if l.layer_type == layer_type]

    def missing_layers(self) -> List[LayerItem]:
        return [l for l in self._layers if l.source_missing]

    def clear(self) -> None:
        self._layers.clear()
        self._active_layer_id = None
        self._notify()

    def load_from_dicts(self, records: List[Dict[str, Any]], project_dir: Optional[Path] = None) -> None:
        self._layers.clear()
        for rec in sorted(records, key=lambda r: int(r.get("z_order", 0))):
            item = LayerItem.from_dict(rec)
            resolved = self._resolve_path(item.source_path, item.relative_path, project_dir)
            if resolved:
                item.source_path = str(resolved)
                item.source_missing = False
            else:
                item.source_missing = True
            self._layers.append(item)
        self._active_layer_id = self._layers[-1].layer_id if self._layers else None
        self._reindex()
        self._notify()

    def to_dicts(self, project_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
        out = []
        for idx, lyr in enumerate(self._layers):
            lyr.z_order = idx
            if project_dir:
                try:
                    lyr.relative_path = str(Path(lyr.source_path).resolve().relative_to(project_dir.resolve()))
                except Exception:
                    pass
            out.append(lyr.to_dict())
        return out

    def _reindex(self) -> None:
        for i, lyr in enumerate(self._layers):
            lyr.z_order = i

    @staticmethod
    def _resolve_path(source_path: str, relative_path: str, project_dir: Optional[Path]) -> Optional[Path]:
        p_abs = Path(source_path)
        if p_abs.exists():
            return p_abs
        if relative_path and project_dir:
            p_rel = (project_dir / relative_path).resolve()
            if p_rel.exists():
                return p_rel
        return None
