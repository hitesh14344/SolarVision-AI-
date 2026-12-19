"""SQLite/GeoPackage-compatible native .svai project database store."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from core.logging_system import get_logger

logger = get_logger("svai_store")

SCHEMA_VERSION = "1.0.0"

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS project_metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS layers (
    layer_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    layer_type TEXT NOT NULL,
    source_path TEXT NOT NULL,
    relative_path TEXT,
    crs_wkt TEXT,
    epsg_code TEXT,
    visible INTEGER NOT NULL DEFAULT 1,
    opacity REAL NOT NULL DEFAULT 1.0,
    z_order INTEGER NOT NULL DEFAULT 0,
    style_json TEXT NOT NULL DEFAULT '{}',
    metadata_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS panels (
    panel_id TEXT PRIMARY KEY,
    panel_no TEXT NOT NULL,
    row_group TEXT,
    column_index INTEGER,
    layer_id TEXT,
    geometry_wkt TEXT NOT NULL,
    centroid_x REAL,
    centroid_y REAL,
    area_units REAL,
    is_georeferenced INTEGER NOT NULL DEFAULT 0,
    attributes_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS detections (
    detection_id TEXT PRIMARY KEY,
    panel_no TEXT,
    fault_type TEXT NOT NULL,
    confidence REAL NOT NULL,
    severity TEXT NOT NULL,
    fault_area REAL,
    temperature_value REAL,
    temperature_mode TEXT NOT NULL DEFAULT 'RELATIVE_INTENSITY_ESTIMATE',
    coord_x REAL,
    coord_y REAL,
    is_georeferenced INTEGER NOT NULL DEFAULT 0,
    geometry_wkt TEXT,
    model_version TEXT,
    verified_status TEXT NOT NULL DEFAULT 'UNREVIEWED',
    notes TEXT DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS processing_history (
    entry_id INTEGER PRIMARY KEY AUTOINCREMENT,
    tool_name TEXT NOT NULL,
    parameters_json TEXT NOT NULL,
    outputs_json TEXT NOT NULL,
    status TEXT NOT NULL,
    duration_sec REAL,
    executed_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS export_configs (
    config_name TEXT PRIMARY KEY,
    config_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""


class SvaiStore:
    """Manages atomic reads and writes to a native .svai SQLite project file."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def initialize(self, project_name: str, crs_epsg: str = "", extra_meta: Optional[Dict[str, Any]] = None) -> None:
        now = datetime.utcnow().isoformat()
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)
            meta = {
                "schema_version": SCHEMA_VERSION,
                "project_name": project_name,
                "crs_epsg": crs_epsg,
                "map_extent": json.dumps(None),
                "created_at": now,
                "modified_at": now,
            }
            if extra_meta:
                for k, v in extra_meta.items():
                    meta[k] = json.dumps(v) if not isinstance(v, str) else v
            for k, v in meta.items():
                conn.execute(
                    "INSERT OR REPLACE INTO project_metadata (key, value, updated_at) VALUES (?, ?, ?)",
                    (k, str(v), now),
                )
        logger.info("Initialized .svai database: %s", self.db_path)

    def set_metadata(self, key: str, value: Any) -> None:
        now = datetime.utcnow().isoformat()
        val_str = value if isinstance(value, str) else json.dumps(value)
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO project_metadata (key, value, updated_at) VALUES (?, ?, ?)",
                (key, val_str, now),
            )
            conn.execute(
                "INSERT OR REPLACE INTO project_metadata (key, value, updated_at) VALUES (?, ?, ?)",
                ("modified_at", now, now),
            )

    def get_all_metadata(self) -> Dict[str, str]:
        with self._connect() as conn:
            rows = conn.execute("SELECT key, value FROM project_metadata").fetchall()
            return {r["key"]: r["value"] for r in rows}

    def save_layers(self, layers: List[Dict[str, Any]]) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM layers")
            for idx, lyr in enumerate(layers):
                conn.execute(
                    """
                    INSERT INTO layers (
                        layer_id, name, layer_type, source_path, relative_path,
                        crs_wkt, epsg_code, visible, opacity, z_order, style_json, metadata_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        lyr["layer_id"],
                        lyr["name"],
                        lyr["layer_type"],
                        lyr["source_path"],
                        lyr.get("relative_path", ""),
                        lyr.get("crs_wkt", ""),
                        lyr.get("epsg_code", ""),
                        1 if lyr.get("visible", True) else 0,
                        float(lyr.get("opacity", 1.0)),
                        int(lyr.get("z_order", idx)),
                        json.dumps(lyr.get("style", {})),
                        json.dumps(lyr.get("metadata", {})),
                    ),
                )

    def load_layers(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM layers ORDER BY z_order ASC").fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                out.append(
                    {
                        "layer_id": r["layer_id"],
                        "name": r["name"],
                        "layer_type": r["layer_type"],
                        "source_path": r["source_path"],
                        "relative_path": r["relative_path"] or "",
                        "crs_wkt": r["crs_wkt"] or "",
                        "epsg_code": r["epsg_code"] or "",
                        "visible": bool(r["visible"]),
                        "opacity": float(r["opacity"]),
                        "z_order": int(r["z_order"]),
                        "style": json.loads(r["style_json"] or "{}"),
                        "metadata": json.loads(r["metadata_json"] or "{}"),
                    }
                )
            return out

    def save_panels(self, panels: List[Dict[str, Any]]) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM panels")
            for p in panels:
                conn.execute(
                    """
                    INSERT INTO panels (
                        panel_id, panel_no, row_group, column_index, layer_id,
                        geometry_wkt, centroid_x, centroid_y, area_units, is_georeferenced, attributes_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        p["panel_id"],
                        p["panel_no"],
                        p.get("row_group", ""),
                        p.get("column_index"),
                        p.get("layer_id", ""),
                        p["geometry_wkt"],
                        p.get("centroid_x"),
                        p.get("centroid_y"),
                        p.get("area_units"),
                        1 if p.get("is_georeferenced", False) else 0,
                        json.dumps(p.get("attributes", {})),
                    ),
                )

    def load_panels(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM panels ORDER BY panel_no ASC").fetchall()
            return [
                {
                    "panel_id": r["panel_id"],
                    "panel_no": r["panel_no"],
                    "row_group": r["row_group"] or "",
                    "column_index": r["column_index"],
                    "layer_id": r["layer_id"] or "",
                    "geometry_wkt": r["geometry_wkt"],
                    "centroid_x": r["centroid_x"],
                    "centroid_y": r["centroid_y"],
                    "area_units": r["area_units"],
                    "is_georeferenced": bool(r["is_georeferenced"]),
                    "attributes": json.loads(r["attributes_json"] or "{}"),
                }
                for r in rows
            ]

    def save_detections(self, detections: List[Dict[str, Any]]) -> None:
        now = datetime.utcnow().isoformat()
        with self._connect() as conn:
            conn.execute("DELETE FROM detections")
            for d in detections:
                conn.execute(
                    """
                    INSERT INTO detections (
                        detection_id, panel_no, fault_type, confidence, severity,
                        fault_area, temperature_value, temperature_mode, coord_x, coord_y,
                        is_georeferenced, geometry_wkt, model_version, verified_status, notes, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        d["detection_id"],
                        d.get("panel_no", ""),
                        d["fault_type"],
                        float(d.get("confidence", 0.0)),
                        d.get("severity", "LOW"),
                        d.get("fault_area"),
                        d.get("temperature_value"),
                        d.get("temperature_mode", "RELATIVE_INTENSITY_ESTIMATE"),
                        d.get("coord_x"),
                        d.get("coord_y"),
                        1 if d.get("is_georeferenced", False) else 0,
                        d.get("geometry_wkt", ""),
                        d.get("model_version", ""),
                        d.get("verified_status", "UNREVIEWED"),
                        d.get("notes", ""),
                        d.get("created_at", now),
                    ),
                )

    def load_detections(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM detections ORDER BY detection_id ASC").fetchall()
            return [dict(r) for r in rows]

    def append_history(
        self,
        tool_name: str,
        parameters: Dict[str, Any],
        outputs: Dict[str, Any],
        status: str,
        duration_sec: float = 0.0,
    ) -> None:
        now = datetime.utcnow().isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO processing_history (tool_name, parameters_json, outputs_json, status, duration_sec, executed_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    tool_name,
                    json.dumps(parameters),
                    json.dumps(outputs),
                    status,
                    float(duration_sec),
                    now,
                ),
            )

    def load_history(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM processing_history ORDER BY entry_id DESC"
            ).fetchall()
            return [
                {
                    "entry_id": r["entry_id"],
                    "tool_name": r["tool_name"],
                    "parameters": json.loads(r["parameters_json"] or "{}"),
                    "outputs": json.loads(r["outputs_json"] or "{}"),
                    "status": r["status"],
                    "duration_sec": r["duration_sec"],
                    "executed_at": r["executed_at"],
                }
                for r in rows
            ]

    def save_export_config(self, config_name: str, config: Dict[str, Any]) -> None:
        now = datetime.utcnow().isoformat()
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO export_configs (config_name, config_json, updated_at) VALUES (?, ?, ?)",
                (config_name, json.dumps(config), now),
            )

    def load_export_configs(self) -> Dict[str, Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT config_name, config_json FROM export_configs").fetchall()
            return {r["config_name"]: json.loads(r["config_json"] or "{}") for r in rows}
