"""Canonical domain schemas for SolarVision AI panel and fault detections."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


class FaultClass(str, Enum):
    HOTSPOT = "HOTSPOT"
    MULTI_CELL = "MULTI CELL"
    UNDERPERFORMING = "UNDERPERFORMING"
    HOTSPOT_AREA = "HOTSPOT AREA"
    NORMAL = "NORMAL"
    UNKNOWN_ANOMALY = "UNKNOWN ANOMALY"


ALL_FAULT_CLASSES: List[str] = [c.value for c in FaultClass]


class SeverityLevel(str, Enum):
    NORMAL = "NORMAL"
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


@dataclass
class PanelRecord:
    panel_id: str
    panel_no: str
    polygon_px: List[Tuple[float, float]]
    geometry_wkt: str
    centroid_x: float
    centroid_y: float
    area_units: float
    row_group: str = ""
    column_index: int = 0
    is_georeferenced: bool = False
    is_partial: bool = False
    attributes: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "panel_id": self.panel_id,
            "panel_no": self.panel_no,
            "row_group": self.row_group,
            "column_index": self.column_index,
            "geometry_wkt": self.geometry_wkt,
            "centroid_x": self.centroid_x,
            "centroid_y": self.centroid_y,
            "area_units": self.area_units,
            "is_georeferenced": self.is_georeferenced,
            "attributes": {**self.attributes, "is_partial": self.is_partial},
        }


@dataclass
class FaultDetection:
    detection_id: str
    panel_no: str
    fault_type: str
    confidence: float
    severity: str
    fault_area: float
    temperature_value: Optional[float]  # None when not radiometric
    temperature_mode: str  # "RADIOMETRIC_MEASURED_C" | "RELATIVE_INTENSITY_ESTIMATE"
    coord_x: float
    coord_y: float
    is_georeferenced: bool
    geometry_wkt: str
    bbox_px: Tuple[int, int, int, int] = (0, 0, 0, 0)
    model_version: str = "thermal_heuristic_v1"
    verified_status: str = "UNREVIEWED"  # "UNREVIEWED" | "VERIFIED" | "REJECTED" | "CORRECTED"
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "detection_id": self.detection_id,
            "panel_no": self.panel_no,
            "fault_type": self.fault_type,
            "confidence": round(float(self.confidence), 4),
            "severity": self.severity,
            "fault_area": round(float(self.fault_area), 4),
            "temperature_value": round(float(self.temperature_value), 3)
            if self.temperature_value is not None
            else None,
            "temperature_mode": self.temperature_mode,
            "coord_x": round(float(self.coord_x), 6),
            "coord_y": round(float(self.coord_y), 6),
            "is_georeferenced": self.is_georeferenced,
            "geometry_wkt": self.geometry_wkt,
            "model_version": self.model_version,
            "verified_status": self.verified_status,
            "notes": self.notes,
        }
