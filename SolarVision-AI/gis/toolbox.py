"""Unified GIS Analysis Toolbox covering Raster, Vector, and Solar AI processing tools."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from core.logging_system import get_logger
from raster.raster_io import RasterDataset
from raster.raster_ops import RasterOps
from solar.inspection_service import SolarInspectionService
from solar.panel_numbering import NamingConvention, PanelNumberingEngine
from thermal.radiometry import RadiometryEngine
from thermal.thermal_analyzer import ThermalAnalyzer
from vector.vector_io import VectorIO
from vector.vector_ops import VectorOps

logger = get_logger("gis_toolbox")


@dataclass
class ToolParameter:
    name: str
    param_type: str  # "raster" | "vector" | "output_file" | "folder" | "str" | "float" | "int" | "list"
    description: str
    required: bool = True
    default: Any = None


@dataclass
class ToolResult:
    tool_id: str
    success: bool
    outputs: Dict[str, Any] = field(default_factory=dict)
    logs: List[str] = field(default_factory=list)
    error: Optional[str] = None
    duration_sec: float = 0.0


@dataclass
class ProcessingTool:
    tool_id: str
    name: str
    category: str  # "Raster" | "Vector" | "Solar AI"
    description: str
    parameters: List[ToolParameter]
    runner: Callable[[Dict[str, Any], Callable[[int, str], None]], Dict[str, Any]]

    def validate(self, params: Dict[str, Any]) -> None:
        for p in self.parameters:
            if p.required and (p.name not in params or params[p.name] in (None, "")):
                raise ValueError(f"Tool '{self.name}' missing required parameter: '{p.name}'")


class ProcessingToolbox:
    """Registry and execution engine for all Raster, Vector, and Solar AI tools."""

    def __init__(self) -> None:
        self._tools: Dict[str, ProcessingTool] = {}
        self._register_builtin_tools()

    def register(self, tool: ProcessingTool) -> None:
        self._tools[tool.tool_id] = tool

    def list_by_category(self) -> Dict[str, List[ProcessingTool]]:
        grouped: Dict[str, List[ProcessingTool]] = {"Raster": [], "Vector": [], "Solar AI": []}
        for t in self._tools.values():
            grouped.setdefault(t.category, []).append(t)
        return grouped

    def get_tool(self, tool_id: str) -> Optional[ProcessingTool]:
        return self._tools.get(tool_id)

    def run_tool(
        self,
        tool_id: str,
        params: Dict[str, Any],
        progress_cb: Optional[Callable[[int, str], None]] = None,
    ) -> ToolResult:
        tool = self._tools.get(tool_id)
        if tool is None:
            return ToolResult(tool_id=tool_id, success=False, error=f"Unknown tool: {tool_id}")

        logs: List[str] = []

        def _cb(pct: int, msg: str) -> None:
            logs.append(f"[{pct:3d}%] {msg}")
            if progress_cb:
                progress_cb(pct, msg)

        t0 = time.perf_counter()
        try:
            tool.validate(params)
            _cb(0, f"Starting {tool.name}")
            outputs = tool.runner(params, _cb)
            dur = round(time.perf_counter() - t0, 3)
            _cb(100, f"Completed {tool.name} in {dur}s")
            logger.info("Toolbox tool '%s' succeeded in %.3fs", tool_id, dur)
            return ToolResult(tool_id=tool_id, success=True, outputs=outputs, logs=logs, duration_sec=dur)
        except Exception as exc:
            dur = round(time.perf_counter() - t0, 3)
            err = f"{type(exc).__name__}: {exc}"
            logs.append(f"[ERROR] {err}")
            logger.error("Toolbox tool '%s' failed: %s", tool_id, err)
            return ToolResult(tool_id=tool_id, success=False, logs=logs, error=err, duration_sec=dur)

    def _register_builtin_tools(self) -> None:
        # ---- RASTER TOOLS ----
        self.register(
            ProcessingTool(
                tool_id="raster_calculator",
                name="Raster Calculator",
                category="Raster",
                description="Evaluate algebraic band expressions (e.g., B1 * 0.04 - 273.15).",
                parameters=[
                    ToolParameter("input_raster", "raster", "Input raster file path"),
                    ToolParameter("expression", "str", "Band math expression (B1, B2, ...)"),
                    ToolParameter("output_raster", "output_file", "Output GeoTIFF path"),
                ],
                runner=lambda p, cb: {
                    "output_raster": str(
                        RasterOps.raster_calculator(
                            RasterDataset(p["input_raster"]), p["expression"], p["output_raster"], progress_cb=cb
                        )
                    )
                },
            )
        )
        self.register(
            ProcessingTool(
                tool_id="raster_clip",
                name="Clip Raster",
                category="Raster",
                description="Clip raster to pixel bounds while preserving geotransform and CRS.",
                parameters=[
                    ToolParameter("input_raster", "raster", "Input raster file path"),
                    ToolParameter("x_min", "int", "Left pixel X"),
                    ToolParameter("y_min", "int", "Top pixel Y"),
                    ToolParameter("x_max", "int", "Right pixel X"),
                    ToolParameter("y_max", "int", "Bottom pixel Y"),
                    ToolParameter("output_raster", "output_file", "Output clipped GeoTIFF"),
                ],
                runner=lambda p, cb: {
                    "output_raster": str(
                        RasterOps.clip_by_pixel_bounds(
                            RasterDataset(p["input_raster"]),
                            int(p["x_min"]),
                            int(p["y_min"]),
                            int(p["x_max"]),
                            int(p["y_max"]),
                            p["output_raster"],
                        )
                    )
                },
            )
        )
        self.register(
            ProcessingTool(
                tool_id="raster_reclassify",
                name="Reclassify",
                category="Raster",
                description="Reclassify continuous raster ranges into discrete classes.",
                parameters=[
                    ToolParameter("input_raster", "raster", "Input raster file path"),
                    ToolParameter("ranges", "list", "List of (min, max, class_id) tuples"),
                    ToolParameter("output_raster", "output_file", "Output classified GeoTIFF"),
                ],
                runner=lambda p, cb: {
                    "output_raster": str(
                        RasterOps.reclassify(RasterDataset(p["input_raster"]), p["ranges"], p["output_raster"])
                    )
                },
            )
        )
        self.register(
            ProcessingTool(
                tool_id="raster_resample",
                name="Resample",
                category="Raster",
                description="Explicitly resample a raster to a new output file.",
                parameters=[
                    ToolParameter("input_raster", "raster", "Input raster file path"),
                    ToolParameter("scale_factor", "float", "Scale multiplier (e.g. 0.5 or 2.0)"),
                    ToolParameter("method", "str", "nearest | bilinear | cubic", required=False, default="bilinear"),
                    ToolParameter("output_raster", "output_file", "Output resampled GeoTIFF"),
                ],
                runner=lambda p, cb: {
                    "output_raster": str(
                        RasterOps.resample(
                            RasterDataset(p["input_raster"]),
                            float(p["scale_factor"]),
                            p["output_raster"],
                            method=str(p.get("method", "bilinear")),
                        )
                    )
                },
            )
        )
        self.register(
            ProcessingTool(
                tool_id="raster_statistics",
                name="Raster Statistics",
                category="Raster",
                description="Compute tiled band statistics without loading entire raster in memory.",
                parameters=[
                    ToolParameter("input_raster", "raster", "Input raster file path"),
                    ToolParameter("band", "int", "1-based band index", required=False, default=1),
                ],
                runner=lambda p, cb: RasterOps.compute_statistics(
                    RasterDataset(p["input_raster"]), band=int(p.get("band", 1))
                ),
            )
        )
        self.register(
            ProcessingTool(
                tool_id="raster_mask",
                name="Raster Mask",
                category="Raster",
                description="Mask a raster by threshold value into NoData.",
                parameters=[
                    ToolParameter("input_raster", "raster", "Input raster file path"),
                    ToolParameter("min_threshold", "float", "Minimum valid pixel value"),
                    ToolParameter("output_raster", "output_file", "Output masked GeoTIFF"),
                ],
                runner=self._run_raster_mask,
            )
        )

        # ---- VECTOR TOOLS ----
        self.register(
            ProcessingTool(
                tool_id="vector_buffer",
                name="Buffer",
                category="Vector",
                description="Create fixed-distance buffer polygons around vector features.",
                parameters=[
                    ToolParameter("input_vector", "vector", "Input vector path"),
                    ToolParameter("distance", "float", "Buffer distance in layer units"),
                    ToolParameter("output_vector", "output_file", "Output vector path"),
                ],
                runner=lambda p, cb: {
                    "output_vector": str(
                        VectorIO.save_vector(
                            VectorOps.buffer(VectorIO.load_vector(p["input_vector"]), float(p["distance"])),
                            p["output_vector"],
                        )
                    )
                },
            )
        )
        self.register(
            ProcessingTool(
                tool_id="vector_clip",
                name="Clip",
                category="Vector",
                description="Clip vector features by a mask polygon layer.",
                parameters=[
                    ToolParameter("input_vector", "vector", "Input vector path"),
                    ToolParameter("mask_vector", "vector", "Clip mask vector path"),
                    ToolParameter("output_vector", "output_file", "Output vector path"),
                ],
                runner=lambda p, cb: {
                    "output_vector": str(
                        VectorIO.save_vector(
                            VectorOps.clip(
                                VectorIO.load_vector(p["input_vector"]),
                                VectorIO.load_vector(p["mask_vector"]),
                            ),
                            p["output_vector"],
                        )
                    )
                },
            )
        )
        self.register(
            ProcessingTool(
                tool_id="vector_intersect",
                name="Intersect",
                category="Vector",
                description="Compute geometric intersection of two vector layers.",
                parameters=[
                    ToolParameter("input_a", "vector", "First vector layer"),
                    ToolParameter("input_b", "vector", "Second vector layer"),
                    ToolParameter("output_vector", "output_file", "Output vector path"),
                ],
                runner=lambda p, cb: {
                    "output_vector": str(
                        VectorIO.save_vector(
                            VectorOps.intersect(
                                VectorIO.load_vector(p["input_a"]), VectorIO.load_vector(p["input_b"])
                            ),
                            p["output_vector"],
                        )
                    )
                },
            )
        )
        self.register(
            ProcessingTool(
                tool_id="vector_dissolve",
                name="Dissolve",
                category="Vector",
                description="Dissolve adjacent or grouped features into single geometries.",
                parameters=[
                    ToolParameter("input_vector", "vector", "Input vector path"),
                    ToolParameter("by_field", "str", "Optional attribute field to group by", required=False),
                    ToolParameter("output_vector", "output_file", "Output vector path"),
                ],
                runner=lambda p, cb: {
                    "output_vector": str(
                        VectorIO.save_vector(
                            VectorOps.dissolve(VectorIO.load_vector(p["input_vector"]), by=p.get("by_field") or None),
                            p["output_vector"],
                        )
                    )
                },
            )
        )
        self.register(
            ProcessingTool(
                tool_id="vector_merge",
                name="Merge",
                category="Vector",
                description="Merge multiple vector layers into one unified dataset.",
                parameters=[
                    ToolParameter("input_vectors", "list", "List of vector file paths"),
                    ToolParameter("output_vector", "output_file", "Output merged vector path"),
                ],
                runner=lambda p, cb: {
                    "output_vector": str(
                        VectorIO.save_vector(
                            VectorOps.merge([VectorIO.load_vector(v) for v in p["input_vectors"]]),
                            p["output_vector"],
                        )
                    )
                },
            )
        )
        self.register(
            ProcessingTool(
                tool_id="vector_reproject",
                name="Reproject",
                category="Vector",
                description="Reproject a georeferenced vector layer to a target EPSG/CRS.",
                parameters=[
                    ToolParameter("input_vector", "vector", "Input vector path"),
                    ToolParameter("target_crs", "str", "Target CRS (e.g. EPSG:4326)"),
                    ToolParameter("output_vector", "output_file", "Output reprojected vector path"),
                ],
                runner=lambda p, cb: {
                    "output_vector": str(
                        VectorIO.save_vector(
                            VectorOps.reproject(VectorIO.load_vector(p["input_vector"]), str(p["target_crs"])),
                            p["output_vector"],
                        )
                    )
                },
            )
        )
        self.register(
            ProcessingTool(
                tool_id="vector_polygonize",
                name="Polygonize",
                category="Vector",
                description="Convert raster regions above a threshold into vector polygons.",
                parameters=[
                    ToolParameter("input_raster", "raster", "Input raster path"),
                    ToolParameter("threshold", "float", "Minimum pixel threshold"),
                    ToolParameter("output_vector", "output_file", "Output polygon vector path"),
                ],
                runner=self._run_polygonize,
            )
        )

        # ---- SOLAR AI TOOLS ----
        self.register(
            ProcessingTool(
                tool_id="solar_panel_detection",
                name="Panel Detection",
                category="Solar AI",
                description="Detect solar panel boundaries, number panels, and classify thermal faults.",
                parameters=[
                    ToolParameter("input_raster", "raster", "Input thermal/RGB orthomosaic"),
                    ToolParameter("z_threshold", "float", "Local thermal z-score threshold", required=False, default=3.2),
                    ToolParameter("row_prefixes", "list", "Row prefixes e.g. ['U','D']", required=False, default=["U", "D"]),
                ],
                runner=self._run_solar_inspection,
            )
        )
        self.register(
            ProcessingTool(
                tool_id="solar_panel_segmentation",
                name="Panel Segmentation",
                category="Solar AI",
                description="Segment individual solar panels and export panel polygons.",
                parameters=[
                    ToolParameter("input_raster", "raster", "Input raster path"),
                ],
                runner=self._run_solar_inspection,
            )
        )
        self.register(
            ProcessingTool(
                tool_id="solar_hotspot_detection",
                name="Hotspot Detection",
                category="Solar AI",
                description="Detect local-contrast thermal anomalies without assuming color = fault.",
                parameters=[
                    ToolParameter("input_raster", "raster", "Input thermal raster"),
                    ToolParameter("z_threshold", "float", "Local contrast z-score threshold", required=False, default=3.2),
                ],
                runner=self._run_hotspot_only,
            )
        )
        self.register(
            ProcessingTool(
                tool_id="solar_fault_classification",
                name="Fault Classification",
                category="Solar AI",
                description="Classify panel faults across HOTSPOT, MULTI CELL, UNDERPERFORMING, HOTSPOT AREA, NORMAL, UNKNOWN ANOMALY.",
                parameters=[
                    ToolParameter("input_raster", "raster", "Input thermal raster"),
                ],
                runner=self._run_solar_inspection,
            )
        )
        self.register(
            ProcessingTool(
                tool_id="solar_severity_analysis",
                name="Severity Analysis",
                category="Solar AI",
                description="Compute IEC-inspired severity distribution for detected solar faults.",
                parameters=[
                    ToolParameter("input_raster", "raster", "Input thermal raster"),
                ],
                runner=self._run_solar_inspection,
            )
        )
        self.register(
            ProcessingTool(
                tool_id="solar_panel_numbering",
                name="Panel Numbering",
                category="Solar AI",
                description="Assign U1..U20 / D1..D20 or custom row/column solar panel IDs.",
                parameters=[
                    ToolParameter("input_raster", "raster", "Input raster path"),
                    ToolParameter("row_prefixes", "list", "Row prefixes e.g. ['U', 'D']", required=False, default=["U", "D"]),
                ],
                runner=self._run_solar_inspection,
            )
        )
        self.register(
            ProcessingTool(
                tool_id="solar_batch_inspection",
                name="Batch Inspection",
                category="Solar AI",
                description="Batch-analyze a folder of thermal images safely.",
                parameters=[
                    ToolParameter("input_folder", "folder", "Folder containing thermal images"),
                    ToolParameter("z_threshold", "float", "Local contrast z-score threshold", required=False, default=3.2),
                ],
                runner=lambda p, cb: {
                    "batch_results": ThermalAnalyzer.batch_analyze_folder(
                        p["input_folder"], z_threshold=float(p.get("z_threshold", 3.2)), progress_cb=cb
                    )
                },
            )
        )

    @staticmethod
    def _run_raster_mask(p: Dict[str, Any], cb: Callable[[int, str], None]) -> Dict[str, Any]:
        ds = RasterDataset(p["input_raster"])
        arr = ds.read_window(0, 0, ds.metadata.width, ds.metadata.height, bands=[1])[0]
        mask = arr >= float(p["min_threshold"])
        out = RasterOps.mask_raster(ds, mask, p["output_raster"])
        return {"output_raster": str(out)}

    @staticmethod
    def _run_polygonize(p: Dict[str, Any], cb: Callable[[int, str], None]) -> Dict[str, Any]:
        ds = RasterDataset(p["input_raster"])
        arr = ds.read_window(0, 0, ds.metadata.width, ds.metadata.height, bands=[1])[0]
        mask = (arr >= float(p["threshold"])).astype("uint8")
        gdf = VectorOps.polygonize_mask(
            mask, geotransform=ds.metadata.geotransform, crs_wkt=ds.metadata.crs_info.wkt or None
        )
        out = VectorIO.save_vector(gdf, p["output_vector"])
        return {"output_vector": str(out), "polygon_count": len(gdf)}

    @staticmethod
    def _run_hotspot_only(p: Dict[str, Any], cb: Callable[[int, str], None]) -> Dict[str, Any]:
        ds = RasterDataset(p["input_raster"])
        prof = RadiometryEngine.detect_profile(ds)
        arr = ds.read_window(0, 0, ds.metadata.width, ds.metadata.height)
        sig = RadiometryEngine.extract_thermal_signal(arr, prof)
        anoms = ThermalAnalyzer.detect_abnormal_regions(
            sig, prof, z_threshold=float(p.get("z_threshold", 3.2))
        )
        return {
            "anomaly_count": len(anoms),
            "is_radiometric": prof.is_radiometric,
            "mode": prof.mode,
            "anomalies": [a.__dict__ for a in anoms],
        }

    @staticmethod
    def _run_solar_inspection(p: Dict[str, Any], cb: Callable[[int, str], None]) -> Dict[str, Any]:
        ds = RasterDataset(p["input_raster"])
        prefixes = p.get("row_prefixes") or ["U", "D"]
        conv = NamingConvention(row_prefixes=list(prefixes))
        res = SolarInspectionService.run_inspection(
            ds,
            convention=conv,
            z_threshold=float(p.get("z_threshold", 3.2)),
            progress_cb=cb,
        )
        return {
            "inspection_result": res,
            "summary": res.summary,
            "panel_count": len(res.panels),
            "detection_count": len(res.detections),
        }
