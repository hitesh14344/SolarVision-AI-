"""Coordinate Reference System (CRS) detection, validation, and reprojection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

from pyproj import CRS, Transformer

from core.logging_system import get_logger

logger = get_logger("crs_manager")


@dataclass(frozen=True)
class GeoTransformInfo:
    """Affine transform mapping pixel (col, row) to map (x, y)."""

    origin_x: float
    pixel_width: float
    row_rotation: float
    origin_y: float
    col_rotation: float
    pixel_height: float  # typically negative for north-up rasters

    def pixel_to_map(self, col: float, row: float) -> Tuple[float, float]:
        x = self.origin_x + col * self.pixel_width + row * self.row_rotation
        y = self.origin_y + col * self.col_rotation + row * self.pixel_height
        return (x, y)

    def map_to_pixel(self, x: float, y: float) -> Tuple[float, float]:
        det = self.pixel_width * self.pixel_height - self.row_rotation * self.col_rotation
        if abs(det) < 1e-18:
            raise ValueError("Singular geotransform; cannot invert.")
        dx = x - self.origin_x
        dy = y - self.origin_y
        col = (self.pixel_height * dx - self.row_rotation * dy) / det
        row = (-self.col_rotation * dx + self.pixel_width * dy) / det
        return (col, row)

    @property
    def pixel_size(self) -> Tuple[float, float]:
        return (abs(self.pixel_width), abs(self.pixel_height))

    def to_tuple(self) -> Tuple[float, float, float, float, float, float]:
        return (
            self.origin_x,
            self.pixel_width,
            self.row_rotation,
            self.origin_y,
            self.col_rotation,
            self.pixel_height,
        )


@dataclass(frozen=True)
class CRSInfo:
    is_georeferenced: bool
    epsg_code: str
    name: str
    wkt: str
    is_geographic: bool
    is_projected: bool
    axis_units: str


class CRSManager:
    """Strict CRS manager that never fabricates geographic coordinates."""

    @staticmethod
    def inspect_crs(crs_input: Optional[str | int]) -> CRSInfo:
        if crs_input is None or str(crs_input).strip() == "":
            return CRSInfo(
                is_georeferenced=False,
                epsg_code="",
                name="Non-Georeferenced (Pixel Space)",
                wkt="",
                is_geographic=False,
                is_projected=False,
                axis_units="pixels",
            )
        try:
            crs = CRS.from_user_input(crs_input)
            epsg = crs.to_epsg()
            epsg_str = f"EPSG:{epsg}" if epsg else ""
            units = "degrees" if crs.is_geographic else (crs.axis_info[0].unit_name if crs.axis_info else "unknown")
            return CRSInfo(
                is_georeferenced=True,
                epsg_code=epsg_str,
                name=crs.name or epsg_str or "Custom CRS",
                wkt=crs.to_wkt(),
                is_geographic=crs.is_geographic,
                is_projected=crs.is_projected,
                axis_units=units,
            )
        except Exception as exc:
            logger.warning("Failed to parse CRS '%s': %s", crs_input, exc)
            return CRSInfo(
                is_georeferenced=False,
                epsg_code="",
                name="Invalid/Unknown CRS",
                wkt="",
                is_geographic=False,
                is_projected=False,
                axis_units="pixels",
            )

    @staticmethod
    def transform_point(
        x: float, y: float, src_crs: str, dst_crs: str
    ) -> Tuple[float, float]:
        if not src_crs or not dst_crs:
            raise ValueError("Both source and destination CRS are required for reprojection.")
        if src_crs == dst_crs:
            return (x, y)
        transformer = Transformer.from_crs(
            CRS.from_user_input(src_crs), CRS.from_user_input(dst_crs), always_xy=True
        )
        tx, ty = transformer.transform(x, y)
        return (float(tx), float(ty))

    @staticmethod
    def format_coordinate(
        x: float, y: float, crs_info: CRSInfo
    ) -> str:
        if not crs_info.is_georeferenced:
            return f"Pixel X: {x:.1f}, Y: {y:.1f} (Non-georeferenced)"
        if crs_info.is_geographic:
            return f"Lon: {x:.6f}°, Lat: {y:.6f}° ({crs_info.epsg_code or crs_info.name})"
        return f"E: {x:.3f} {crs_info.axis_units}, N: {y:.3f} {crs_info.axis_units} ({crs_info.epsg_code or crs_info.name})"
