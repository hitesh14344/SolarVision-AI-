"""GIS vector I/O supporting SHP, GeoJSON, GPKG, KML, and CSV with coordinates."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import geopandas as gpd
import pandas as pd
from shapely import wkt as shapely_wkt
from shapely.geometry import LineString, Point, Polygon, mapping, shape

from core.logging_system import get_logger
from gis.crs_manager import CRSInfo, CRSManager

logger = get_logger("vector_io")

SUPPORTED_VECTOR_EXTENSIONS = {".shp", ".geojson", ".json", ".gpkg", ".kml", ".csv"}


class VectorIO:
    """Reads, creates, edits, and saves geospatial vector datasets."""

    @staticmethod
    def load_vector(
        path: str | Path,
        x_col: Optional[str] = None,
        y_col: Optional[str] = None,
        csv_crs: Optional[str] = None,
    ) -> gpd.GeoDataFrame:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Vector file not found: {p}")

        ext = p.suffix.lower()
        if ext == ".csv":
            return VectorIO._load_csv(p, x_col=x_col, y_col=y_col, crs=csv_crs)

        if ext == ".kml":
            try:
                gdf = gpd.read_file(p, driver="KML")
            except Exception:
                gdf = gpd.read_file(p)
        else:
            gdf = gpd.read_file(p)

        logger.info("Loaded vector %s (%d features, CRS=%s)", p.name, len(gdf), gdf.crs)
        return gdf

    @staticmethod
    def _load_csv(
        path: Path,
        x_col: Optional[str] = None,
        y_col: Optional[str] = None,
        crs: Optional[str] = None,
    ) -> gpd.GeoDataFrame:
        df = pd.read_csv(path)
        cols_lower = {c.lower(): c for c in df.columns}
        if "geometry_wkt" in cols_lower or "wkt" in cols_lower:
            wkt_col = cols_lower.get("geometry_wkt") or cols_lower["wkt"]
            geoms = [shapely_wkt.loads(val) if pd.notna(val) else None for val in df[wkt_col]]
            return gpd.GeoDataFrame(df, geometry=geoms, crs=crs)

        xc = x_col or next((cols_lower[k] for k in ("lon", "longitude", "x", "coord_x", "easting") if k in cols_lower), None)
        yc = y_col or next((cols_lower[k] for k in ("lat", "latitude", "y", "coord_y", "northing") if k in cols_lower), None)
        if not xc or not yc:
            raise ValueError(
                f"CSV '{path.name}' must contain coordinate columns (e.g. lon/lat or x/y) or a wkt column."
            )
        geoms = [Point(float(x), float(y)) for x, y in zip(df[xc], df[yc])]
        return gpd.GeoDataFrame(df, geometry=geoms, crs=crs)

    @staticmethod
    def save_vector(gdf: gpd.GeoDataFrame, output_path: str | Path, layer_name: Optional[str] = None) -> Path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        ext = out.suffix.lower()

        if ext == ".csv":
            df = pd.DataFrame(gdf.drop(columns=["geometry"]))
            df["coord_x"] = [g.centroid.x if g is not None and not g.is_empty else None for g in gdf.geometry]
            df["coord_y"] = [g.centroid.y if g is not None and not g.is_empty else None for g in gdf.geometry]
            df["geometry_wkt"] = [g.wkt if g is not None else "" for g in gdf.geometry]
            df.to_csv(out, index=False)
        elif ext == ".shp":
            # Shapefile limits column names to 10 chars; copy safely
            safe = gdf.copy()
            rename_map = {}
            used = set()
            for col in safe.columns:
                if col == "geometry":
                    continue
                short = col[:10]
                i = 1
                while short in used:
                    short = f"{col[:8]}_{i}"
                    i += 1
                used.add(short)
                rename_map[col] = short
            safe = safe.rename(columns=rename_map)
            safe.to_file(out, driver="ESRI Shapefile")
        elif ext in {".geojson", ".json"}:
            gdf.to_file(out, driver="GeoJSON")
        elif ext == ".gpkg":
            gdf.to_file(out, driver="GPKG", layer=layer_name or out.stem)
        elif ext == ".kml":
            gdf.to_file(out, driver="KML")
        else:
            raise ValueError(f"Unsupported vector output format: {ext}")

        logger.info("Saved vector layer (%d features) to %s", len(gdf), out)
        return out

    @staticmethod
    def create_point_layer(
        records: List[Dict[str, Any]],
        coords: List[Tuple[float, float]],
        crs: Optional[str] = None,
    ) -> gpd.GeoDataFrame:
        geoms = [Point(x, y) for x, y in coords]
        return gpd.GeoDataFrame(records, geometry=geoms, crs=crs)

    @staticmethod
    def create_line_layer(
        records: List[Dict[str, Any]],
        lines: List[List[Tuple[float, float]]],
        crs: Optional[str] = None,
    ) -> gpd.GeoDataFrame:
        geoms = [LineString(pts) for pts in lines]
        return gpd.GeoDataFrame(records, geometry=geoms, crs=crs)

    @staticmethod
    def create_polygon_layer(
        records: List[Dict[str, Any]],
        polygons: List[List[Tuple[float, float]]],
        crs: Optional[str] = None,
    ) -> gpd.GeoDataFrame:
        geoms = [Polygon(ring) for ring in polygons]
        return gpd.GeoDataFrame(records, geometry=geoms, crs=crs)

    @staticmethod
    def inspect_metadata(gdf: gpd.GeoDataFrame) -> Dict[str, Any]:
        crs_info: CRSInfo = CRSManager.inspect_crs(gdf.crs.to_wkt() if gdf.crs else None)
        bounds = tuple(float(v) for v in gdf.total_bounds) if len(gdf) > 0 else None
        geom_types = sorted(set(gdf.geometry.geom_type.dropna().tolist())) if len(gdf) > 0 else []
        return {
            "feature_count": int(len(gdf)),
            "columns": [c for c in gdf.columns if c != "geometry"],
            "geometry_types": geom_types,
            "bounds": bounds,
            "crs": crs_info,
        }
