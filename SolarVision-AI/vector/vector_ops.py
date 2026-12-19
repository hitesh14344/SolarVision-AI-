"""GIS vector spatial analysis operations: buffer, clip, intersect, dissolve, union, merge, spatial join, reproject, polygonize."""

from __future__ import annotations

from typing import List, Optional

import cv2
import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Polygon

from core.logging_system import get_logger
from gis.crs_manager import GeoTransformInfo

logger = get_logger("vector_ops")


class VectorOps:
    """Professional vector geoprocessing operations."""

    @staticmethod
    def calculate_geometry_metrics(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        out = gdf.copy()
        out["area_calc"] = out.geometry.area
        out["length_calc"] = out.geometry.length
        return out

    @staticmethod
    def buffer(gdf: gpd.GeoDataFrame, distance: float, resolution: int = 16) -> gpd.GeoDataFrame:
        out = gdf.copy()
        out["geometry"] = out.geometry.buffer(distance, resolution=resolution)
        return out

    @staticmethod
    def clip(gdf: gpd.GeoDataFrame, mask_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        if gdf.crs and mask_gdf.crs and gdf.crs != mask_gdf.crs:
            mask_gdf = mask_gdf.to_crs(gdf.crs)
        return gpd.clip(gdf, mask_gdf)

    @staticmethod
    def intersect(gdf_a: gpd.GeoDataFrame, gdf_b: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        if gdf_a.crs and gdf_b.crs and gdf_a.crs != gdf_b.crs:
            gdf_b = gdf_b.to_crs(gdf_a.crs)
        return gpd.overlay(gdf_a, gdf_b, how="intersection", keep_geom_type=False)

    @staticmethod
    def union(gdf_a: gpd.GeoDataFrame, gdf_b: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        if gdf_a.crs and gdf_b.crs and gdf_a.crs != gdf_b.crs:
            gdf_b = gdf_b.to_crs(gdf_a.crs)
        return gpd.overlay(gdf_a, gdf_b, how="union", keep_geom_type=False)

    @staticmethod
    def dissolve(gdf: gpd.GeoDataFrame, by: Optional[str] = None) -> gpd.GeoDataFrame:
        if by and by in gdf.columns:
            return gdf.dissolve(by=by).reset_index()
        return gdf.dissolve().reset_index(drop=True)

    @staticmethod
    def merge(layers: List[gpd.GeoDataFrame]) -> gpd.GeoDataFrame:
        if not layers:
            raise ValueError("At least one vector layer is required to merge.")
        base_crs = layers[0].crs
        aligned = [
            l.to_crs(base_crs) if (base_crs and l.crs and l.crs != base_crs) else l
            for l in layers
        ]
        merged = pd.concat(aligned, ignore_index=True)
        return gpd.GeoDataFrame(merged, geometry="geometry", crs=base_crs)

    @staticmethod
    def spatial_join(
        left: gpd.GeoDataFrame,
        right: gpd.GeoDataFrame,
        predicate: str = "intersects",
        how: str = "inner",
    ) -> gpd.GeoDataFrame:
        if left.crs and right.crs and left.crs != right.crs:
            right = right.to_crs(left.crs)
        return gpd.sjoin(left, right, how=how, predicate=predicate)

    @staticmethod
    def spatial_filter(
        gdf: gpd.GeoDataFrame,
        bbox: tuple[float, float, float, float],
    ) -> gpd.GeoDataFrame:
        minx, miny, maxx, maxy = bbox
        return gdf.cx[minx:maxx, miny:maxy].copy()

    @staticmethod
    def reproject(gdf: gpd.GeoDataFrame, target_crs: str) -> gpd.GeoDataFrame:
        if gdf.crs is None:
            raise ValueError("Cannot reproject a non-georeferenced vector layer without source CRS.")
        return gdf.to_crs(target_crs)

    @staticmethod
    def polygonize_mask(
        mask: np.ndarray,
        geotransform: Optional[GeoTransformInfo] = None,
        crs_wkt: Optional[str] = None,
        min_area_px: float = 16.0,
    ) -> gpd.GeoDataFrame:
        """Converts a binary or labeled raster mask into vector polygons preserving GeoTransform."""
        binary = (mask > 0).astype(np.uint8)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        records = []
        geoms = []
        for idx, cnt in enumerate(contours):
            area_px = float(cv2.contourArea(cnt))
            if area_px < min_area_px or len(cnt) < 3:
                continue
            pts = []
            for pt in cnt.reshape(-1, 2):
                col, row = float(pt[0]), float(pt[1])
                if geotransform is not None:
                    x, y = geotransform.pixel_to_map(col, row)
                    pts.append((x, y))
                else:
                    pts.append((col, row))
            if len(pts) < 3:
                continue
            poly = Polygon(pts)
            if not poly.is_valid:
                poly = poly.buffer(0)
            if poly.is_empty:
                continue
            geoms.append(poly)
            records.append(
                {
                    "feature_id": idx + 1,
                    "area_px": round(area_px, 2),
                    "area_map": round(float(poly.area), 6),
                }
            )
        return gpd.GeoDataFrame(records, geometry=geoms, crs=crs_wkt or None)
