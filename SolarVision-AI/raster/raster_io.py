"""Raster I/O engine supporting GeoTIFF, TIFF, JPG, multiband rasters, windowed reads, and overviews.

Uses Rasterio/GDAL when available (primary production backend in QGIS/OSGeo4W environments)
and falls back cleanly to Pillow/OpenCV + TIFF GeoKey parsing when GDAL is absent.
Never modifies original source images.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from core.logging_system import get_logger
from gis.crs_manager import CRSInfo, CRSManager, GeoTransformInfo

logger = get_logger("raster_io")

try:
    import rasterio  # type: ignore
    from rasterio.enums import Resampling  # type: ignore
    from rasterio.transform import Affine  # type: ignore
    from rasterio.windows import Window  # type: ignore

    HAS_RASTERIO = True
except Exception:
    HAS_RASTERIO = False


@dataclass(frozen=True)
class RasterMetadata:
    path: str
    driver: str
    width: int
    height: int
    band_count: int
    dtype: str
    nodata: Optional[float]
    crs_info: CRSInfo
    geotransform: Optional[GeoTransformInfo]
    pixel_resolution: Tuple[float, float]
    bounds: Tuple[float, float, float, float]
    overviews: List[int]
    tags: Dict[str, Any]


class RasterDataset:
    """Memory-efficient handle to a raster file supporting windowed reads without altering originals."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"Raster file not found: {self.path}")
        self.metadata = self._read_metadata()

    def _read_metadata(self) -> RasterMetadata:
        if HAS_RASTERIO:
            return self._read_metadata_rasterio()
        return self._read_metadata_fallback()

    def _read_metadata_rasterio(self) -> RasterMetadata:
        with rasterio.open(self.path) as src:
            crs_wkt = src.crs.to_wkt() if src.crs else None
            crs_info = CRSManager.inspect_crs(crs_wkt)
            has_gt = src.transform is not None and not src.transform.is_identity
            gt = None
            if has_gt or crs_info.is_georeferenced:
                t = src.transform
                gt = GeoTransformInfo(
                    origin_x=float(t.c),
                    pixel_width=float(t.a),
                    row_rotation=float(t.b),
                    origin_y=float(t.f),
                    col_rotation=float(t.d),
                    pixel_height=float(t.e),
                )
            px_res = gt.pixel_size if gt else (1.0, 1.0)
            b = src.bounds
            bounds = (float(b.left), float(b.bottom), float(b.right), float(b.top))
            overviews = list(src.overviews(1)) if src.count >= 1 else []
            return RasterMetadata(
                path=str(self.path),
                driver=str(src.driver),
                width=int(src.width),
                height=int(src.height),
                band_count=int(src.count),
                dtype=str(src.dtypes[0]),
                nodata=float(src.nodata) if src.nodata is not None else None,
                crs_info=crs_info,
                geotransform=gt,
                pixel_resolution=px_res,
                bounds=bounds,
                overviews=overviews,
                tags=dict(src.tags()),
            )

    def _read_metadata_fallback(self) -> RasterMetadata:
        # Check optional sidecar .svai_geo.json or world file (.tfw / .jgw)
        sidecar_crs, sidecar_gt, sidecar_nodata, sidecar_tags = self._read_sidecar_geo()
        with Image.open(self.path) as img:
            w, h = img.size
            arr_sample = np.array(img.crop((0, 0, min(4, w), min(4, h))))
            if arr_sample.ndim == 2:
                bands = 1
            else:
                bands = int(arr_sample.shape[2])
            dtype = str(arr_sample.dtype)
            driver = img.format or self.path.suffix.lstrip(".").upper()
            tags: Dict[str, Any] = dict(sidecar_tags)
            if hasattr(img, "tag_v2") and img.tag_v2:
                for k, v in img.tag_v2.items():
                    tags[f"tiff_tag_{k}"] = str(v)[:200]

        crs_info = CRSManager.inspect_crs(sidecar_crs)
        px_res = sidecar_gt.pixel_size if sidecar_gt else (1.0, 1.0)
        if sidecar_gt:
            x0, y0 = sidecar_gt.pixel_to_map(0, 0)
            x1, y1 = sidecar_gt.pixel_to_map(w, h)
            bounds = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
        else:
            bounds = (0.0, 0.0, float(w), float(h))

        return RasterMetadata(
            path=str(self.path),
            driver=driver,
            width=w,
            height=h,
            band_count=bands,
            dtype=dtype,
            nodata=sidecar_nodata,
            crs_info=crs_info,
            geotransform=sidecar_gt,
            pixel_resolution=px_res,
            bounds=bounds,
            overviews=[],
            tags=tags,
        )

    def _read_sidecar_geo(
        self,
    ) -> Tuple[Optional[str], Optional[GeoTransformInfo], Optional[float], Dict[str, Any]]:
        meta_json = self.path.with_suffix(self.path.suffix + ".geo.json")
        if meta_json.exists():
            try:
                data = json.loads(meta_json.read_text(encoding="utf-8"))
                gt_vals = data.get("geotransform")
                gt = GeoTransformInfo(*gt_vals) if gt_vals and len(gt_vals) == 6 else None
                return data.get("crs"), gt, data.get("nodata"), data.get("tags", {})
            except Exception as exc:
                logger.warning("Failed reading geo sidecar %s: %s", meta_json, exc)

        # Standard world file (.tfw, .tifw, .jgw)
        for ext in (".tfw", ".tifw", ".jgw", ".wld"):
            wf = self.path.with_suffix(ext)
            if wf.exists():
                try:
                    vals = [float(x.strip()) for x in wf.read_text(encoding="utf-8").splitlines() if x.strip()]
                    if len(vals) == 6:
                        gt = GeoTransformInfo(
                            origin_x=vals[4],
                            pixel_width=vals[0],
                            row_rotation=vals[2],
                            origin_y=vals[5],
                            col_rotation=vals[1],
                            pixel_height=vals[3],
                        )
                        return None, gt, None, {}
                except Exception:
                    pass
        return None, None, None, {}

    def read_window(
        self,
        x_off: int = 0,
        y_off: int = 0,
        width: Optional[int] = None,
        height: Optional[int] = None,
        bands: Optional[List[int]] = None,
        out_shape: Optional[Tuple[int, int]] = None,
    ) -> np.ndarray:
        """Read a spatial window as (bands, H, W) array without loading full raster unnecessarily."""
        w = self.metadata.width - x_off if width is None else min(width, self.metadata.width - x_off)
        h = self.metadata.height - y_off if height is None else min(height, self.metadata.height - y_off)
        if w <= 0 or h <= 0:
            raise ValueError("Requested raster window is out of bounds or empty.")

        if HAS_RASTERIO:
            with rasterio.open(self.path) as src:
                win = Window(x_off, y_off, w, h)
                indexes = bands if bands else list(range(1, src.count + 1))
                if out_shape:
                    arr = src.read(
                        indexes,
                        window=win,
                        out_shape=(len(indexes), out_shape[0], out_shape[1]),
                        resampling=Resampling.bilinear,
                    )
                else:
                    arr = src.read(indexes, window=win)
                return arr

        with Image.open(self.path) as img:
            cropped = img.crop((x_off, y_off, x_off + w, y_off + h))
            if out_shape:
                cropped = cropped.resize((out_shape[1], out_shape[0]), Image.BILINEAR)
            arr = np.array(cropped)

        if arr.ndim == 2:
            arr = arr[np.newaxis, :, :]
        else:
            arr = np.transpose(arr, (2, 0, 1))

        if bands:
            zero_idx = [b - 1 for b in bands if 1 <= b <= arr.shape[0]]
            arr = arr[zero_idx, :, :]
        return arr

    def read_overview(self, max_dim: int = 1024, bands: Optional[List[int]] = None) -> np.ndarray:
        """Memory-efficient preview read scaled to fit max_dim without altering source."""
        w, h = self.metadata.width, self.metadata.height
        scale = min(1.0, max_dim / max(w, h))
        out_h = max(1, int(round(h * scale)))
        out_w = max(1, int(round(w * scale)))
        return self.read_window(0, 0, w, h, bands=bands, out_shape=(out_h, out_w))

    def inspect_pixel(self, col: int, row: int) -> Dict[str, Any]:
        if col < 0 or col >= self.metadata.width or row < 0 or row >= self.metadata.height:
            raise IndexError(f"Pixel ({col}, {row}) outside raster ({self.metadata.width}x{self.metadata.height}).")
        vals = self.read_window(col, row, 1, 1)[:, 0, 0]
        map_coords = (
            self.metadata.geotransform.pixel_to_map(col + 0.5, row + 0.5)
            if self.metadata.geotransform
            else None
        )
        return {
            "pixel_col": col,
            "pixel_row": row,
            "band_values": [float(v) for v in vals],
            "is_georeferenced": self.metadata.crs_info.is_georeferenced,
            "map_coordinates": map_coords,
            "crs": self.metadata.crs_info.epsg_code or self.metadata.crs_info.name,
        }

    @staticmethod
    def write_raster(
        array: np.ndarray,
        output_path: str | Path,
        geotransform: Optional[GeoTransformInfo] = None,
        crs_wkt: Optional[str] = None,
        nodata: Optional[float] = None,
        tags: Optional[Dict[str, Any]] = None,
        build_overviews: bool = False,
    ) -> Path:
        """Write (bands, H, W) or (H, W) array to GeoTIFF/TIFF/PNG/JPEG cleanly."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        arr = array[np.newaxis, :, :] if array.ndim == 2 else array
        bands, height, width = arr.shape
        ext = out.suffix.lower()

        if HAS_RASTERIO and ext in {".tif", ".tiff"}:
            transform = (
                Affine(
                    geotransform.pixel_width,
                    geotransform.row_rotation,
                    geotransform.origin_x,
                    geotransform.col_rotation,
                    geotransform.pixel_height,
                    geotransform.origin_y,
                )
                if geotransform
                else None
            )
            profile = {
                "driver": "GTiff",
                "height": height,
                "width": width,
                "count": bands,
                "dtype": str(arr.dtype),
                "tiled": True,
                "compress": "deflate",
                "nodata": nodata,
            }
            if transform is not None:
                profile["transform"] = transform
            if crs_wkt:
                profile["crs"] = crs_wkt
            with rasterio.open(out, "w", **profile) as dst:
                dst.write(arr)
                if tags:
                    dst.update_tags(**{str(k): str(v) for k, v in tags.items()})
                if build_overviews and max(width, height) >= 512:
                    dst.build_overviews([2, 4, 8], Resampling.average)
                    dst.update_tags(ns="rio_overview", resampling="average")
            return out

        # Fallback writer via Pillow / OpenCV + geo sidecar if GeoTIFF metadata present
        if bands == 1:
            band0 = arr[0]
            if ext in {".tif", ".tiff"} and band0.dtype in (np.float32, np.float64, np.uint16, np.int16):
                Image.fromarray(band0.astype(np.float32) if band0.dtype == np.float64 else band0).save(out)
            else:
                norm = _to_uint8(band0)
                Image.fromarray(norm, mode="L").save(out)
        else:
            rgb = np.transpose(arr[:3], (1, 2, 0))
            Image.fromarray(_to_uint8(rgb), mode="RGB").save(out)

        if ext in {".tif", ".tiff"} and (geotransform or crs_wkt or nodata is not None or tags):
            sidecar = out.with_suffix(out.suffix + ".geo.json")
            sidecar.write_text(
                json.dumps(
                    {
                        "crs": crs_wkt,
                        "geotransform": list(geotransform.to_tuple()) if geotransform else None,
                        "nodata": nodata,
                        "tags": tags or {},
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        return out


def _to_uint8(arr: np.ndarray) -> np.ndarray:
    if arr.dtype == np.uint8:
        return arr
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return np.zeros_like(arr, dtype=np.uint8)
    lo, hi = float(np.min(finite)), float(np.max(finite))
    if hi - lo < 1e-9:
        return np.zeros_like(arr, dtype=np.uint8)
    scaled = np.clip((arr - lo) / (hi - lo) * 255.0, 0, 255)
    return scaled.astype(np.uint8)
