"""Raster analysis engine: statistics, histogram, calculator, clip, reclassify, mask, resample, export."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from core.logging_system import get_logger
from gis.crs_manager import GeoTransformInfo
from raster.raster_io import RasterDataset
from raster.tiling import generate_tile_windows

logger = get_logger("raster_ops")

SAFE_MATH_NAMESPACE = {
    "np": np,
    "abs": np.abs,
    "sqrt": np.sqrt,
    "log": np.log,
    "log10": np.log10,
    "exp": np.exp,
    "clip": np.clip,
    "where": np.where,
    "minimum": np.minimum,
    "maximum": np.maximum,
}


class RasterOps:
    """Non-destructive raster processing operations (always writes to new output files)."""

    @staticmethod
    def compute_statistics(
        dataset: RasterDataset,
        band: int = 1,
        tile_size: int = 1024,
    ) -> Dict[str, Any]:
        """Compute band statistics tile-by-tile without loading entire raster into memory."""
        nodata = dataset.metadata.nodata
        windows = generate_tile_windows(
            dataset.metadata.width, dataset.metadata.height, tile_size=tile_size, overlap=0
        )
        total_count = 0
        running_sum = 0.0
        running_sq = 0.0
        min_val = float("inf")
        max_val = float("-inf")
        samples: List[np.ndarray] = []

        for w in windows:
            tile = dataset.read_window(w.x_off, w.y_off, w.width, w.height, bands=[band])[0].astype(np.float64)
            valid = np.isfinite(tile)
            if nodata is not None:
                valid &= tile != nodata
            vals = tile[valid]
            if vals.size == 0:
                continue
            total_count += int(vals.size)
            running_sum += float(np.sum(vals))
            running_sq += float(np.sum(vals * vals))
            min_val = min(min_val, float(np.min(vals)))
            max_val = max(max_val, float(np.max(vals)))
            # Subsample for percentiles
            step = max(1, vals.size // 2000)
            samples.append(vals[::step])

        if total_count == 0:
            return {"band": band, "valid_pixels": 0, "min": None, "max": None, "mean": None, "std": None}

        mean = running_sum / total_count
        var = max(0.0, (running_sq / total_count) - (mean * mean))
        std = float(np.sqrt(var))
        all_samp = np.concatenate(samples) if samples else np.array([mean])
        p2, p50, p98 = np.percentile(all_samp, [2, 50, 98])
        return {
            "band": band,
            "valid_pixels": total_count,
            "min": round(min_val, 6),
            "max": round(max_val, 6),
            "mean": round(mean, 6),
            "std": round(std, 6),
            "p2": round(float(p2), 6),
            "median": round(float(p50), 6),
            "p98": round(float(p98), 6),
        }

    @staticmethod
    def compute_histogram(
        dataset: RasterDataset, band: int = 1, bins: int = 64
    ) -> Tuple[np.ndarray, np.ndarray]:
        arr = dataset.read_overview(max_dim=1024, bands=[band])[0].astype(np.float64)
        valid = np.isfinite(arr)
        if dataset.metadata.nodata is not None:
            valid &= arr != dataset.metadata.nodata
        vals = arr[valid]
        if vals.size == 0:
            return np.zeros(bins, dtype=np.int64), np.linspace(0, 1, bins + 1)
        counts, edges = np.histogram(vals, bins=bins)
        return counts, edges

    @staticmethod
    def raster_calculator(
        dataset: RasterDataset,
        expression: str,
        output_path: str | Path,
        progress_cb: Optional[Callable[[int, str], None]] = None,
    ) -> Path:
        """Evaluate safe band expression such as '(B1 - B2) / (B1 + B2 + 1e-6)' or 'B1 * 0.04 - 273.15'."""
        arr = dataset.read_window(0, 0, dataset.metadata.width, dataset.metadata.height).astype(np.float32)
        env = dict(SAFE_MATH_NAMESPACE)
        for idx in range(arr.shape[0]):
            env[f"B{idx + 1}"] = arr[idx]
        if progress_cb:
            progress_cb(40, "Evaluating raster expression")
        result = eval(expression, {"__builtins__": {}}, env)  # noqa: S307 - restricted math env
        res_arr = np.asarray(result, dtype=np.float32)
        if progress_cb:
            progress_cb(85, "Writing calculated raster")
        return RasterDataset.write_raster(
            res_arr,
            output_path,
            geotransform=dataset.metadata.geotransform,
            crs_wkt=dataset.metadata.crs_info.wkt or None,
            nodata=dataset.metadata.nodata,
            tags={"expression": expression},
        )

    @staticmethod
    def clip_by_pixel_bounds(
        dataset: RasterDataset,
        x_min: int,
        y_min: int,
        x_max: int,
        y_max: int,
        output_path: str | Path,
    ) -> Path:
        x0 = max(0, int(x_min))
        y0 = max(0, int(y_min))
        x1 = min(dataset.metadata.width, int(x_max))
        y1 = min(dataset.metadata.height, int(y_max))
        if x1 <= x0 or y1 <= y0:
            raise ValueError("Invalid clip bounds.")
        arr = dataset.read_window(x0, y0, x1 - x0, y1 - y0)
        gt = dataset.metadata.geotransform
        new_gt = None
        if gt is not None:
            nx, ny = gt.pixel_to_map(x0, y0)
            new_gt = GeoTransformInfo(
                origin_x=nx,
                pixel_width=gt.pixel_width,
                row_rotation=gt.row_rotation,
                origin_y=ny,
                col_rotation=gt.col_rotation,
                pixel_height=gt.pixel_height,
            )
        return RasterDataset.write_raster(
            arr,
            output_path,
            geotransform=new_gt,
            crs_wkt=dataset.metadata.crs_info.wkt or None,
            nodata=dataset.metadata.nodata,
        )

    @staticmethod
    def reclassify(
        dataset: RasterDataset,
        ranges: List[Tuple[float, float, int]],
        output_path: str | Path,
        band: int = 1,
        default_value: int = 0,
    ) -> Path:
        arr = dataset.read_window(0, 0, dataset.metadata.width, dataset.metadata.height, bands=[band])[0]
        out = np.full(arr.shape, default_value, dtype=np.int16)
        for lo, hi, cls_val in ranges:
            mask = (arr >= lo) & (arr <= hi)
            out[mask] = int(cls_val)
        return RasterDataset.write_raster(
            out,
            output_path,
            geotransform=dataset.metadata.geotransform,
            crs_wkt=dataset.metadata.crs_info.wkt or None,
            nodata=-9999,
        )

    @staticmethod
    def mask_raster(
        dataset: RasterDataset,
        binary_mask: np.ndarray,
        output_path: str | Path,
        nodata_value: float = 0.0,
    ) -> Path:
        arr = dataset.read_window(0, 0, dataset.metadata.width, dataset.metadata.height).astype(np.float32)
        if binary_mask.shape != (dataset.metadata.height, dataset.metadata.width):
            raise ValueError("Mask dimensions must match raster height and width.")
        keep = binary_mask.astype(bool)
        for b in range(arr.shape[0]):
            arr[b][~keep] = nodata_value
        return RasterDataset.write_raster(
            arr,
            output_path,
            geotransform=dataset.metadata.geotransform,
            crs_wkt=dataset.metadata.crs_info.wkt or None,
            nodata=nodata_value,
        )

    @staticmethod
    def resample(
        dataset: RasterDataset,
        scale_factor: float,
        output_path: str | Path,
        method: str = "bilinear",
    ) -> Path:
        """Explicitly resamples a raster to a NEW output file (never modifies source)."""
        if scale_factor <= 0:
            raise ValueError("scale_factor must be > 0.")
        arr = dataset.read_window(0, 0, dataset.metadata.width, dataset.metadata.height)
        new_w = max(1, int(round(dataset.metadata.width * scale_factor)))
        new_h = max(1, int(round(dataset.metadata.height * scale_factor)))
        interp_map = {
            "nearest": cv2.INTER_NEAREST,
            "bilinear": cv2.INTER_LINEAR,
            "cubic": cv2.INTER_CUBIC,
        }
        interp = interp_map.get(method.lower(), cv2.INTER_LINEAR)
        out_bands = [
            cv2.resize(arr[b], (new_w, new_h), interpolation=interp)
            for b in range(arr.shape[0])
        ]
        out_arr = np.stack(out_bands, axis=0)
        gt = dataset.metadata.geotransform
        new_gt = None
        if gt is not None:
            new_gt = GeoTransformInfo(
                origin_x=gt.origin_x,
                pixel_width=gt.pixel_width / scale_factor,
                row_rotation=gt.row_rotation / scale_factor,
                origin_y=gt.origin_y,
                col_rotation=gt.col_rotation / scale_factor,
                pixel_height=gt.pixel_height / scale_factor,
            )
        return RasterDataset.write_raster(
            out_arr,
            output_path,
            geotransform=new_gt,
            crs_wkt=dataset.metadata.crs_info.wkt or None,
            nodata=dataset.metadata.nodata,
        )
