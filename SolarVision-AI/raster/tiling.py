"""Tile generator for memory-safe windowed raster and AI processing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, List


@dataclass(frozen=True)
class TileWindow:
    tile_index: int
    row_idx: int
    col_idx: int
    x_off: int
    y_off: int
    width: int
    height: int
    overlap: int


def generate_tile_windows(
    raster_width: int,
    raster_height: int,
    tile_size: int = 512,
    overlap: int = 64,
) -> List[TileWindow]:
    """Compute overlapping tile windows covering the full raster without out-of-bounds reads."""
    if raster_width <= 0 or raster_height <= 0:
        raise ValueError("Raster dimensions must be positive.")
    if tile_size <= 0:
        raise ValueError("tile_size must be positive.")
    overlap = max(0, min(overlap, tile_size // 2))
    step = max(1, tile_size - overlap)

    windows: List[TileWindow] = []
    idx = 0
    row_i = 0
    y = 0
    while y < raster_height:
        h = min(tile_size, raster_height - y)
        col_i = 0
        x = 0
        while x < raster_width:
            w = min(tile_size, raster_width - x)
            windows.append(
                TileWindow(
                    tile_index=idx,
                    row_idx=row_i,
                    col_idx=col_i,
                    x_off=x,
                    y_off=y,
                    width=w,
                    height=h,
                    overlap=overlap,
                )
            )
            idx += 1
            col_i += 1
            if x + w >= raster_width:
                break
            x += step
        row_i += 1
        if y + h >= raster_height:
            break
        y += step
    return windows


def iter_tile_windows(
    raster_width: int,
    raster_height: int,
    tile_size: int = 512,
    overlap: int = 64,
) -> Iterator[TileWindow]:
    yield from generate_tile_windows(raster_width, raster_height, tile_size, overlap)
