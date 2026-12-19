"""Automatic and manual solar panel numbering (U1..U20, D1..D20, and custom conventions) with duplicate detection."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from ai.schema import PanelRecord
from core.logging_system import get_logger

logger = get_logger("panel_numbering")


@dataclass
class NamingConvention:
    row_prefixes: List[str]  # e.g. ["U", "D"] for Upper/Down strings, or ["A", "B", "C"]
    start_index: int = 1
    separator: str = ""
    zero_pad: int = 0  # 0 => U1, 2 => U01
    sort_left_to_right: bool = True
    sort_top_to_bottom: bool = True


DEFAULT_UD_CONVENTION = NamingConvention(row_prefixes=["U", "D"], start_index=1)


class PanelNumberingEngine:
    """Assigns, validates, renames, and deduplicates solar panel IDs."""

    @staticmethod
    def auto_number_panels(
        panels: List[PanelRecord],
        convention: Optional[NamingConvention] = None,
        row_tolerance_ratio: float = 0.55,
    ) -> List[PanelRecord]:
        """Cluster panels into spatial rows and assign IDs like U1..U20, D1..D20 or custom prefixes."""
        if not panels:
            return panels
        conv = convention or DEFAULT_UD_CONVENTION

        # Estimate typical panel height from polygon_px
        heights = []
        for p in panels:
            ys = [pt[1] for pt in p.polygon_px] if p.polygon_px else [p.centroid_y]
            heights.append(max(1.0, max(ys) - min(ys)))
        median_h = float(np.median(heights)) if heights else 20.0
        row_tol = max(5.0, median_h * row_tolerance_ratio)

        # Sort by pixel Y (top-to-bottom or bottom-to-top)
        def _px_center(p: PanelRecord) -> Tuple[float, float]:
            if p.polygon_px:
                xs = [pt[0] for pt in p.polygon_px]
                ys = [pt[1] for pt in p.polygon_px]
                return (float(np.mean(xs)), float(np.mean(ys)))
            return (p.centroid_x, p.centroid_y)

        ordered = sorted(
            panels,
            key=lambda p: _px_center(p)[1],
            reverse=not conv.sort_top_to_bottom,
        )

        rows: List[List[PanelRecord]] = []
        row_ys: List[float] = []
        for p in ordered:
            _, py = _px_center(p)
            placed = False
            for idx, ry in enumerate(row_ys):
                if abs(py - ry) <= row_tol:
                    rows[idx].append(p)
                    row_ys[idx] = float(np.mean([_px_center(m)[1] for m in rows[idx]]))
                    placed = True
                    break
            if not placed:
                rows.append([p])
                row_ys.append(py)

        # Assign prefixes per row and sequential column numbers
        for r_idx, row_panels in enumerate(rows):
            row_panels.sort(
                key=lambda p: _px_center(p)[0],
                reverse=not conv.sort_left_to_right,
            )
            if r_idx < len(conv.row_prefixes):
                prefix = conv.row_prefixes[r_idx]
            else:
                prefix = f"R{r_idx + 1}"

            for c_idx, p in enumerate(row_panels):
                num = conv.start_index + c_idx
                num_str = str(num).zfill(conv.zero_pad) if conv.zero_pad > 0 else str(num)
                p.row_group = prefix
                p.column_index = num
                p.panel_no = f"{prefix}{conv.separator}{num_str}"

        logger.info("Auto-numbered %d panels across %d rows", len(panels), len(rows))
        return panels

    @staticmethod
    def rename_panel(panels: List[PanelRecord], panel_id: str, new_panel_no: str) -> PanelRecord:
        clean = new_panel_no.strip()
        if not clean:
            raise ValueError("Panel number cannot be empty.")
        target = next((p for p in panels if p.panel_id == panel_id), None)
        if target is None:
            raise KeyError(f"Panel '{panel_id}' not found.")
        target.panel_no = clean
        return target

    @staticmethod
    def find_duplicates(panels: List[PanelRecord]) -> Dict[str, List[str]]:
        """Return mapping of duplicate panel_no -> list of panel_ids."""
        counts = Counter(p.panel_no for p in panels)
        dups: Dict[str, List[str]] = {}
        for pno, cnt in counts.items():
            if cnt > 1:
                dups[pno] = [p.panel_id for p in panels if p.panel_no == pno]
        return dups

    @staticmethod
    def edit_panel_attributes(
        panels: List[PanelRecord], panel_id: str, updates: Dict[str, object]
    ) -> PanelRecord:
        target = next((p for p in panels if p.panel_id == panel_id), None)
        if target is None:
            raise KeyError(f"Panel '{panel_id}' not found.")
        target.attributes.update(updates)
        return target
