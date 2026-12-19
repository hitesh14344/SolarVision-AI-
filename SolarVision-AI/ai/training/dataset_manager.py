"""Dataset annotation manager and human-in-the-loop corrected annotation exporter for YOLO-seg training."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import yaml

from ai.schema import ALL_FAULT_CLASSES, FaultDetection
from core.logging_system import get_logger

logger = get_logger("dataset_manager")


class DatasetManager:
    """Builds and updates YOLO segmentation/detection datasets from verified & corrected annotations."""

    def __init__(self, dataset_root: str | Path, classes: List[str] | None = None) -> None:
        self.root = Path(dataset_root)
        self.classes = list(classes) if classes else list(ALL_FAULT_CLASSES)
        self.class_to_id = {c: i for i, c in enumerate(self.classes)}

    def initialize_structure(self) -> Path:
        for split in ("train", "val"):
            (self.root / "images" / split).mkdir(parents=True, exist_ok=True)
            (self.root / "labels" / split).mkdir(parents=True, exist_ok=True)
        yaml_path = self.root / "data.yaml"
        data_cfg = {
            "path": str(self.root.resolve()),
            "train": "images/train",
            "val": "images/val",
            "names": {i: name for i, name in enumerate(self.classes)},
        }
        yaml_path.write_text(yaml.safe_dump(data_cfg, sort_keys=False), encoding="utf-8")
        return yaml_path

    def save_annotated_sample(
        self,
        sample_name: str,
        image_rgb: np.ndarray,
        annotations: List[Dict[str, Any]],
        split: str = "train",
    ) -> Tuple[Path, Path]:
        """Save image + normalized YOLO label file (supports both bbox and polygon segmentation)."""
        self.initialize_structure()
        h, w = image_rgb.shape[:2]
        img_out = self.root / "images" / split / f"{sample_name}.png"
        lbl_out = self.root / "labels" / split / f"{sample_name}.txt"

        bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR) if image_rgb.ndim == 3 else image_rgb
        cv2.imwrite(str(img_out), bgr)

        lines: List[str] = []
        for ann in annotations:
            cls_name = ann.get("fault_type") or ann.get("class_name")
            if cls_name not in self.class_to_id:
                continue
            cls_id = self.class_to_id[cls_name]
            poly = ann.get("polygon_px")
            if poly and len(poly) >= 3:
                coords = " ".join(
                    f"{max(0.0, min(1.0, x / w)):.6f} {max(0.0, min(1.0, y / h)):.6f}"
                    for x, y in poly
                )
                lines.append(f"{cls_id} {coords}")
            elif "bbox_px" in ann:
                x, y, bw, bh = ann["bbox_px"]
                cx = max(0.0, min(1.0, (x + bw / 2.0) / w))
                cy = max(0.0, min(1.0, (y + bh / 2.0) / h))
                nw = max(0.0, min(1.0, bw / w))
                nh = max(0.0, min(1.0, bh / h))
                lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

        lbl_out.write_text("\n".join(lines), encoding="utf-8")
        logger.info("Saved %d annotations to %s", len(lines), lbl_out)
        return img_out, lbl_out

    def export_corrected_detections(
        self,
        sample_name: str,
        image_rgb: np.ndarray,
        detections: List[FaultDetection],
        split: str = "train",
    ) -> Tuple[Path, Path]:
        """Export user-verified or manually corrected detections for active-learning retraining."""
        usable = [
            {
                "fault_type": d.fault_type,
                "bbox_px": d.bbox_px,
            }
            for d in detections
            if d.verified_status in {"VERIFIED", "CORRECTED"}
        ]
        return self.save_annotated_sample(sample_name, image_rgb, usable, split=split)

    def summarize_dataset(self) -> Dict[str, Any]:
        counts = {"train_images": 0, "val_images": 0, "class_instances": {c: 0 for c in self.classes}}
        for split in ("train", "val"):
            img_dir = self.root / "images" / split
            lbl_dir = self.root / "labels" / split
            if img_dir.exists():
                counts[f"{split}_images"] = len([p for p in img_dir.iterdir() if p.is_file()])
            if lbl_dir.exists():
                for lf in lbl_dir.glob("*.txt"):
                    for line in lf.read_text(encoding="utf-8").splitlines():
                        parts = line.strip().split()
                        if not parts:
                            continue
                        cid = int(parts[0])
                        if 0 <= cid < len(self.classes):
                            counts["class_instances"][self.classes[cid]] += 1
        return counts
