"""YOLO segmentation/detection engine with strict trained-model validation and CPU/GPU handling."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from ai.models.model_registry import ModelRegistry, ModelVersionRecord
from core.logging_system import get_logger

logger = get_logger("yolo_segmenter")


class UntrainedModelError(RuntimeError):
    """Raised when attempting production inference with an untrained or unverified model."""


class YoloSegmenter:
    """Wraps Ultralytics YOLO segmentation/detection models with GTX 1650 GPU / CPU fallback."""

    def __init__(self, registry: Optional[ModelRegistry] = None) -> None:
        self.registry = registry
        self._model = None
        self._active_version: Optional[ModelVersionRecord] = None

    @staticmethod
    def is_backend_available() -> bool:
        try:
            import torch  # noqa: F401
            import ultralytics  # noqa: F401

            return True
        except Exception:
            return False

    @staticmethod
    def select_device(prefer_gpu: bool = True) -> str:
        if prefer_gpu:
            try:
                import torch  # type: ignore

                if torch.cuda.is_available():
                    return "cuda:0"
            except Exception:
                pass
        return "cpu"

    def load_model(self, version_id: str, allow_untrained: bool = False) -> ModelVersionRecord:
        if self.registry is None:
            raise RuntimeError("No ModelRegistry configured.")
        rec = self.registry.get_model(version_id)
        if rec is None:
            raise KeyError(f"Model version '{version_id}' not found in registry.")
        if not rec.is_trained and not allow_untrained:
            raise UntrainedModelError(
                f"Model '{version_id}' is NOT trained on solar thermal data. "
                "Train and validate the model first before running production AI inference."
            )
        weights = Path(rec.weights_path)
        if not weights.exists():
            raise FileNotFoundError(f"Model weights file missing: {weights}")

        if not self.is_backend_available():
            raise RuntimeError(
                "PyTorch / Ultralytics YOLO is not installed in the active Python environment. "
                "Install dependencies from requirements.txt or use the thermal heuristic inspection engine."
            )

        from ultralytics import YOLO  # type: ignore

        self._model = YOLO(str(weights))
        self._active_version = rec
        logger.info("Loaded YOLO model '%s' from %s", version_id, weights)
        return rec

    def predict_tile(
        self,
        tile_rgb: np.ndarray,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        prefer_gpu: bool = True,
    ) -> List[Dict[str, Any]]:
        if self._model is None or self._active_version is None:
            raise RuntimeError("No trained YOLO model loaded. Call load_model() first.")
        device = self.select_device(prefer_gpu=prefer_gpu)
        results = self._model.predict(
            source=tile_rgb,
            conf=conf_threshold,
            iou=iou_threshold,
            device=device,
            verbose=False,
        )
        detections: List[Dict[str, Any]] = []
        for res in results:
            boxes = res.boxes
            masks = getattr(res, "masks", None)
            if boxes is None:
                continue
            for i in range(len(boxes)):
                cls_id = int(boxes.cls[i].item())
                conf = float(boxes.conf[i].item())
                xyxy = [float(v) for v in boxes.xyxy[i].tolist()]
                cls_name = (
                    self._active_version.classes[cls_id]
                    if 0 <= cls_id < len(self._active_version.classes)
                    else str(cls_id)
                )
                polygon = []
                if masks is not None and masks.xy is not None and i < len(masks.xy):
                    polygon = [(float(x), float(y)) for x, y in masks.xy[i]]
                detections.append(
                    {
                        "class_name": cls_name,
                        "confidence": round(conf, 4),
                        "bbox_xyxy": xyxy,
                        "polygon_px": polygon,
                        "model_version": self._active_version.version_id,
                    }
                )
        return detections
