"""Model version registry enforcing trained-model governance (never treats untrained models as production-ready)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from core.logging_system import get_logger

logger = get_logger("model_registry")


@dataclass
class ModelVersionRecord:
    version_id: str
    architecture: str
    weights_path: str
    is_trained: bool
    classes: List[str]
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    dataset_summary: str = ""
    metrics: Dict[str, float] = field(default_factory=dict)
    notes: str = ""


class ModelRegistry:
    """Tracks local YOLO/segmentation model versions, training status, and evaluation metrics."""

    def __init__(self, registry_dir: str | Path) -> None:
        self.registry_dir = Path(registry_dir)
        self.registry_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.registry_dir / "model_registry.json"
        self._records: Dict[str, ModelVersionRecord] = {}
        self._load()

    def _load(self) -> None:
        if not self.manifest_path.exists():
            return
        try:
            raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            for item in raw.get("models", []):
                rec = ModelVersionRecord(**item)
                self._records[rec.version_id] = rec
        except Exception as exc:
            logger.warning("Failed to load model registry: %s", exc)

    def _save(self) -> None:
        payload = {"models": [asdict(r) for r in self._records.values()]}
        self.manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def register_model(
        self,
        version_id: str,
        architecture: str,
        weights_path: str | Path,
        is_trained: bool,
        classes: List[str],
        dataset_summary: str = "",
        metrics: Optional[Dict[str, float]] = None,
        notes: str = "",
    ) -> ModelVersionRecord:
        rec = ModelVersionRecord(
            version_id=version_id,
            architecture=architecture,
            weights_path=str(weights_path),
            is_trained=bool(is_trained),
            classes=list(classes),
            dataset_summary=dataset_summary,
            metrics=dict(metrics or {}),
            notes=notes,
        )
        self._records[version_id] = rec
        self._save()
        logger.info("Registered AI model version '%s' (trained=%s)", version_id, is_trained)
        return rec

    def get_model(self, version_id: str) -> Optional[ModelVersionRecord]:
        return self._records.get(version_id)

    def list_models(self) -> List[ModelVersionRecord]:
        return list(self._records.values())

    def get_production_ready_models(self) -> List[ModelVersionRecord]:
        """Returns only models that are explicitly trained AND whose weights file exists."""
        ready = []
        for r in self._records.values():
            if r.is_trained and Path(r.weights_path).exists():
                ready.append(r)
        return ready
