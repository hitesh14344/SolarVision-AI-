"""Model training configuration and Ultralytics YOLO-seg training workflow."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from ai.models.model_registry import ModelRegistry
from ai.schema import ALL_FAULT_CLASSES
from core.logging_system import get_logger

logger = get_logger("ai_trainer")


@dataclass
class TrainingConfig:
    data_yaml: str
    base_model: str = "yolov8n-seg.pt"
    epochs: int = 50
    imgsz: int = 640
    batch: int = 4  # GTX 1650 4GB VRAM safe default
    device: str = "auto"
    project_dir: str = "runs/solarvision_train"
    run_name: str = "solar_fault_v1"
    patience: int = 15


class SolarModelTrainer:
    """Validates dataset config and runs YOLO segmentation training with registry versioning."""

    def __init__(self, registry: ModelRegistry) -> None:
        self.registry = registry

    def validate_config(self, config: TrainingConfig) -> Dict[str, Any]:
        yaml_path = Path(config.data_yaml)
        if not yaml_path.exists():
            raise FileNotFoundError(f"Dataset YAML not found: {yaml_path}")
        if config.epochs < 1 or config.imgsz < 128 or config.batch < 1:
            raise ValueError("Invalid training hyperparameters (epochs, imgsz, or batch).")
        return {"valid": True, "config": asdict(config)}

    def train(
        self,
        config: TrainingConfig,
        version_id: str,
        progress_cb: Optional[Callable[[int, str], None]] = None,
    ) -> Dict[str, Any]:
        self.validate_config(config)
        try:
            import torch  # type: ignore
            from ultralytics import YOLO  # type: ignore
        except Exception as exc:
            raise RuntimeError(
                "PyTorch and Ultralytics are required to train YOLO models. "
                "Install them in your QGIS/SolarVision Python environment via requirements.txt."
            ) from exc

        device = config.device
        if device == "auto":
            device = "0" if torch.cuda.is_available() else "cpu"

        if progress_cb:
            progress_cb(5, f"Starting YOLO training on device={device}")

        model = YOLO(config.base_model)
        results = model.train(
            data=config.data_yaml,
            epochs=config.epochs,
            imgsz=config.imgsz,
            batch=config.batch,
            device=device,
            project=config.project_dir,
            name=config.run_name,
            patience=config.patience,
            exist_ok=True,
        )

        best_weights = Path(config.project_dir) / config.run_name / "weights" / "best.pt"
        metrics: Dict[str, float] = {}
        if hasattr(results, "results_dict"):
            for k, v in results.results_dict.items():
                if isinstance(v, (int, float)):
                    metrics[str(k)] = round(float(v), 4)

        rec = self.registry.register_model(
            version_id=version_id,
            architecture=config.base_model,
            weights_path=str(best_weights),
            is_trained=best_weights.exists(),
            classes=list(ALL_FAULT_CLASSES),
            dataset_summary=config.data_yaml,
            metrics=metrics,
            notes=f"Trained for {config.epochs} epochs on {device}",
        )
        if progress_cb:
            progress_cb(100, f"Training finished; registered {version_id}")
        return {"version_id": rec.version_id, "weights_path": rec.weights_path, "metrics": metrics}
