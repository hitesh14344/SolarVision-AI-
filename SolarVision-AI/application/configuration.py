"""Application-wide configuration and defaults for SolarVision AI."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional


@dataclass
class AppConfig:
    app_name: str = "SolarVision AI"
    app_subtitle: str = "Professional Geospatial Intelligence Platform"
    version: str = "1.0.0"
    theme: str = "dark_gis"
    default_colormap: str = "ironbow"
    autosave_interval_sec: int = 180
    default_tile_size: int = 640
    default_tile_overlap: int = 64
    default_z_threshold: float = 3.2
    prefer_gpu: bool = True
    max_workers: int = 4
    qgis_prefix_path: str = ""

    @classmethod
    def config_file(cls) -> Path:
        base = Path.home() / ".solarvision_ai"
        base.mkdir(parents=True, exist_ok=True)
        return base / "config.json"

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "AppConfig":
        target = path or cls.config_file()
        if not target.exists():
            cfg = cls()
            cfg.save(target)
            return cfg
        try:
            data = json.loads(target.read_text(encoding="utf-8"))
            valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
            return cls(**valid)
        except Exception:
            return cls()

    def save(self, path: Optional[Path] = None) -> Path:
        target = path or self.config_file()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        return target
