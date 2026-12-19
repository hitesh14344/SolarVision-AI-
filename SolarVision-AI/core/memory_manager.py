"""System memory, GPU detection, and tile-budget management for GTX 1650 / 16 GB RAM class hardware."""

from __future__ import annotations

import gc
import os
from dataclasses import dataclass
from typing import Dict, Optional

from core.logging_system import get_logger

logger = get_logger("memory_manager")


@dataclass(frozen=True)
class HardwareProfile:
    total_ram_gb: float
    available_ram_gb: float
    cpu_count: int
    gpu_available: bool
    gpu_name: str
    gpu_vram_gb: float
    recommended_tile_size: int
    recommended_batch_size: int


class MemoryManager:
    """Monitors RAM/VRAM and computes safe tile and batch budgets."""

    def __init__(self, max_ram_fraction: float = 0.65) -> None:
        self.max_ram_fraction = max(0.2, min(0.85, max_ram_fraction))

    @staticmethod
    def _read_ram_bytes() -> tuple[int, int]:
        try:
            import psutil  # type: ignore

            vm = psutil.virtual_memory()
            return int(vm.total), int(vm.available)
        except Exception:
            pass

        # Linux /proc/meminfo fallback
        if os.path.exists("/proc/meminfo"):
            total_kb = 0
            avail_kb = 0
            with open("/proc/meminfo", "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemTotal:"):
                        total_kb = int(line.split()[1])
                    elif line.startswith("MemAvailable:"):
                        avail_kb = int(line.split()[1])
            if total_kb > 0:
                return total_kb * 1024, (avail_kb or total_kb // 2) * 1024

        # Conservative fallback (16 GB target spec)
        return 16 * (1024**3), 8 * (1024**3)

    @staticmethod
    def detect_gpu() -> tuple[bool, str, float]:
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                props = torch.cuda.get_device_properties(0)
                vram_gb = round(props.total_memory / (1024**3), 2)
                return True, props.name, vram_gb
        except Exception:
            pass
        return False, "CPU-Only (No CUDA device detected)", 0.0

    def get_hardware_profile(self) -> HardwareProfile:
        total_b, avail_b = self._read_ram_bytes()
        total_gb = round(total_b / (1024**3), 2)
        avail_gb = round(avail_b / (1024**3), 2)
        gpu_ok, gpu_name, vram_gb = self.detect_gpu()

        # Tuned for GTX 1650 (4 GB VRAM) + 16 GB RAM
        if gpu_ok and vram_gb >= 6.0:
            tile_size, batch_size = 1024, 4
        elif gpu_ok and vram_gb >= 3.5:
            tile_size, batch_size = 640, 2
        else:
            tile_size, batch_size = 512, 1

        return HardwareProfile(
            total_ram_gb=total_gb,
            available_ram_gb=avail_gb,
            cpu_count=os.cpu_count() or 4,
            gpu_available=gpu_ok,
            gpu_name=gpu_name,
            gpu_vram_gb=vram_gb,
            recommended_tile_size=tile_size,
            recommended_batch_size=batch_size,
        )

    def estimate_raster_bytes(
        self, width: int, height: int, bands: int, bytes_per_sample: int = 4
    ) -> int:
        return int(width) * int(height) * int(bands) * int(bytes_per_sample)

    def should_use_tiling(
        self, width: int, height: int, bands: int, bytes_per_sample: int = 4
    ) -> bool:
        _, avail_b = self._read_ram_bytes()
        budget_b = int(avail_b * self.max_ram_fraction * 0.25)
        est = self.estimate_raster_bytes(width, height, bands, bytes_per_sample)
        return est > max(budget_b, 128 * 1024 * 1024)

    def get_status_dict(self) -> Dict[str, object]:
        prof = self.get_hardware_profile()
        return {
            "total_ram_gb": prof.total_ram_gb,
            "available_ram_gb": prof.available_ram_gb,
            "cpu_count": prof.cpu_count,
            "gpu_available": prof.gpu_available,
            "gpu_name": prof.gpu_name,
            "gpu_vram_gb": prof.gpu_vram_gb,
            "recommended_tile_size": prof.recommended_tile_size,
            "recommended_batch_size": prof.recommended_batch_size,
        }

    def release_memory(self) -> None:
        gc.collect()
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        logger.debug("Memory cleanup triggered")
