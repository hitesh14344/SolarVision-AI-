"""Centralized structured logging for SolarVision AI."""

from __future__ import annotations

import logging
import os
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Callable, List, Optional


class CallbackLogHandler(logging.Handler):
    """Forwards formatted log records to GUI log docks or console listeners."""

    def __init__(self) -> None:
        super().__init__()
        self._callbacks: List[Callable[[str, str], None]] = []

    def add_callback(self, callback: Callable[[str, str], None]) -> None:
        if callback not in self._callbacks:
            self._callbacks.append(callback)

    def remove_callback(self, callback: Callable[[str, str], None]) -> None:
        if callback in self._callbacks:
            self._callbacks.remove(callback)

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            level = record.levelname
            for cb in list(self._callbacks):
                cb(level, msg)
        except Exception:
            self.handleError(record)


_CALLBACK_HANDLER = CallbackLogHandler()
_INITIALIZED = False


def get_default_log_dir() -> Path:
    base = os.environ.get("SOLARVISION_LOG_DIR")
    if base:
        path = Path(base)
    else:
        path = Path.home() / ".solarvision_ai" / "logs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def setup_logging(
    log_dir: Optional[Path] = None,
    level: int = logging.INFO,
    log_filename: Optional[str] = None,
) -> logging.Logger:
    """Configure root SolarVision logger with rotating file, stream, and GUI handlers."""
    global _INITIALIZED
    logger = logging.getLogger("solarvision")
    logger.setLevel(level)
    logger.propagate = False

    if _INITIALIZED:
        return logger

    target_dir = Path(log_dir) if log_dir else get_default_log_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    fname = log_filename or f"solarvision_{datetime.now().strftime('%Y%m%d')}.log"
    log_file = target_dir / fname

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = RotatingFileHandler(
        log_file, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8"
    )
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(level)
    stream_handler.setFormatter(formatter)

    _CALLBACK_HANDLER.setLevel(level)
    _CALLBACK_HANDLER.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    logger.addHandler(_CALLBACK_HANDLER)
    _INITIALIZED = True
    logger.info("Logging initialized at %s", log_file)
    return logger


def get_logger(name: str) -> logging.Logger:
    if not _INITIALIZED:
        setup_logging()
    return logging.getLogger(f"solarvision.{name}")


def register_log_listener(callback: Callable[[str, str], None]) -> None:
    _CALLBACK_HANDLER.add_callback(callback)


def unregister_log_listener(callback: Callable[[str, str], None]) -> None:
    _CALLBACK_HANDLER.remove_callback(callback)
