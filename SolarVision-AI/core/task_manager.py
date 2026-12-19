"""Background task execution with progress reporting, cancellation, and error recovery."""

from __future__ import annotations

import threading
import traceback
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

from core.logging_system import get_logger

logger = get_logger("task_manager")


class TaskStatus(str, Enum):
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    CANCELLED = "CANCELLED"
    FAILED = "FAILED"


@dataclass
class TaskContext:
    """Passed to background callables for cooperative progress & cancellation."""

    task_id: str
    cancel_event: threading.Event
    _progress_cb: Callable[[int, str], None]

    @property
    def is_cancelled(self) -> bool:
        return self.cancel_event.is_set()

    def report_progress(self, percent: int, message: str = "") -> None:
        pct = max(0, min(100, int(percent)))
        self._progress_cb(pct, message)


@dataclass
class TaskRecord:
    task_id: str
    name: str
    status: TaskStatus = TaskStatus.QUEUED
    progress: int = 0
    message: str = ""
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    result: Any = None
    error: Optional[str] = None


class TaskManager:
    """Thread-pool background worker manager keeping the desktop GUI responsive."""

    def __init__(self, max_workers: int = 4) -> None:
        self._executor = ThreadPoolExecutor(
            max_workers=max(1, max_workers), thread_name_prefix="svai-worker"
        )
        self._lock = threading.RLock()
        self._records: Dict[str, TaskRecord] = {}
        self._cancel_events: Dict[str, threading.Event] = {}
        self._futures: Dict[str, Future] = {}
        self._listeners: List[Callable[[TaskRecord], None]] = []

    def add_listener(self, callback: Callable[[TaskRecord], None]) -> None:
        with self._lock:
            if callback not in self._listeners:
                self._listeners.append(callback)

    def _notify(self, record: TaskRecord) -> None:
        with self._lock:
            listeners = list(self._listeners)
        for cb in listeners:
            try:
                cb(record)
            except Exception as exc:
                logger.warning("Task listener error: %s", exc)

    def submit(
        self,
        name: str,
        fn: Callable[..., Any],
        *args: Any,
        on_complete: Optional[Callable[[Any], None]] = None,
        on_error: Optional[Callable[[str], None]] = None,
        **kwargs: Any,
    ) -> str:
        task_id = str(uuid.uuid4())[:8]
        record = TaskRecord(task_id=task_id, name=name)
        cancel_event = threading.Event()

        with self._lock:
            self._records[task_id] = record
            self._cancel_events[task_id] = cancel_event

        def _progress_cb(pct: int, msg: str) -> None:
            with self._lock:
                record.progress = pct
                if msg:
                    record.message = msg
            self._notify(record)

        ctx = TaskContext(
            task_id=task_id, cancel_event=cancel_event, _progress_cb=_progress_cb
        )

        def _runner() -> Any:
            with self._lock:
                if cancel_event.is_set():
                    record.status = TaskStatus.CANCELLED
                    record.finished_at = datetime.utcnow().isoformat()
                    self._notify(record)
                    return None
                record.status = TaskStatus.RUNNING
                record.started_at = datetime.utcnow().isoformat()
            self._notify(record)
            logger.info("Task [%s] started: %s", task_id, name)

            try:
                res = fn(ctx, *args, **kwargs)
                with self._lock:
                    if cancel_event.is_set():
                        record.status = TaskStatus.CANCELLED
                        record.message = "Cancelled by user"
                    else:
                        record.status = TaskStatus.COMPLETED
                        record.progress = 100
                        record.result = res
                        record.message = "Completed"
                    record.finished_at = datetime.utcnow().isoformat()
                self._notify(record)
                logger.info("Task [%s] completed: %s", task_id, name)
                if on_complete and record.status == TaskStatus.COMPLETED:
                    on_complete(res)
                return res
            except Exception as exc:
                err_text = f"{type(exc).__name__}: {exc}"
                logger.error(
                    "Task [%s] failed (%s): %s\n%s",
                    task_id,
                    name,
                    err_text,
                    traceback.format_exc(),
                )
                with self._lock:
                    record.status = TaskStatus.FAILED
                    record.error = err_text
                    record.message = err_text
                    record.finished_at = datetime.utcnow().isoformat()
                self._notify(record)
                if on_error:
                    on_error(err_text)
                return None

        future = self._executor.submit(_runner)
        with self._lock:
            self._futures[task_id] = future
        self._notify(record)
        return task_id

    def cancel(self, task_id: str) -> bool:
        with self._lock:
            ev = self._cancel_events.get(task_id)
            rec = self._records.get(task_id)
            if ev is None or rec is None:
                return False
            ev.set()
            if rec.status == TaskStatus.QUEUED:
                rec.status = TaskStatus.CANCELLED
                rec.finished_at = datetime.utcnow().isoformat()
            self._notify(rec)
            logger.info("Cancellation requested for task [%s]", task_id)
            return True

    def wait(self, task_id: str, timeout: Optional[float] = None) -> Optional[TaskRecord]:
        with self._lock:
            fut = self._futures.get(task_id)
        if fut is not None:
            fut.result(timeout=timeout)
        with self._lock:
            return self._records.get(task_id)

    def get_record(self, task_id: str) -> Optional[TaskRecord]:
        with self._lock:
            return self._records.get(task_id)

    def list_tasks(self) -> List[TaskRecord]:
        with self._lock:
            return list(self._records.values())

    def shutdown(self, wait: bool = False) -> None:
        for tid in list(self._cancel_events.keys()):
            self.cancel(tid)
        self._executor.shutdown(wait=wait)
