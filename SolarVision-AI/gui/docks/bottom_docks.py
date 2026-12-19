"""Bottom dock panels: Processing Console, Application Logs, Task Manager, and Progress Bar."""

from __future__ import annotations

from typing import List

from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import (
    QHBoxLayout,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from core.task_manager import TaskRecord


class BottomDockContainer(QTabWidget):
    """Bottom dock with Processing Console, Application Logs, and Task Manager."""

    cancel_task_requested = pyqtSignal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(150)

        # Processing Console
        self.console_text = QPlainTextEdit()
        self.console_text.setReadOnly(True)
        self.addTab(self.console_text, "Processing Console")

        # Application Logs
        self.log_text = QPlainTextEdit()
        self.log_text.setReadOnly(True)
        self.addTab(self.log_text, "Application Logs")

        # Task Manager
        task_w = QWidget()
        t_lay = QVBoxLayout(task_w)
        self.task_table = QTableWidget(0, 5)
        self.task_table.setHorizontalHeaderLabels(["Task ID", "Name", "Status", "Progress", "Message"])
        self.task_table.horizontalHeader().setStretchLastSection(True)

        bar_row = QHBoxLayout()
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.cancel_btn = QPushButton("Cancel Selected Task")
        self.cancel_btn.clicked.connect(self._on_cancel_clicked)
        bar_row.addWidget(self.progress_bar, 1)
        bar_row.addWidget(self.cancel_btn)

        t_lay.addWidget(self.task_table)
        t_lay.addLayout(bar_row)
        self.addTab(task_w, "Task Manager")

    def append_console(self, text: str) -> None:
        self.console_text.appendPlainText(text)

    def append_log(self, _level: str, message: str) -> None:
        self.log_text.appendPlainText(message)

    def refresh_tasks(self, records: List[TaskRecord]) -> None:
        self.task_table.setRowCount(0)
        active_pct = 0
        for row, rec in enumerate(reversed(records)):
            self.task_table.insertRow(row)
            self.task_table.setItem(row, 0, QTableWidgetItem(rec.task_id))
            self.task_table.setItem(row, 1, QTableWidgetItem(rec.name))
            self.task_table.setItem(row, 2, QTableWidgetItem(rec.status.value))
            self.task_table.setItem(row, 3, QTableWidgetItem(f"{rec.progress}%"))
            self.task_table.setItem(row, 4, QTableWidgetItem(rec.message))
            if rec.status.value == "RUNNING":
                active_pct = rec.progress
        self.progress_bar.setValue(active_pct)

    def _on_cancel_clicked(self) -> None:
        row = self.task_table.currentRow()
        if row >= 0:
            item = self.task_table.item(row, 0)
            if item is not None:
                self.cancel_task_requested.emit(item.text())
