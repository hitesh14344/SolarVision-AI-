"""Model evaluation metrics: confusion matrix, precision, recall, F1 score."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from ai.schema import ALL_FAULT_CLASSES


@dataclass
class EvaluationReport:
    classes: List[str]
    confusion_matrix: List[List[int]]
    per_class: Dict[str, Dict[str, float]]
    macro_precision: float
    macro_recall: float
    macro_f1: float
    accuracy: float
    sample_count: int


def evaluate_predictions(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    classes: Optional[List[str]] = None,
) -> EvaluationReport:
    """Compute multi-class confusion matrix, precision, recall, F1, and overall accuracy."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have identical lengths.")
    labels = list(classes) if classes else list(ALL_FAULT_CLASSES)
    idx_map = {lbl: i for i, lbl in enumerate(labels)}
    n = len(labels)
    cm = np.zeros((n, n), dtype=np.int64)

    for yt, yp in zip(y_true, y_pred):
        if yt not in idx_map or yp not in idx_map:
            continue
        cm[idx_map[yt], idx_map[yp]] += 1

    per_class: Dict[str, Dict[str, float]] = {}
    precisions, recalls, f1s = [], [], []
    for i, lbl in enumerate(labels):
        tp = int(cm[i, i])
        fp = int(np.sum(cm[:, i]) - tp)
        fn = int(np.sum(cm[i, :]) - tp)
        support = int(np.sum(cm[i, :]))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[lbl] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": support,
        }
        if support > 0:
            precisions.append(prec)
            recalls.append(rec)
            f1s.append(f1)

    total = int(np.sum(cm))
    acc = float(np.trace(cm) / total) if total > 0 else 0.0
    return EvaluationReport(
        classes=labels,
        confusion_matrix=cm.tolist(),
        per_class=per_class,
        macro_precision=round(float(np.mean(precisions)) if precisions else 0.0, 4),
        macro_recall=round(float(np.mean(recalls)) if recalls else 0.0, 4),
        macro_f1=round(float(np.mean(f1s)) if f1s else 0.0, 4),
        accuracy=round(acc, 4),
        sample_count=total,
    )
