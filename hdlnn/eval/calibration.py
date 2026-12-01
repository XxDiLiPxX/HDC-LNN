"""Validation-only fixed-threshold calibration for higher-is-anomalous scores."""
import logging
from typing import Dict, Tuple

import numpy as np

from hdlnn.eval.metrics import calculate_fpr_at_95_tpr

logger = logging.getLogger(__name__)


def _metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> Dict[str, float]:
    pred = scores >= threshold
    tp = float(np.sum((labels == 1) & pred)); fp = float(np.sum((labels == 0) & pred))
    fn = float(np.sum((labels == 1) & ~pred)); tn = float(np.sum((labels == 0) & ~pred))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"threshold": float(threshold), "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "fpr": fp / (fp + tn) if fp + tn else 0.0}


def calibrate_threshold(labels: np.ndarray, scores: np.ndarray, method: str = "f1_max",
                        min_precision: float = 0.95, target_tpr: float = 0.95) -> Tuple[float, Dict[str, object]]:
    """Select one exact score threshold from validation data, then freeze it."""
    labels = np.asarray(labels, dtype=int); scores = np.asarray(scores, dtype=float)
    if len(labels) != len(scores) or not (np.any(labels == 0) and np.any(labels == 1)):
        raise ValueError("threshold calibration requires validation normal and anomaly labels")
    points = [_metrics(labels, scores, t) for t in np.unique(scores)[::-1]]
    method = method.lower()
    constraint_met = None
    if method == "f1_max":
        selected = max(points, key=lambda p: (p["f1"], p["precision"], p["recall"], -p["fpr"]))
    elif method == "precision_priority":
        eligible = [p for p in points if p["precision"] >= min_precision]
        constraint_met = bool(eligible)
        if eligible:
            selected = max(eligible, key=lambda p: (p["recall"], p["precision"], -p["fpr"]))
        else:
            selected = min(
                points,
                key=lambda p: (
                    abs(p["precision"] - min_precision),
                    -p["recall"],
                    -p["precision"],
                    p["fpr"],
                ),
            )
            logger.warning(
                "precision_priority could not meet min_precision=%.4f; "
                "closest achievable precision=%.4f at threshold=%.6f",
                min_precision,
                selected["precision"],
                selected["threshold"],
            )
    elif method == "recall_priority":
        selected = max(points, key=lambda p: (p["recall"], p["precision"], -p["fpr"]))
    elif method in {"security_constrained", "tpr_95"}:
        eligible = [p for p in points if p["recall"] >= target_tpr]
        constraint_met = bool(eligible)
        if eligible:
            selected = min(eligible, key=lambda p: (p["fpr"], -p["precision"], -p["recall"]))
        else:
            selected = min(
                points,
                key=lambda p: (
                    abs(p["recall"] - target_tpr),
                    p["fpr"],
                    -p["precision"],
                ),
            )
            logger.warning(
                "%s could not meet target_tpr=%.4f; "
                "closest achievable recall=%.4f at threshold=%.6f",
                method,
                target_tpr,
                selected["recall"],
                selected["threshold"],
            )
    elif method == "normal_percentile":
        target_fpr = config.divergence.get("target_fpr", 0.05) if 'config' in globals() else 0.05
        normal_scores = scores[labels == 0]
        threshold = float(np.percentile(normal_scores, (1.0 - target_fpr) * 100))
        selected = _metrics(labels, scores, threshold)
    else:
        raise ValueError(f"Unsupported calibration method: {method}")
    summary = {
        "method": method,
        "target_tpr": target_tpr,
        "min_precision": min_precision,
        "selected": selected,
        "validation_fpr_at_95_tpr": calculate_fpr_at_95_tpr(labels, scores, target_tpr),
    }
    if constraint_met is not None:
        summary["constraint_met"] = constraint_met
    return float(selected["threshold"]), summary
