"""Binary classification metrics, bootstrap 95% CIs, and val threshold selection."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_binary_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute core binary classification metrics for ClimateScope."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true={yt.shape}, y_pred={yp.shape}")
    if len(yt) == 0:
        raise ValueError("Cannot compute metrics on empty arrays.")

    tn, fp, fn, tp = (int(v) for v in confusion_matrix(yt, yp, labels=[0, 1]).ravel())

    metrics: dict[str, Any] = {
        "n_samples": int(len(yt)),
        "n_positives": int(yt.sum()),
        "n_pred_positives": int(yp.sum()),
        "accuracy": round(float(accuracy_score(yt, yp)), 4),
        "precision": round(float(precision_score(yt, yp, pos_label=1, zero_division=0)), 4),
        "recall": round(float(recall_score(yt, yp, pos_label=1, zero_division=0)), 4),
        "f1_pos": round(float(f1_score(yt, yp, pos_label=1, zero_division=0)), 4),
        "macro_f1": round(float(f1_score(yt, yp, average="macro", zero_division=0)), 4),
        "pr_auc": None,
        "roc_auc": None,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }

    if y_prob is not None:
        probs = np.asarray(y_prob, dtype=float)
        if probs.shape != yt.shape:
            raise ValueError(f"Shape mismatch: y_true={yt.shape}, y_prob={probs.shape}")
        if len(np.unique(yt)) == 2:
            metrics["pr_auc"] = round(float(average_precision_score(yt, probs)), 4)
            metrics["roc_auc"] = round(float(roc_auc_score(yt, probs)), 4)

    return metrics


def bootstrap_confidence_intervals(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray | None = None,
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Compute percentile bootstrap confidence intervals for key binary metrics."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    probs = np.asarray(y_prob, dtype=float) if y_prob is not None else None

    if len(yt) < 2:
        raise ValueError("Bootstrap CI requires at least 2 samples.")
    if n_bootstrap <= 0:
        raise ValueError(f"n_bootstrap must be positive, got {n_bootstrap}")
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")

    point = compute_binary_metrics(yt, yp, probs)
    rng = np.random.default_rng(seed)
    n = len(yt)

    metric_names = ["macro_f1", "recall", "precision", "f1_pos", "accuracy"]
    if probs is not None and point["pr_auc"] is not None:
        metric_names.append("pr_auc")

    samples: dict[str, list[float]] = {m: [] for m in metric_names}
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yt_b = yt[idx]
        yp_b = yp[idx]
        samples["macro_f1"].append(float(f1_score(yt_b, yp_b, average="macro", zero_division=0)))
        samples["recall"].append(float(recall_score(yt_b, yp_b, pos_label=1, zero_division=0)))
        samples["precision"].append(float(precision_score(yt_b, yp_b, pos_label=1, zero_division=0)))
        samples["f1_pos"].append(float(f1_score(yt_b, yp_b, pos_label=1, zero_division=0)))
        samples["accuracy"].append(float(accuracy_score(yt_b, yp_b)))
        if "pr_auc" in samples and probs is not None and len(np.unique(yt_b)) == 2:
            samples["pr_auc"].append(float(average_precision_score(yt_b, probs[idx])))

    alpha = (1.0 - confidence) / 2.0
    low_q = alpha * 100.0
    high_q = (1.0 - alpha) * 100.0

    intervals: dict[str, dict[str, float]] = {}
    for m in metric_names:
        vals = samples[m]
        if not vals:
            continue
        intervals[m] = {
            "point": float(point[m]),
            "ci_low": round(float(np.percentile(vals, low_q)), 4),
            "ci_high": round(float(np.percentile(vals, high_q)), 4),
        }
    return intervals


def find_best_threshold(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    metric: str = "macro_f1",
    min_recall: float | None = None,
    grid: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Select decision threshold strictly on validation probabilities."""
    yt = np.asarray(y_true, dtype=int)
    probs = np.asarray(y_prob, dtype=float)
    thresholds = (
        list(grid)
        if grid is not None
        else [round(float(t), 2) for t in np.arange(0.10, 0.91, 0.02)]
    )

    best_score = -1.0
    best_recall = -1.0
    best_threshold = 0.50
    best_metrics: dict[str, Any] | None = None

    for thr in thresholds:
        yp = (probs >= thr).astype(int)
        m = compute_binary_metrics(yt, yp, probs)
        if min_recall is not None and m["recall"] < min_recall:
            continue
        score = float(m[metric])
        if (score > best_score) or (score == best_score and m["recall"] > best_recall):
            best_score = score
            best_recall = float(m["recall"])
            best_threshold = float(thr)
            best_metrics = m

    if best_metrics is None:
        # Fallback to default 0.50 if no threshold met the min_recall constraint.
        best_threshold = 0.50
        best_metrics = compute_binary_metrics(yt, (probs >= 0.50).astype(int), probs)

    return {
        "threshold": round(best_threshold, 4),
        "selection_metric": metric,
        "min_recall_constraint": min_recall,
        "metrics": best_metrics,
    }


def format_metrics_summary(metrics: dict[str, Any]) -> str:
    """Format key binary metrics into a single compact log line."""
    cm = metrics["confusion_matrix"]
    pr_auc_str = f"{metrics['pr_auc']:.4f}" if metrics.get("pr_auc") is not None else "n/a"
    return (
        f"macro_f1={metrics['macro_f1']:.4f} | recall={metrics['recall']:.4f} | "
        f"precision={metrics['precision']:.4f} | acc={metrics['accuracy']:.4f} | "
        f"pr_auc={pr_auc_str} | TP={cm['tp']} FP={cm['fp']} FN={cm['fn']} TN={cm['tn']}"
    )
