"""Unit tests for Phase 7 evaluation metrics, bootstrap CIs, and baseline helpers."""

from __future__ import annotations

from pathlib import Path

import pytest

from climatescope.evaluation.metrics import (
    bootstrap_confidence_intervals,
    compute_binary_metrics,
    find_best_threshold,
)
from climatescope.evaluation.zero_shot_climatebert import resolve_positive_label_index
from climatescope.training.baseline import (
    BENCHMARK_COLUMNS,
    tune_tfidf_logreg,
    upsert_benchmark_row,
)


def test_compute_binary_metrics_hand_crafted_exact_values() -> None:
    # Hand-crafted confusion matrix: TP=3, FP=1, FN=2, TN=4 -> total=10
    # Accuracy = 7/10 = 0.70
    # Precision = 3/4 = 0.75
    # Recall = 3/5 = 0.60
    # F1_pos = 2 * 0.75 * 0.60 / (0.75 + 0.60) = 0.90 / 1.35 = 0.6667
    # Precision_neg = 4/6 = 0.6667, Recall_neg = 4/5 = 0.80 -> F1_neg = 0.7273
    # Macro F1 = (0.6667 + 0.7273) / 2 = 0.6970
    y_true = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]
    y_pred = [1, 1, 1, 0, 0, 1, 0, 0, 0, 0]
    y_prob = [0.95, 0.90, 0.80, 0.45, 0.30, 0.60, 0.25, 0.20, 0.10, 0.05]

    m = compute_binary_metrics(y_true, y_pred, y_prob)
    assert m["n_samples"] == 10
    assert m["n_positives"] == 5
    assert m["n_pred_positives"] == 4
    assert m["accuracy"] == pytest.approx(0.70, abs=1e-4)
    assert m["precision"] == pytest.approx(0.75, abs=1e-4)
    assert m["recall"] == pytest.approx(0.60, abs=1e-4)
    assert m["f1_pos"] == pytest.approx(2 / 3, abs=1e-4)
    assert m["macro_f1"] == pytest.approx((2 / 3 + 8 / 11) / 2, abs=1e-4)
    assert m["confusion_matrix"] == {"tn": 4, "fp": 1, "fn": 2, "tp": 3}
    assert m["pr_auc"] is not None and 0.80 <= m["pr_auc"] <= 1.0


def test_bootstrap_ci_bounds_and_determinism() -> None:
    y_true = [1] * 25 + [0] * 25
    y_pred = [1] * 22 + [0] * 3 + [1] * 4 + [0] * 21
    y_prob = [0.9] * 22 + [0.4] * 3 + [0.6] * 4 + [0.1] * 21

    ci1 = bootstrap_confidence_intervals(y_true, y_pred, y_prob, n_bootstrap=300, seed=42)
    ci2 = bootstrap_confidence_intervals(y_true, y_pred, y_prob, n_bootstrap=300, seed=42)
    assert ci1 == ci2
    for metric_name in ("macro_f1", "recall", "precision", "accuracy", "pr_auc"):
        item = ci1[metric_name]
        assert 0.0 <= item["ci_low"] <= item["point"] <= item["ci_high"] <= 1.0


def test_find_best_threshold_respects_min_recall() -> None:
    y_true = [1, 1, 1, 1, 0, 0, 0, 0]
    y_prob = [0.90, 0.85, 0.42, 0.35, 0.40, 0.20, 0.15, 0.10]

    res = find_best_threshold(y_true, y_prob, metric="macro_f1", min_recall=1.0)
    assert res["metrics"]["recall"] == 1.0
    assert res["threshold"] <= 0.35


def test_resolve_positive_label_index() -> None:
    assert resolve_positive_label_index({0: "no", 1: "yes"}) == 1
    assert resolve_positive_label_index({"0": "yes", "1": "no"}) == 0
    assert resolve_positive_label_index({0: "LABEL_0", 1: "LABEL_1"}) == 1


def test_tune_tfidf_logreg_and_upsert_benchmark_row(tmp_path: Path) -> None:
    train_texts = [
        "Scope 1 and Scope 2 CO2 greenhouse gas emissions net zero climate target",
        "Reducing methane emissions and carbon footprint across operations",
        "Solar wind renewable electricity transition for climate mitigation",
        "TCFD physical climate risks and carbon pricing alignment",
        "Employee workplace safety training diversity and board audit governance",
        "Community scholarships education grants and human rights policy",
        "Quarterly dividend payout revenue margin and financial accounting",
        "Packaging plastic recycling tailings and freshwater stewardship",
    ] * 4
    train_labels = [1, 1, 1, 1, 0, 0, 0, 0] * 4
    val_texts = [
        "Net zero greenhouse gas CO2 emissions reduction roadmap",
        "Renewable wind energy transition and carbon intensity target",
        "Board audit committee ethics compliance and employee diversity",
        "Freshwater consumption and local community scholarship grants",
    ]
    val_labels = [1, 1, 0, 0]

    cfg = {
        "seed": 42,
        "vectorizer": {"ngram_range_grid": [[1, 1]], "min_df_grid": [1], "max_features": 500},
        "classifier": {"C_grid": [1.0], "class_weight_grid": [None, "balanced"], "max_iter": 200},
        "selection_metric": "macro_f1",
    }
    pipe, best_params, results = tune_tfidf_logreg(
        train_texts, train_labels, val_texts, val_labels, cfg
    )
    assert len(results) == 2
    assert "C" in best_params
    preds = pipe.predict(val_texts)
    assert list(preds) == val_labels

    # Verify upsert_benchmark_row inserts and updates without duplicating keys.
    bench_csv = tmp_path / "benchmark_results.csv"
    row = {col: "" for col in BENCHMARK_COLUMNS}
    row.update({"experiment_id": "E1", "split": "val", "seed": 42, "threshold": 0.5, "macro_f1": 0.85})
    upsert_benchmark_row(bench_csv, row)
    row["macro_f1"] = 0.88
    upsert_benchmark_row(bench_csv, row)
    lines = bench_csv.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    assert "0.88" in lines[1]
