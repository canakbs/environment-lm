"""E1 CPU Baseline: TF-IDF + Logistic Regression tuned strictly on validation (Phase 7).

Never touches the sacred test split unless explicitly called by Phase 10 final
benchmarking. Saves the trained scikit-learn pipeline to `artifacts/` (gitignored)
and commit-safe metrics to `reports/runs/E1_tfidf_logreg/seed_<seed>/val_metrics.json`.

Usage:
    python -m climatescope.training.baseline
    python -m climatescope.training.baseline --eval-external
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from climatescope.data.splits import load_split_dataframes
from climatescope.evaluation.metrics import (
    bootstrap_confidence_intervals,
    compute_binary_metrics,
    find_best_threshold,
    format_metrics_summary,
)
from climatescope.utils import get_logger, load_config, resolve_path, set_seed

logger = get_logger(__name__)

BENCHMARK_COLUMNS: list[str] = [
    "experiment_id",
    "model_name",
    "split",
    "seed",
    "threshold",
    "n_samples",
    "n_positives",
    "macro_f1",
    "macro_f1_ci95",
    "recall",
    "recall_ci95",
    "precision",
    "f1_pos",
    "accuracy",
    "pr_auc",
    "pr_auc_ci95",
    "throughput_para_per_sec",
    "git_commit",
    "notes",
]


def get_git_commit_hash() -> str:
    """Return short HEAD commit SHA if inside a git repo, else 'unknown'."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _fmt_ci(ci_dict: dict[str, dict[str, float]], key: str) -> str:
    if key not in ci_dict:
        return ""
    item = ci_dict[key]
    return f"[{item['ci_low']:.4f}, {item['ci_high']:.4f}]"


def upsert_benchmark_row(benchmark_csv: Path, row: dict[str, Any]) -> None:
    """Insert or update a row keyed by `(experiment_id, split, seed, threshold)`."""
    existing: list[dict[str, str]] = []
    if benchmark_csv.is_file():
        with benchmark_csv.open("r", encoding="utf-8", newline="") as handle:
            existing = list(csv.DictReader(handle))

    key = (
        str(row["experiment_id"]),
        str(row["split"]),
        str(row["seed"]),
        str(row["threshold"]),
    )
    updated: list[dict[str, Any]] = []
    replaced = False
    for item in existing:
        item_key = (
            str(item.get("experiment_id", "")),
            str(item.get("split", "")),
            str(item.get("seed", "")),
            str(item.get("threshold", "")),
        )
        if item_key == key:
            updated.append({col: row.get(col, "") for col in BENCHMARK_COLUMNS})
            replaced = True
        else:
            updated.append({col: item.get(col, "") for col in BENCHMARK_COLUMNS})
    if not replaced:
        updated.append({col: row.get(col, "") for col in BENCHMARK_COLUMNS})

    benchmark_csv.parent.mkdir(parents=True, exist_ok=True)
    with benchmark_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=BENCHMARK_COLUMNS)
        writer.writeheader()
        writer.writerows(updated)


def build_tfidf_logreg_pipeline(
    ngram_range: tuple[int, int],
    min_df: int,
    c_val: float,
    class_weight: str | None,
    max_features: int = 20000,
    lowercase: bool = True,
    strip_accents: str | None = "unicode",
    sublinear_tf: bool = True,
    max_iter: int = 1000,
    seed: int = 42,
) -> Pipeline:
    """Create a deterministic TF-IDF + LogisticRegression sklearn pipeline."""
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=lowercase,
                    strip_accents=strip_accents,
                    sublinear_tf=sublinear_tf,
                    ngram_range=ngram_range,
                    min_df=min_df,
                    max_features=max_features,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=c_val,
                    class_weight=class_weight,
                    max_iter=max_iter,
                    random_state=seed,
                    solver="lbfgs",
                ),
            ),
        ]
    )


def tune_tfidf_logreg(
    train_texts: list[str],
    train_labels: list[int],
    val_texts: list[str],
    val_labels: list[int],
    baseline_cfg: dict[str, Any],
) -> tuple[Pipeline, dict[str, Any], list[dict[str, Any]]]:
    """Grid-search TF-IDF + Logistic Regression strictly on train -> val."""
    seed = int(baseline_cfg.get("seed", 42))
    vec_cfg = baseline_cfg.get("vectorizer", {})
    clf_cfg = baseline_cfg.get("classifier", {})
    selection_metric = str(baseline_cfg.get("selection_metric", "macro_f1"))

    ngram_grid = [tuple(int(x) for x in pair) for pair in vec_cfg.get("ngram_range_grid", [[1, 1], [1, 2]])]
    min_df_grid = [int(x) for x in vec_cfg.get("min_df_grid", [2, 3, 5])]
    c_grid = [float(x) for x in clf_cfg.get("C_grid", [0.1, 0.5, 1.0, 2.0, 5.0])]
    cw_grid = list(clf_cfg.get("class_weight_grid", [None, "balanced"]))

    max_features = int(vec_cfg.get("max_features", 20000))
    lowercase = bool(vec_cfg.get("lowercase", True))
    strip_accents = vec_cfg.get("strip_accents", "unicode")
    sublinear_tf = bool(vec_cfg.get("sublinear_tf", True))
    max_iter = int(clf_cfg.get("max_iter", 1000))

    best_pipeline: Pipeline | None = None
    best_params: dict[str, Any] = {}
    best_key: tuple[float, float, float] = (-1.0, -1.0, -1.0)
    search_results: list[dict[str, Any]] = []

    for ngram_range, min_df, c_val, class_weight in itertools.product(
        ngram_grid, min_df_grid, c_grid, cw_grid
    ):
        pipe = build_tfidf_logreg_pipeline(
            ngram_range=ngram_range,
            min_df=min_df,
            c_val=c_val,
            class_weight=class_weight,
            max_features=max_features,
            lowercase=lowercase,
            strip_accents=strip_accents,
            sublinear_tf=sublinear_tf,
            max_iter=max_iter,
            seed=seed,
        )
        pipe.fit(train_texts, train_labels)
        val_probs = pipe.predict_proba(val_texts)[:, 1]
        val_preds = (val_probs >= 0.50).astype(int)
        m = compute_binary_metrics(val_labels, val_preds, val_probs)

        params = {
            "ngram_range": list(ngram_range),
            "min_df": min_df,
            "C": c_val,
            "class_weight": class_weight,
        }
        search_results.append(
            {
                **params,
                "val_macro_f1": m["macro_f1"],
                "val_recall": m["recall"],
                "val_precision": m["precision"],
                "val_pr_auc": m["pr_auc"],
            }
        )

        # Primary: selection_metric (macro_f1), tie-break: positive recall, then pr_auc.
        rank_key = (
            float(m[selection_metric]),
            float(m["recall"]),
            float(m["pr_auc"] or 0.0),
        )
        if rank_key > best_key:
            best_key = rank_key
            best_pipeline = pipe
            best_params = params

    assert best_pipeline is not None
    return best_pipeline, best_params, search_results


def extract_top_features(pipeline: Pipeline, top_k: int = 15) -> dict[str, list[dict[str, Any]]]:
    """Return top positive and negative weighted TF-IDF n-grams for interpretability."""
    vec: TfidfVectorizer = pipeline.named_steps["tfidf"]
    clf: LogisticRegression = pipeline.named_steps["clf"]
    feature_names = np.asarray(vec.get_feature_names_out())
    coefs = clf.coef_[0]
    top_pos_idx = np.argsort(coefs)[-top_k:][::-1]
    top_neg_idx = np.argsort(coefs)[:top_k]
    return {
        "positive": [
            {"feature": str(feature_names[i]), "weight": round(float(coefs[i]), 4)}
            for i in top_pos_idx
        ],
        "negative": [
            {"feature": str(feature_names[i]), "weight": round(float(coefs[i]), 4)}
            for i in top_neg_idx
        ],
    }


def load_external_climatebert_test() -> tuple[list[str], list[int]]:
    """Load the 100% human-labeled public `climatebert/climate_detection` test split."""
    from datasets import load_dataset

    ds = load_dataset("climatebert/climate_detection", split="test")
    texts = [str(x) for x in ds["text"]]
    labels = [int(x) for x in ds["label"]]
    return texts, labels


def run_baseline(
    baseline_config_path: str | Path = "configs/baseline.yaml",
    data_config_path: str | Path = "configs/data.yaml",
    eval_external: bool = False,
) -> dict[str, Any]:
    """Train E1 on train, select hyperparameters on val, persist model + metrics."""
    b_cfg = load_config(baseline_config_path)
    d_cfg = load_config(data_config_path)
    seed = int(b_cfg.get("seed", d_cfg.get("seed", 42)))
    set_seed(seed)

    experiment_id = str(b_cfg.get("experiment_id", "E1_tfidf_logreg"))
    frames = load_split_dataframes(
        labels_csv=d_cfg["paths"]["annotations_csv"],
        splits_json=d_cfg["paths"]["splits_json"],
    )
    train_df = frames["train"]
    val_df = frames["val"]

    train_texts = train_df["text"].astype(str).tolist()
    train_labels = train_df["label"].astype(int).tolist()
    val_texts = val_df["text"].astype(str).tolist()
    val_labels = val_df["label"].astype(int).tolist()

    logger.info(
        "Tuning %s on train=%d (%d pos) -> val=%d (%d pos)...",
        experiment_id,
        len(train_df),
        sum(train_labels),
        len(val_df),
        sum(val_labels),
    )
    t0 = time.perf_counter()
    best_pipe, best_params, grid_results = tune_tfidf_logreg(
        train_texts=train_texts,
        train_labels=train_labels,
        val_texts=val_texts,
        val_labels=val_labels,
        baseline_cfg=b_cfg,
    )
    tune_elapsed_s = round(time.perf_counter() - t0, 3)

    # Measure inference throughput & default-threshold val metrics.
    t_inf = time.perf_counter()
    val_probs = best_pipe.predict_proba(val_texts)[:, 1]
    inf_elapsed_s = max(1e-6, time.perf_counter() - t_inf)
    throughput = round(len(val_texts) / inf_elapsed_s, 1)

    val_preds_default = (val_probs >= 0.50).astype(int)
    val_metrics_default = compute_binary_metrics(val_labels, val_preds_default, val_probs)
    val_ci_default = bootstrap_confidence_intervals(
        val_labels, val_preds_default, val_probs, n_bootstrap=1000, seed=seed
    )

    val_thr_best = find_best_threshold(val_labels, val_probs, metric="macro_f1")
    top_features = extract_top_features(best_pipe, top_k=15)
    git_commit = get_git_commit_hash()

    # Save trained pipeline artifact (gitignored).
    model_dir = resolve_path(d_cfg["paths"]["artifacts_dir"]) / experiment_id / f"seed_{seed}"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "model.joblib"
    joblib.dump(
        {
            "pipeline": best_pipe,
            "best_params": best_params,
            "default_threshold": 0.50,
            "val_tuned_threshold": val_thr_best["threshold"],
            "seed": seed,
            "experiment_id": experiment_id,
        },
        model_path,
    )

    payload: dict[str, Any] = {
        "experiment_id": experiment_id,
        "model_name": "tfidf_logreg",
        "seed": seed,
        "git_commit": git_commit,
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_grid_candidates": len(grid_results),
        "tune_elapsed_seconds": tune_elapsed_s,
        "val_throughput_para_per_sec": throughput,
        "best_params": best_params,
        "val_metrics_threshold_0.50": val_metrics_default,
        "val_bootstrap_ci95_threshold_0.50": val_ci_default,
        "val_tuned_threshold": val_thr_best,
        "top_features": top_features,
        "artifact_path": str(model_path.relative_to(resolve_path("."))),
    }

    benchmark_csv = resolve_path(d_cfg["paths"]["benchmark_csv"])
    upsert_benchmark_row(
        benchmark_csv,
        {
            "experiment_id": experiment_id,
            "model_name": "TF-IDF + LogisticRegression",
            "split": "val",
            "seed": seed,
            "threshold": 0.50,
            "n_samples": val_metrics_default["n_samples"],
            "n_positives": val_metrics_default["n_positives"],
            "macro_f1": val_metrics_default["macro_f1"],
            "macro_f1_ci95": _fmt_ci(val_ci_default, "macro_f1"),
            "recall": val_metrics_default["recall"],
            "recall_ci95": _fmt_ci(val_ci_default, "recall"),
            "precision": val_metrics_default["precision"],
            "f1_pos": val_metrics_default["f1_pos"],
            "accuracy": val_metrics_default["accuracy"],
            "pr_auc": val_metrics_default["pr_auc"],
            "pr_auc_ci95": _fmt_ci(val_ci_default, "pr_auc"),
            "throughput_para_per_sec": throughput,
            "git_commit": git_commit,
            "notes": f"best_params={json.dumps(best_params)}",
        },
    )

    if eval_external:
        ext_texts, ext_labels = load_external_climatebert_test()
        ext_probs = best_pipe.predict_proba(ext_texts)[:, 1]
        ext_preds = (ext_probs >= 0.50).astype(int)
        ext_metrics = compute_binary_metrics(ext_labels, ext_preds, ext_probs)
        ext_ci = bootstrap_confidence_intervals(ext_labels, ext_preds, ext_probs, n_bootstrap=1000, seed=seed)
        payload["external_climatebert_test_metrics"] = ext_metrics
        payload["external_climatebert_test_ci95"] = ext_ci
        logger.info("External climatebert/climate_detection test (n=%d): %s", len(ext_labels), format_metrics_summary(ext_metrics))
        upsert_benchmark_row(
            benchmark_csv,
            {
                "experiment_id": experiment_id,
                "model_name": "TF-IDF + LogisticRegression",
                "split": "external_climatebert_test",
                "seed": seed,
                "threshold": 0.50,
                "n_samples": ext_metrics["n_samples"],
                "n_positives": ext_metrics["n_positives"],
                "macro_f1": ext_metrics["macro_f1"],
                "macro_f1_ci95": _fmt_ci(ext_ci, "macro_f1"),
                "recall": ext_metrics["recall"],
                "recall_ci95": _fmt_ci(ext_ci, "recall"),
                "precision": ext_metrics["precision"],
                "f1_pos": ext_metrics["f1_pos"],
                "accuracy": ext_metrics["accuracy"],
                "pr_auc": ext_metrics["pr_auc"],
                "pr_auc_ci95": _fmt_ci(ext_ci, "pr_auc"),
                "throughput_para_per_sec": throughput,
                "git_commit": git_commit,
                "notes": "100% human-labeled external benchmark (climatebert/climate_detection test)",
            },
        )

    run_dir = resolve_path("reports/runs") / experiment_id / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_json = run_dir / "val_metrics.json"
    metrics_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    logger.info(
        "%s best_params=%s | VAL (@0.50): %s",
        experiment_id,
        best_params,
        format_metrics_summary(val_metrics_default),
    )
    logger.info(
        "%s VAL tuned (@%.2f): %s",
        experiment_id,
        val_thr_best["threshold"],
        format_metrics_summary(val_thr_best["metrics"]),
    )
    logger.info("Saved model -> %s | metrics -> %s", model_path, metrics_json)
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and validate E1 TF-IDF + Logistic Regression baseline.")
    parser.add_argument("--config", type=str, default="configs/baseline.yaml")
    parser.add_argument("--data-config", type=str, default="configs/data.yaml")
    parser.add_argument(
        "--eval-external",
        action="store_true",
        help="Also evaluate on external human-labeled climatebert/climate_detection test set.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_baseline(
        baseline_config_path=args.config,
        data_config_path=args.data_config,
        eval_external=args.eval_external,
    )


if __name__ == "__main__":
    main()
