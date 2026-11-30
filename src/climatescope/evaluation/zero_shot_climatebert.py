"""E2 CPU Baseline: Zero-shot `climatebert/distilroberta-base-climate-detector` (Phase 7).

Evaluates the unmodified pretrained ClimateBERT detector on our validation split
(leaving our sacred test split untouched until Phase 10) and optionally on the
100% human-labeled external `climatebert/climate_detection` test split.

Usage:
    python -m climatescope.evaluation.zero_shot_climatebert
    python -m climatescope.evaluation.zero_shot_climatebert --eval-external
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from climatescope.data.splits import load_split_dataframes
from climatescope.evaluation.metrics import (
    bootstrap_confidence_intervals,
    compute_binary_metrics,
    find_best_threshold,
    format_metrics_summary,
)
from climatescope.training.baseline import (
    _fmt_ci,
    get_git_commit_hash,
    load_external_climatebert_test,
    upsert_benchmark_row,
)
from climatescope.utils import get_logger, load_config, resolve_path, set_seed

logger = get_logger(__name__)


def resolve_positive_label_index(id2label: dict[int, str] | dict[str, str]) -> int:
    """Identify the positive ('yes' / 'climate') class index from model.config.id2label."""
    normalized = {int(k): str(v).strip().lower() for k, v in id2label.items()}
    for idx, label_name in normalized.items():
        if label_name in ("yes", "climate", "climate-related", "positive", "1"):
            return idx
    if 1 in normalized:
        return 1
    raise ValueError(f"Could not determine positive class index from id2label={id2label}")


def predict_proba_transformer(
    texts: list[str],
    model_name: str,
    max_length: int = 512,
    batch_size: int = 16,
    device: str | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run batched dynamic-padding inference and return `(pos_probs, run_info)`."""
    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    model.to(resolved_device)
    model.eval()

    id2label = getattr(model.config, "id2label", {0: "no", 1: "yes"})
    pos_idx = resolve_positive_label_index(id2label)
    logger.info(
        "Loaded %s on %s | id2label=%s -> positive_index=%d",
        model_name,
        resolved_device,
        id2label,
        pos_idx,
    )

    all_probs: list[float] = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start : start + batch_size]
            enc = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(resolved_device) for k, v in enc.items()}
            logits = model(**enc).logits
            probs = torch.softmax(logits, dim=-1)[:, pos_idx]
            all_probs.extend(probs.detach().cpu().tolist())

    elapsed_s = max(1e-6, time.perf_counter() - t0)
    run_info = {
        "device": resolved_device,
        "id2label": {str(k): str(v) for k, v in id2label.items()},
        "positive_index": pos_idx,
        "max_length": max_length,
        "batch_size": batch_size,
        "elapsed_seconds": round(elapsed_s, 3),
        "throughput_para_per_sec": round(len(texts) / elapsed_s, 2),
    }
    return np.asarray(all_probs, dtype=float), run_info


def run_zero_shot_climatebert(
    climatebert_config_path: str | Path = "configs/climatebert.yaml",
    data_config_path: str | Path = "configs/data.yaml",
    batch_size: int = 16,
    max_length: int = 512,
    eval_external: bool = False,
) -> dict[str, Any]:
    """Evaluate E2 unmodified ClimateBERT detector on val (and optional external human test)."""
    cb_cfg = load_config(climatebert_config_path)
    d_cfg = load_config(data_config_path)
    seed = int(cb_cfg.get("seed", d_cfg.get("seed", 42)))
    set_seed(seed)

    experiment_id = "E2_climatebert_zeroshot"
    model_name = str(
        cb_cfg.get("detector_model_name", "climatebert/distilroberta-base-climate-detector")
    )
    frames = load_split_dataframes(
        labels_csv=d_cfg["paths"]["annotations_csv"],
        splits_json=d_cfg["paths"]["splits_json"],
    )
    val_df = frames["val"]
    val_texts = val_df["text"].astype(str).tolist()
    val_labels = val_df["label"].astype(int).tolist()

    val_probs, run_info = predict_proba_transformer(
        texts=val_texts,
        model_name=model_name,
        max_length=max_length,
        batch_size=batch_size,
    )
    val_preds = (val_probs >= 0.50).astype(int)
    val_metrics = compute_binary_metrics(val_labels, val_preds, val_probs)
    val_ci = bootstrap_confidence_intervals(val_labels, val_preds, val_probs, n_bootstrap=1000, seed=seed)
    val_thr_best = find_best_threshold(val_labels, val_probs, metric="macro_f1")
    git_commit = get_git_commit_hash()

    payload: dict[str, Any] = {
        "experiment_id": experiment_id,
        "model_name": model_name,
        "seed": seed,
        "git_commit": git_commit,
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "inference_info": run_info,
        "val_metrics_threshold_0.50": val_metrics,
        "val_bootstrap_ci95_threshold_0.50": val_ci,
        "val_tuned_threshold": val_thr_best,
    }

    benchmark_csv = resolve_path(d_cfg["paths"]["benchmark_csv"])
    upsert_benchmark_row(
        benchmark_csv,
        {
            "experiment_id": experiment_id,
            "model_name": model_name,
            "split": "val",
            "seed": seed,
            "threshold": 0.50,
            "n_samples": val_metrics["n_samples"],
            "n_positives": val_metrics["n_positives"],
            "macro_f1": val_metrics["macro_f1"],
            "macro_f1_ci95": _fmt_ci(val_ci, "macro_f1"),
            "recall": val_metrics["recall"],
            "recall_ci95": _fmt_ci(val_ci, "recall"),
            "precision": val_metrics["precision"],
            "f1_pos": val_metrics["f1_pos"],
            "accuracy": val_metrics["accuracy"],
            "pr_auc": val_metrics["pr_auc"],
            "pr_auc_ci95": _fmt_ci(val_ci, "pr_auc"),
            "throughput_para_per_sec": run_info["throughput_para_per_sec"],
            "git_commit": git_commit,
            "notes": f"zero-shot ({run_info['device']}, max_length={max_length})",
        },
    )

    if eval_external:
        ext_texts, ext_labels = load_external_climatebert_test()
        ext_probs, ext_info = predict_proba_transformer(
            texts=ext_texts,
            model_name=model_name,
            max_length=max_length,
            batch_size=batch_size,
        )
        ext_preds = (ext_probs >= 0.50).astype(int)
        ext_metrics = compute_binary_metrics(ext_labels, ext_preds, ext_probs)
        ext_ci = bootstrap_confidence_intervals(ext_labels, ext_preds, ext_probs, n_bootstrap=1000, seed=seed)
        payload["external_climatebert_test_metrics"] = ext_metrics
        payload["external_climatebert_test_ci95"] = ext_ci
        payload["external_inference_info"] = ext_info
        logger.info(
            "External climatebert/climate_detection test (n=%d): %s",
            len(ext_labels),
            format_metrics_summary(ext_metrics),
        )
        upsert_benchmark_row(
            benchmark_csv,
            {
                "experiment_id": experiment_id,
                "model_name": model_name,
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
                "throughput_para_per_sec": ext_info["throughput_para_per_sec"],
                "git_commit": git_commit,
                "notes": "100% human-labeled external benchmark (climatebert/climate_detection test)",
            },
        )

    run_dir = resolve_path("reports/runs") / experiment_id / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_json = run_dir / "val_metrics.json"
    metrics_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    logger.info(
        "%s VAL (@0.50, %.2f para/s): %s",
        experiment_id,
        run_info["throughput_para_per_sec"],
        format_metrics_summary(val_metrics),
    )
    logger.info(
        "%s VAL tuned (@%.2f): %s",
        experiment_id,
        val_thr_best["threshold"],
        format_metrics_summary(val_thr_best["metrics"]),
    )
    logger.info("Metrics written -> %s", metrics_json)
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate E2 zero-shot ClimateBERT detector on CPU/GPU.")
    parser.add_argument("--config", type=str, default="configs/climatebert.yaml")
    parser.add_argument("--data-config", type=str, default="configs/data.yaml")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument(
        "--eval-external",
        action="store_true",
        help="Also evaluate on external human-labeled climatebert/climate_detection test set.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_zero_shot_climatebert(
        climatebert_config_path=args.config,
        data_config_path=args.data_config,
        batch_size=args.batch_size,
        max_length=args.max_length,
        eval_external=args.eval_external,
    )


if __name__ == "__main__":
    main()
