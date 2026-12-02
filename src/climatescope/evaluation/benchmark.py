"""Phase 10 single-shot final test benchmark (sacred test + external human test).

Evaluates locked-in models ONCE on:
1. ClimateScope sacred holdout test set (Shell plc + Sims Limited, n=180 unbiased random)
2. External 100% human-labeled `climatebert/climate_detection` test split (n=400)

Computes:
- Binary classification metrics + confusion matrix at fixed threshold (default 0.50;
  never tuned on test)
- Bootstrap 95% confidence intervals (n_bootstrap=1000)
- Per-company and per-sector breakdowns
- Stage 1 gatekeeper token/paragraph reduction statistics
- Commit-safe `test_metrics.json`, `reports/benchmark_results.csv` upserts, and
  gitignored per-paragraph predictions under `artifacts/predictions/` for error analysis.

Usage:
    python -m climatescope.evaluation.benchmark \
        --model-type hf_checkpoint \
        --experiment-key E3 \
        --run-tag lr_3e-5_maxlen_256 \
        --seed 42 \
        --model-path artifacts/E3_climatebert_f/lr_3e-5_maxlen_256/seed_42/best_model \
        --max-length 256 \
        --eval-external
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from climatescope.data.splits import load_split_dataframes
from climatescope.evaluation.metrics import (
    bootstrap_confidence_intervals,
    compute_binary_metrics,
    format_metrics_summary,
)
from climatescope.evaluation.zero_shot_climatebert import resolve_positive_label_index
from climatescope.training._transformer_utils import ensure_fp32_model, get_git_commit_hash
from climatescope.training.baseline import (
    _fmt_ci,
    load_external_climatebert_test,
    run_baseline,
    upsert_benchmark_row,
)
from climatescope.utils import get_logger, load_config, resolve_path, set_seed

logger = get_logger(__name__)


def compute_group_breakdown(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    group_col: str,
) -> dict[str, dict[str, Any]]:
    """Compute binary classification metrics grouped by company or sector."""
    breakdown: dict[str, dict[str, Any]] = {}
    if group_col not in df.columns:
        return breakdown

    for group_val in sorted(df[group_col].astype(str).unique().tolist()):
        mask = (df[group_col].astype(str) == group_val).to_numpy()
        if not np.any(mask):
            continue
        metrics = compute_binary_metrics(y_true[mask], y_pred[mask], y_prob[mask])
        breakdown[group_val] = metrics
    return breakdown


def compute_token_reduction_stats(
    texts: list[str],
    y_pred: np.ndarray,
) -> dict[str, Any]:
    """Estimate Stage 1 -> Stage 2 paragraph and word/token filtering rates."""
    n_total = len(texts)
    if n_total == 0:
        return {
            "n_total_paragraphs": 0,
            "n_passed_paragraphs": 0,
            "n_filtered_paragraphs": 0,
            "paragraph_reduction_pct": 0.0,
            "total_words": 0,
            "passed_words": 0,
            "filtered_words": 0,
            "word_reduction_pct": 0.0,
        }

    word_counts = np.asarray([len(str(t).split()) for t in texts], dtype=int)
    pred_mask = np.asarray(y_pred, dtype=int) == 1
    n_passed = int(pred_mask.sum())
    n_filtered = int(n_total - n_passed)
    total_words = int(word_counts.sum())
    passed_words = int(word_counts[pred_mask].sum())
    filtered_words = int(total_words - passed_words)

    return {
        "n_total_paragraphs": n_total,
        "n_passed_paragraphs": n_passed,
        "n_filtered_paragraphs": n_filtered,
        "paragraph_reduction_pct": round(100.0 * n_filtered / n_total, 2),
        "total_words": total_words,
        "passed_words": passed_words,
        "filtered_words": filtered_words,
        "word_reduction_pct": round(100.0 * filtered_words / max(1, total_words), 2),
    }


def predict_proba_sklearn(
    texts: list[str],
    model_path: Path,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run inference using a saved scikit-learn TF-IDF + LogisticRegression pipeline."""
    if not model_path.is_file():
        raise FileNotFoundError(f"Sklearn model artifact not found: {model_path}")
    loaded = joblib.load(model_path)
    pipeline = loaded["pipeline"] if isinstance(loaded, dict) and "pipeline" in loaded else loaded
    t0 = time.perf_counter()
    probs = pipeline.predict_proba(texts)[:, 1]
    elapsed_s = max(1e-6, time.perf_counter() - t0)
    info = {
        "backend": "sklearn",
        "device": "cpu",
        "model_path": str(model_path),
        "elapsed_seconds": round(elapsed_s, 4),
        "throughput_para_per_sec": round(len(texts) / elapsed_s, 2),
    }
    return np.asarray(probs, dtype=float), info


def predict_proba_hf(
    texts: list[str],
    model_name_or_path: str | Path,
    max_length: int = 512,
    batch_size: int = 16,
    device: str | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run FP32 dynamic-padding inference for a Hugging Face classifier or local checkpoint."""
    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model_ref = str(model_name_or_path)
    tokenizer = AutoTokenizer.from_pretrained(model_ref)
    model = AutoModelForSequenceClassification.from_pretrained(model_ref)
    ensure_fp32_model(model)
    model.to(resolved_device)
    model.eval()

    id2label = getattr(model.config, "id2label", {0: "no", 1: "yes"})
    pos_idx = resolve_positive_label_index(id2label)

    all_probs: list[float] = []
    if resolved_device.startswith("cuda"):
        torch.cuda.synchronize()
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
    if resolved_device.startswith("cuda"):
        torch.cuda.synchronize()
    elapsed_s = max(1e-6, time.perf_counter() - t0)

    info = {
        "backend": "transformers_fp32",
        "device": resolved_device,
        "model_ref": model_ref,
        "id2label": {str(k): str(v) for k, v in id2label.items()},
        "positive_index": pos_idx,
        "max_length": max_length,
        "batch_size": batch_size,
        "elapsed_seconds": round(elapsed_s, 4),
        "throughput_para_per_sec": round(len(texts) / elapsed_s, 2),
    }
    return np.asarray(all_probs, dtype=float), info


def save_predictions_csv(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    output_path: Path,
) -> Path:
    """Save gitignored per-paragraph test predictions for error analysis."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame(
        {
            "paragraph_id": df["paragraph_id"].astype(str).tolist(),
            "company": df["company"].astype(str).tolist() if "company" in df.columns else "",
            "sector": df["sector"].astype(str).tolist() if "sector" in df.columns else "",
            "doc_id": df["doc_id"].astype(str).tolist() if "doc_id" in df.columns else "",
            "page": df["page"].tolist() if "page" in df.columns else -1,
            "word_count": [len(str(t).split()) for t in df["text"].astype(str).tolist()],
            "true_label": y_true.astype(int).tolist(),
            "pred_label": y_pred.astype(int).tolist(),
            "prob_climate": np.round(y_prob.astype(float), 6).tolist(),
            "text": df["text"].astype(str).tolist(),
        }
    )
    out.to_csv(output_path, index=False, encoding="utf-8")
    return output_path


def resolve_experiment_identity(
    model_type: str,
    experiment_key: str | None,
    run_tag: str | None,
    model_path: str | None,
    dapt_config: dict[str, Any],
) -> tuple[str, str, str]:
    """Return `(experiment_id, benchmark_experiment_id, display_model_name)`."""
    if model_type == "sklearn":
        exp_id = "E1_tfidf_logreg"
        return exp_id, exp_id, "TF-IDF + LogisticRegression"

    if model_type == "hf_zeroshot":
        exp_id = "E2_climatebert_zeroshot"
        model_name = model_path or "climatebert/distilroberta-base-climate-detector"
        return exp_id, exp_id, model_name

    if not experiment_key:
        raise ValueError("--experiment-key is required for model_type='hf_checkpoint'.")
    experiments = dapt_config.get("experiments", {})
    if experiment_key not in experiments:
        raise ValueError(f"Unknown experiment_key '{experiment_key}'. Expected one of {sorted(experiments)}.")
    exp_cfg = experiments[experiment_key]
    exp_id = str(exp_cfg["experiment_id"])
    base_model_name = str(exp_cfg["base_model_name"])
    clean_tag = (run_tag or "").strip()
    bench_id = f"{exp_id}__{clean_tag}" if clean_tag else exp_id
    return exp_id, bench_id, base_model_name


def evaluate_model_on_test(
    *,
    model_type: str,
    model_path: str | Path | None = None,
    experiment_key: str | None = None,
    run_tag: str | None = None,
    seed: int = 42,
    threshold: float = 0.50,
    max_length: int = 512,
    batch_size: int = 16,
    device: str | None = None,
    eval_external: bool = False,
    n_bootstrap: int = 1000,
    train_e1_if_missing: bool = False,
    labels_csv: str | Path | None = None,
    splits_json: str | Path | None = None,
    benchmark_csv: str | Path | None = None,
    runs_dir: str | Path | None = None,
    predictions_dir: str | Path | None = None,
    data_config_path: str | Path = "configs/data.yaml",
    dapt_config_path: str | Path = "configs/dapt_distilroberta.yaml",
    update_benchmark: bool = True,
) -> dict[str, Any]:
    """Evaluate a single locked-in model ONCE on the sacred test split."""
    set_seed(seed)
    d_cfg = load_config(data_config_path)
    dapt_cfg = load_config(dapt_config_path)

    labels_path = resolve_path(labels_csv or d_cfg["paths"]["annotations_csv"])
    splits_path = resolve_path(splits_json or d_cfg["paths"]["splits_json"])
    bench_path = resolve_path(benchmark_csv or d_cfg["paths"]["benchmark_csv"])
    runs_root = resolve_path(runs_dir or dapt_cfg["paths"]["runs_dir"])
    preds_root = resolve_path(predictions_dir or (Path(d_cfg["paths"]["artifacts_dir"]) / "predictions"))

    exp_id, bench_exp_id, model_name = resolve_experiment_identity(
        model_type=model_type,
        experiment_key=experiment_key,
        run_tag=run_tag,
        model_path=str(model_path) if model_path is not None else None,
        dapt_config=dapt_cfg,
    )

    frames = load_split_dataframes(labels_csv=labels_path, splits_json=splits_path)
    test_df = frames["test"].reset_index(drop=True)
    test_texts = test_df["text"].astype(str).tolist()
    test_labels = test_df["label"].astype(int).to_numpy()

    if model_type == "sklearn":
        artifact_path = resolve_path(
            model_path or (Path(d_cfg["paths"]["artifacts_dir"]) / "E1_tfidf_logreg" / f"seed_{seed}" / "model.joblib")
        )
        if not artifact_path.is_file() and train_e1_if_missing:
            logger.info("E1 artifact missing at %s; training deterministic E1 on train/val first.", artifact_path)
            run_baseline(data_config_path=data_config_path, eval_external=False)
        test_probs, infer_info = predict_proba_sklearn(test_texts, artifact_path)
    elif model_type == "hf_zeroshot":
        model_ref = str(model_path or "climatebert/distilroberta-base-climate-detector")
        test_probs, infer_info = predict_proba_hf(
            texts=test_texts,
            model_name_or_path=model_ref,
            max_length=max_length,
            batch_size=batch_size,
            device=device,
        )
    elif model_type == "hf_checkpoint":
        if model_path is None:
            raise ValueError("--model-path is required when model_type='hf_checkpoint'.")
        ckpt_path = resolve_path(model_path)
        if not ckpt_path.is_dir():
            raise FileNotFoundError(f"Transformer checkpoint directory not found: {ckpt_path}")
        test_probs, infer_info = predict_proba_hf(
            texts=test_texts,
            model_name_or_path=ckpt_path,
            max_length=max_length,
            batch_size=batch_size,
            device=device,
        )
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")

    test_preds = (test_probs >= threshold).astype(int)
    test_metrics = compute_binary_metrics(test_labels, test_preds, test_probs)
    test_ci = bootstrap_confidence_intervals(
        test_labels,
        test_preds,
        test_probs,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    per_company = compute_group_breakdown(test_df, test_labels, test_preds, test_probs, "company")
    per_sector = compute_group_breakdown(test_df, test_labels, test_preds, test_probs, "sector")
    token_reduction = compute_token_reduction_stats(test_texts, test_preds)
    git_commit = get_git_commit_hash()

    preds_file = preds_root / f"{bench_exp_id}_seed_{seed}_test_preds.csv"
    save_predictions_csv(test_df, test_labels, test_preds, test_probs, preds_file)

    payload: dict[str, Any] = {
        "experiment_id": exp_id,
        "benchmark_experiment_id": bench_exp_id,
        "experiment_key": experiment_key or exp_id,
        "run_tag": (run_tag or "").strip(),
        "model_type": model_type,
        "model_name": model_name,
        "seed": seed,
        "split": "test",
        "threshold": threshold,
        "max_length": max_length if model_type != "sklearn" else None,
        "git_commit": git_commit,
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "inference_info": infer_info,
        "test_metrics": test_metrics,
        "test_ci95": test_ci,
        "per_company_metrics": per_company,
        "per_sector_metrics": per_sector,
        "stage1_token_reduction": token_reduction,
        "predictions_path": str(preds_file),
    }

    if update_benchmark:
        notes_parts = [f"single-shot sacred test ({infer_info['device']})"]
        if model_type != "sklearn":
            notes_parts.append(f"max_len={max_length}")
        if run_tag:
            notes_parts.append(f"tag={run_tag}")
        upsert_benchmark_row(
            bench_path,
            {
                "experiment_id": bench_exp_id,
                "model_name": model_name,
                "split": "test",
                "seed": seed,
                "threshold": threshold,
                "n_samples": test_metrics["n_samples"],
                "n_positives": test_metrics["n_positives"],
                "macro_f1": test_metrics["macro_f1"],
                "macro_f1_ci95": _fmt_ci(test_ci, "macro_f1"),
                "recall": test_metrics["recall"],
                "recall_ci95": _fmt_ci(test_ci, "recall"),
                "precision": test_metrics["precision"],
                "f1_pos": test_metrics["f1_pos"],
                "accuracy": test_metrics["accuracy"],
                "pr_auc": test_metrics["pr_auc"],
                "pr_auc_ci95": _fmt_ci(test_ci, "pr_auc"),
                "throughput_para_per_sec": infer_info["throughput_para_per_sec"],
                "git_commit": git_commit,
                "notes": "; ".join(notes_parts),
            },
        )

    if eval_external:
        ext_texts, ext_labels_list = load_external_climatebert_test()
        ext_labels = np.asarray(ext_labels_list, dtype=int)
        if model_type == "sklearn":
            ext_probs, ext_info = predict_proba_sklearn(ext_texts, artifact_path)
        elif model_type == "hf_zeroshot":
            ext_probs, ext_info = predict_proba_hf(
                texts=ext_texts,
                model_name_or_path=model_ref,
                max_length=max_length,
                batch_size=batch_size,
                device=device,
            )
        else:
            ext_probs, ext_info = predict_proba_hf(
                texts=ext_texts,
                model_name_or_path=ckpt_path,
                max_length=max_length,
                batch_size=batch_size,
                device=device,
            )
        ext_preds = (ext_probs >= threshold).astype(int)
        ext_metrics = compute_binary_metrics(ext_labels, ext_preds, ext_probs)
        ext_ci = bootstrap_confidence_intervals(
            ext_labels,
            ext_preds,
            ext_probs,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
        payload["external_climatebert_test_metrics"] = ext_metrics
        payload["external_climatebert_test_ci95"] = ext_ci
        payload["external_inference_info"] = ext_info

        logger.info(
            "%s EXTERNAL climatebert/climate_detection test (n=%d): %s",
            bench_exp_id,
            len(ext_labels),
            format_metrics_summary(ext_metrics),
        )
        if update_benchmark:
            upsert_benchmark_row(
                bench_path,
                {
                    "experiment_id": bench_exp_id,
                    "model_name": model_name,
                    "split": "external_climatebert_test",
                    "seed": seed,
                    "threshold": threshold,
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

    clean_tag = (run_tag or "").strip()
    if clean_tag:
        run_dir = runs_root / exp_id / clean_tag / f"seed_{seed}"
    else:
        run_dir = runs_root / exp_id / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    out_json = run_dir / "test_metrics.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    logger.info(
        "%s SACRED TEST (n=%d, @%.2f, %.2f para/s): %s | word_reduction=%.1f%%",
        bench_exp_id,
        test_metrics["n_samples"],
        threshold,
        infer_info["throughput_para_per_sec"],
        format_metrics_summary(test_metrics),
        token_reduction["word_reduction_pct"],
    )
    logger.info("Test metrics written -> %s", out_json)
    return payload


def summarize_multiseed_test(
    runs_dir: str | Path = "reports/runs",
    output_json: str | Path = "reports/diagnostics/phase10_test_summary.json",
) -> dict[str, Any]:
    """Aggregate all `test_metrics.json` files into a commit-safe summary."""
    runs_root = resolve_path(runs_dir)
    records: list[dict[str, Any]] = []
    for path in sorted(runs_root.rglob("test_metrics.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if data.get("split") != "test":
            continue
        records.append(data)

    grouped: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        key = str(rec.get("benchmark_experiment_id") or rec.get("experiment_id"))
        grouped.setdefault(key, []).append(rec)

    summary_rows: list[dict[str, Any]] = []
    for bench_id, group in sorted(grouped.items()):
        group_sorted = sorted(group, key=lambda r: int(r.get("seed", 0)))
        seeds = [int(r.get("seed", 0)) for r in group_sorted]
        metric_keys = ("macro_f1", "recall", "precision", "f1_pos", "accuracy", "pr_auc")
        agg: dict[str, Any] = {
            "benchmark_experiment_id": bench_id,
            "experiment_id": group_sorted[0].get("experiment_id"),
            "model_name": group_sorted[0].get("model_name"),
            "max_length": group_sorted[0].get("max_length"),
            "n_seeds": len(seeds),
            "seeds": seeds,
        }
        for mk in metric_keys:
            vals = [
                float(r["test_metrics"][mk])
                for r in group_sorted
                if r.get("test_metrics", {}).get(mk) is not None
            ]
            if vals:
                agg[f"{mk}_mean"] = round(float(np.mean(vals)), 4)
                agg[f"{mk}_std"] = round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else 0.0
        ext_vals = [
            float(r["external_climatebert_test_metrics"]["macro_f1"])
            for r in group_sorted
            if r.get("external_climatebert_test_metrics", {}).get("macro_f1") is not None
        ]
        if ext_vals:
            agg["external_macro_f1_mean"] = round(float(np.mean(ext_vals)), 4)
            agg["external_macro_f1_std"] = (
                round(float(np.std(ext_vals, ddof=1)), 4) if len(ext_vals) > 1 else 0.0
            )
        summary_rows.append(agg)

    summary_rows.sort(key=lambda r: (r.get("macro_f1_mean", 0.0), r.get("recall_mean", 0.0)), reverse=True)
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_test_runs": len(records),
        "leaderboard": summary_rows,
    }
    out_path = resolve_path(output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Phase 10 test summary written -> %s (%d runs)", out_path, len(records))
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 10 single-shot evaluation on sacred test split (+ optional external human test)."
    )
    parser.add_argument(
        "--model-type",
        type=str,
        choices=["sklearn", "hf_zeroshot", "hf_checkpoint"],
        help="Model backend to evaluate.",
    )
    parser.add_argument("--experiment-key", type=str, default=None, help="E3, E4, E5a, or E5b.")
    parser.add_argument("--run-tag", type=str, default=None, help="Run tag (e.g. lr_3e-5_maxlen_256).")
    parser.add_argument("--model-path", type=str, default=None, help="Local checkpoint/joblib path or HF model ID.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=0.50)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", type=str, default=None, choices=["cpu", "cuda"])
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--eval-external", action="store_true")
    parser.add_argument("--train-e1-if-missing", action="store_true")
    parser.add_argument("--data-config", type=str, default="configs/data.yaml")
    parser.add_argument("--dapt-config", type=str, default="configs/dapt_distilroberta.yaml")
    parser.add_argument("--no-benchmark-update", action="store_true")
    parser.add_argument(
        "--summarize-only",
        action="store_true",
        help="Aggregate existing test_metrics.json files into reports/diagnostics/phase10_test_summary.json.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.summarize_only:
        summarize_multiseed_test()
        return
    if not args.model_type:
        raise SystemExit("ERROR: --model-type is required unless --summarize-only is set.")

    evaluate_model_on_test(
        model_type=args.model_type,
        model_path=args.model_path,
        experiment_key=args.experiment_key,
        run_tag=args.run_tag,
        seed=args.seed,
        threshold=args.threshold,
        max_length=args.max_length,
        batch_size=args.batch_size,
        device=args.device,
        eval_external=args.eval_external,
        n_bootstrap=args.n_bootstrap,
        train_e1_if_missing=args.train_e1_if_missing,
        data_config_path=args.data_config,
        dapt_config_path=args.dapt_config,
        update_benchmark=not args.no_benchmark_update,
    )


if __name__ == "__main__":
    main()
