"""Fine-tune a sequence classifier without accessing the sacred test split.

Usage:
    python -m climatescope.training.train_transformer --experiment E3
    python -m climatescope.training.train_transformer --experiment E5b --eval-external
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from climatescope.evaluation.metrics import (
    bootstrap_confidence_intervals,
    compute_binary_metrics,
    find_best_threshold,
)
from climatescope.training._transformer_utils import (
    TokenizedTextDataset,
    ensure_fp32_model,
    get_device,
    get_git_commit_hash,
    prune_epoch_checkpoints,
    restore_training_checkpoint,
    save_training_checkpoint,
    seed_everything,
    to_device,
    write_json,
)
from climatescope.training.baseline import BENCHMARK_COLUMNS, _fmt_ci, upsert_benchmark_row
from climatescope.utils import get_logger, load_config, resolve_path

logger = get_logger(__name__)


def _load_train_val_frames(labels_path: str | Path, splits_path: str | Path) -> dict[str, pd.DataFrame]:
    """Load only train/validation IDs; never materialize the private test frame."""
    labels_file = resolve_path(labels_path)
    split_file = resolve_path(splits_path)
    if not labels_file.is_file():
        raise FileNotFoundError(f"Unified labels CSV not found: {labels_file}")
    if not split_file.is_file():
        raise FileNotFoundError(f"Company split file not found: {split_file}")
    columns = pd.read_csv(labels_file, nrows=0).columns
    required = {"paragraph_id", "company", "text", "label"}
    missing = required.difference(columns)
    if missing:
        raise ValueError(f"Labels CSV is missing required columns: {sorted(missing)}")
    payload = json.loads(split_file.read_text(encoding="utf-8"))
    ids_by_split = payload.get("paragraph_ids", {})
    companies_by_split = payload.get("companies", {})
    if not all(name in ids_by_split and name in companies_by_split for name in ("train", "val", "test")):
        raise ValueError("splits.json must define paragraph IDs and company lists for all splits.")
    train_ids = list(map(str, ids_by_split["train"]))
    val_ids = list(map(str, ids_by_split["val"]))
    if set(train_ids) & set(val_ids):
        raise ValueError("Train and validation paragraph IDs overlap.")
    if set(map(str, companies_by_split["train"])) & set(map(str, companies_by_split["val"])):
        raise ValueError("Train and validation company lists overlap.")
    selected_ids = set(train_ids) | set(val_ids)
    selected_chunks: list[pd.DataFrame] = []
    for chunk in pd.read_csv(labels_file, chunksize=50_000):
        chunk["paragraph_id"] = chunk["paragraph_id"].astype(str)
        subset = chunk.loc[chunk["paragraph_id"].isin(selected_ids)]
        if not subset.empty:
            selected_chunks.append(subset)
    if not selected_chunks:
        raise KeyError(f"No train or validation rows found in {labels_file}.")
    selected = pd.concat(selected_chunks, ignore_index=True)
    if selected["paragraph_id"].duplicated().any():
        raise ValueError("Labels CSV contains duplicate paragraph_id values in train/validation.")
    indexed = selected.set_index("paragraph_id", drop=False)
    result: dict[str, pd.DataFrame] = {}
    for split_name, ids in (("train", train_ids), ("val", val_ids)):
        missing_ids = sorted(set(ids) - set(indexed.index))
        if missing_ids:
            raise KeyError(
                f"Split '{split_name}' references {len(missing_ids)} IDs missing from {labels_file}."
            )
        subset = indexed.loc[ids].reset_index(drop=True)
        expected = set(map(str, companies_by_split[split_name]))
        actual = set(subset["company"].astype(str))
        if actual != expected:
            raise ValueError(
                f"Company mismatch in '{split_name}': expected {sorted(expected)}, got {sorted(actual)}."
            )
        result[split_name] = subset
    for split_name, subset in result.items():
        if subset["text"].isna().any() or subset["text"].astype(str).str.strip().eq("").any():
            raise ValueError(f"Split '{split_name}' contains empty text.")
        labels = set(pd.to_numeric(subset["label"], errors="raise").astype(int).unique())
        if not labels.issubset({0, 1}):
            raise ValueError(f"Split '{split_name}' has non-binary labels: {sorted(labels)}")
    return result


def _evaluate_classifier(
    model: Any,
    loader: DataLoader,
    device: torch.device,
    max_batches: int | None = None,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    model.eval()
    labels: list[int] = []
    probabilities: list[float] = []
    losses: list[float] = []
    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            batch = to_device(batch, device)
            outputs = model(**batch)
            losses.append(float(outputs.loss.detach().cpu()))
            labels.extend(batch["labels"].detach().cpu().tolist())
            probabilities.extend(torch.softmax(outputs.logits, dim=-1)[:, 1].detach().cpu().tolist())
            if max_batches is not None and batch_index + 1 >= max_batches:
                break
    if not labels:
        raise ValueError("Classifier evaluation loader produced no examples.")
    y_true = np.asarray(labels, dtype=int)
    y_prob = np.asarray(probabilities, dtype=float)
    y_pred = (y_prob >= 0.5).astype(int)
    metrics = compute_binary_metrics(y_true, y_pred, y_prob)
    metrics["loss"] = round(sum(losses) / len(losses), 6)
    return metrics, y_true, y_prob


def _load_external_test() -> tuple[list[str], list[int]]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError("External evaluation requires the optional 'datasets' dependency.") from exc
    dataset = load_dataset("climatebert/climate_detection", split="test")
    if "text" not in dataset.column_names or "label" not in dataset.column_names:
        raise ValueError(
            "climatebert/climate_detection test split must contain 'text' and 'label' columns."
        )
    return list(map(str, dataset["text"])), list(map(int, dataset["label"]))


def _sanitize_run_tag(run_tag: str | None) -> str:
    if not run_tag:
        return ""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(run_tag).strip()).strip("_")
    if not cleaned:
        raise ValueError(f"Invalid run_tag: {run_tag!r}")
    return cleaned


def _resolve_model_source(
    experiment: dict[str, Any],
    init_model_path: str | Path | None = None,
) -> str:
    configured = init_model_path if init_model_path is not None else experiment.get("init_model_path")
    if configured:
        local_path = resolve_path(str(configured))
        if not local_path.is_dir():
            raise FileNotFoundError(f"Configured model initialization checkpoint not found: {local_path}")
        return str(local_path)
    return str(experiment["base_model_name"])


def run_training(
    config_path: str | Path = "configs/dapt_distilroberta.yaml",
    experiment: str = "E5a",
    seed: int | None = None,
    labels_path: str | Path | None = None,
    splits_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    metrics_path: str | Path | None = None,
    resume_from_checkpoint: str | Path | None = None,
    max_steps: int | None = None,
    max_eval_batches: int | None = None,
    num_train_epochs: int | None = None,
    learning_rate: float | None = None,
    max_length: int | None = None,
    init_model_path: str | Path | None = None,
    run_tag: str | None = None,
    skip_if_exists: bool = False,
    update_benchmark: bool = True,
    keep_last_checkpoint: bool | None = None,
    cleanup_checkpoints_on_finish: bool | None = None,
    eval_external: bool = False,
) -> dict[str, Any]:
    """Fine-tune one configured model using train/val only and save val metrics."""
    cfg = load_config(config_path)
    if experiment not in cfg.get("experiments", {}):
        raise ValueError(
            f"Unknown experiment {experiment!r}; configured experiments: "
            f"{sorted(cfg.get('experiments', {}))}"
        )
    exp_cfg = cfg["experiments"][experiment]
    train_cfg = dict(cfg["training"])
    if learning_rate is not None:
        if float(learning_rate) <= 0:
            raise ValueError(f"learning_rate must be positive, got {learning_rate}.")
        train_cfg["learning_rate"] = float(learning_rate)
    if max_length is not None:
        if int(max_length) <= 0:
            raise ValueError(f"max_length must be positive, got {max_length}.")
        train_cfg["max_length"] = int(max_length)
    if num_train_epochs is not None:
        if int(num_train_epochs) <= 0:
            raise ValueError(f"num_train_epochs must be positive, got {num_train_epochs}.")
        train_cfg["num_train_epochs"] = int(num_train_epochs)

    actual_seed = int(seed if seed is not None else cfg.get("seed", 42))
    safe_tag = _sanitize_run_tag(run_tag)
    base_exp_id = str(exp_cfg["experiment_id"])
    rel_subpath = (
        Path(base_exp_id) / safe_tag / f"seed_{actual_seed}"
        if safe_tag
        else Path(base_exp_id) / f"seed_{actual_seed}"
    )
    destination = resolve_path(output_dir or Path(cfg["paths"]["artifacts_dir"]) / rel_subpath)
    report_file = resolve_path(
        metrics_path or Path(cfg["paths"]["runs_dir"]) / rel_subpath / "val_metrics.json"
    )
    if skip_if_exists and resume_from_checkpoint is None and report_file.is_file():
        cached = json.loads(report_file.read_text(encoding="utf-8"))
        logger.info(
            "Skipping %s (tag=%s, seed=%d): existing metrics found (macro_f1=%.4f).",
            base_exp_id,
            safe_tag or "default",
            actual_seed,
            float(cached.get("best_macro_f1", 0.0)),
        )
        return cached

    seed_everything(actual_seed)
    if bool(train_cfg.get("fp16", False)) or bool(train_cfg.get("bf16", False)):
        raise ValueError("Phase 8/9 fine-tuning is FP32-only; disable fp16 and bf16 in the config.")

    frames = _load_train_val_frames(
        labels_path or cfg["paths"]["labels_csv"],
        splits_path or cfg["paths"]["splits_json"],
    )
    train_texts = frames["train"]["text"].astype(str).tolist()
    train_labels = pd.to_numeric(frames["train"]["label"], errors="raise").astype(int).tolist()
    val_texts = frames["val"]["text"].astype(str).tolist()
    val_labels = pd.to_numeric(frames["val"]["label"], errors="raise").astype(int).tolist()

    try:
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            DataCollatorWithPadding,
            get_scheduler,
        )
    except ImportError as exc:
        raise ImportError("Transformer fine-tuning requires the optional 'ml' dependencies.") from exc

    checkpoint_path = resolve_path(resume_from_checkpoint) if resume_from_checkpoint else None
    model_source = (
        str(checkpoint_path)
        if checkpoint_path
        else _resolve_model_source(exp_cfg, init_model_path=init_model_path)
    )
    tokenizer = AutoTokenizer.from_pretrained(model_source, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_source,
        num_labels=2,
        id2label={0: "not_climate", 1: "climate"},
        label2id={"not_climate": 0, "climate": 1},
    )
    resolved_max_length = int(train_cfg["max_length"])
    train_dataset = TokenizedTextDataset(train_texts, tokenizer, resolved_max_length, train_labels)
    val_dataset = TokenizedTextDataset(val_texts, tokenizer, resolved_max_length, val_labels)
    collator = DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt")
    batch_size = int(train_cfg["per_device_train_batch_size"])
    eval_batch_size = int(train_cfg["per_device_eval_batch_size"])
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collator,
    )
    val_loader = DataLoader(val_dataset, batch_size=eval_batch_size, collate_fn=collator)

    epochs = int(train_cfg["num_train_epochs"])
    grad_accum = int(train_cfg["gradient_accumulation_steps"])
    if epochs <= 0 or grad_accum <= 0:
        raise ValueError("num_train_epochs and gradient_accumulation_steps must be positive.")
    updates_per_epoch = math.ceil(len(train_loader) / grad_accum)
    total_steps = max_steps if max_steps is not None else updates_per_epoch * epochs
    if total_steps <= 0:
        raise ValueError("max_steps must be positive when supplied.")

    device = get_device()
    ensure_fp32_model(model).to(device)
    model_dtype = str(next(model.parameters()).dtype)
    resolved_lr = float(train_cfg["learning_rate"])
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=resolved_lr,
        weight_decay=float(train_cfg.get("weight_decay", 0.01)),
    )
    scheduler = get_scheduler(
        name=str(train_cfg.get("lr_scheduler_type", "linear")),
        optimizer=optimizer,
        num_warmup_steps=int(total_steps * float(train_cfg.get("warmup_ratio", 0.0))),
        num_training_steps=total_steps,
    )
    start_epoch = 0
    global_step = 0
    best_macro_f1 = -1.0
    best_epoch = 0
    stale_epochs = 0
    epoch_records: list[dict[str, Any]] = []
    if checkpoint_path is not None:
        state = restore_training_checkpoint(checkpoint_path, optimizer, scheduler)
        start_epoch = int(state["epoch"]) + 1
        global_step = int(state["global_step"])
        best_macro_f1 = float(state["best_macro_f1"])
        best_epoch = int(state["best_epoch"])
        stale_epochs = int(state["stale_epochs"])
        epoch_records = list(state.get("epoch_records", []))

    keep_last = (
        bool(keep_last_checkpoint)
        if keep_last_checkpoint is not None
        else bool(train_cfg.get("keep_last_checkpoint", True))
    )
    cleanup_on_finish = (
        bool(cleanup_checkpoints_on_finish)
        if cleanup_checkpoints_on_finish is not None
        else bool(train_cfg.get("cleanup_checkpoints_on_finish", True))
    )
    best_model_dir = destination / "best_model"
    early_stopping_patience = int(train_cfg["early_stopping_patience"])
    min_epochs = min(epochs, int(train_cfg.get("min_epochs", 5)))
    started = time.perf_counter()
    stopped = False

    logger.info(
        "Fine-tuning %s | tag=%s | seed=%d | lr=%.2e | max_len=%d | epochs=%d | device=%s | dtype=%s | train=%d | val=%d | model=%s",
        base_exp_id,
        safe_tag or "default",
        actual_seed,
        resolved_lr,
        resolved_max_length,
        epochs,
        device,
        model_dtype,
        len(train_dataset),
        len(val_dataset),
        model_source,
    )
    for epoch in range(start_epoch, epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        epoch_losses: list[float] = []
        for batch_index, batch in enumerate(train_loader):
            outputs = model(**to_device(batch, device))
            loss = outputs.loss
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite classifier loss at epoch {epoch + 1}, batch {batch_index + 1}, "
                    f"global_step {global_step} (dtype={model_dtype}, lr={resolved_lr:.2e})."
                )
            epoch_losses.append(float(loss.detach().cpu()))
            group_start = (batch_index // grad_accum) * grad_accum
            group_size = min(grad_accum, len(train_loader) - group_start)
            (loss / group_size).backward()
            is_update = (batch_index + 1) % grad_accum == 0 or batch_index + 1 == len(train_loader)
            if is_update:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if max_steps is not None and global_step >= max_steps:
                    stopped = True
                    break

        if not epoch_losses:
            raise RuntimeError("Classifier training loader produced no batches.")
        val_metrics, _, _ = _evaluate_classifier(model, val_loader, device, max_eval_batches)
        train_loss = sum(epoch_losses) / len(epoch_losses)
        score = float(val_metrics["macro_f1"])
        improved = score > best_macro_f1
        if improved:
            best_macro_f1 = score
            best_epoch = epoch + 1
            stale_epochs = 0
            best_model_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(best_model_dir)
            tokenizer.save_pretrained(best_model_dir)
        else:
            stale_epochs += 1
        epoch_records.append(
            {
                "epoch": epoch + 1,
                "train_loss": round(train_loss, 6),
                "val_metrics": val_metrics,
            }
        )
        checkpoint_dir = destination / f"checkpoint-epoch-{epoch + 1}"
        save_training_checkpoint(
            model,
            tokenizer,
            optimizer,
            scheduler,
            checkpoint_dir,
            {
                "epoch": epoch,
                "global_step": global_step,
                "best_macro_f1": best_macro_f1,
                "best_epoch": best_epoch,
                "stale_epochs": stale_epochs,
                "epoch_records": [*epoch_records],
            },
        )
        if keep_last:
            prune_epoch_checkpoints(destination, keep_checkpoint=checkpoint_dir)
        logger.info(
            "Epoch %d/%d | train loss=%.4f | val macro_f1=%.4f | recall=%.4f | precision=%.4f",
            epoch + 1,
            epochs,
            train_loss,
            val_metrics["macro_f1"],
            val_metrics["recall"],
            val_metrics["precision"],
        )
        if stopped or (epoch + 1 >= min_epochs and stale_epochs >= early_stopping_patience):
            break
    if not best_model_dir.is_dir():
        raise RuntimeError("No best classifier checkpoint was produced.")

    best_model = ensure_fp32_model(
        AutoModelForSequenceClassification.from_pretrained(best_model_dir)
    ).to(device)
    final_val_metrics, y_val_true, y_val_prob = _evaluate_classifier(
        best_model,
        val_loader,
        device,
        max_eval_batches,
    )
    val_ci95: dict[str, dict[str, float]] = {}
    val_threshold_analysis: dict[str, Any] = {}
    if max_eval_batches is None and len(y_val_true) >= 10:
        y_val_pred = (y_val_prob >= 0.5).astype(int)
        val_ci95 = bootstrap_confidence_intervals(
            y_val_true,
            y_val_pred,
            y_val_prob,
            seed=actual_seed,
        )
        val_threshold_analysis = {
            "best_macro_f1": find_best_threshold(
                y_val_true, y_val_prob, metric="macro_f1"
            ),
            "recall_ge_90": find_best_threshold(
                y_val_true, y_val_prob, metric="macro_f1", min_recall=0.90
            ),
        }

    external_metrics = None
    if eval_external:
        external_texts, external_labels = _load_external_test()
        external_dataset = TokenizedTextDataset(
            external_texts,
            tokenizer,
            max_length=resolved_max_length,
            labels=external_labels,
        )
        external_loader = DataLoader(
            external_dataset,
            batch_size=eval_batch_size,
            collate_fn=collator,
        )
        external_metrics, _, _ = _evaluate_classifier(best_model, external_loader, device)
        external_path = report_file.with_name("external_climatebert_test_metrics.json")
        write_json(
            external_path,
            {
                "experiment_id": base_exp_id,
                "run_tag": safe_tag,
                "seed": actual_seed,
                "dataset": "climatebert/climate_detection:test",
                "metrics": external_metrics,
            },
        )

    if cleanup_on_finish:
        prune_epoch_checkpoints(destination, keep_checkpoint=None)

    benchmark_experiment_id = f"{base_exp_id}__{safe_tag}" if safe_tag else base_exp_id
    metrics: dict[str, Any] = {
        "experiment_id": base_exp_id,
        "benchmark_experiment_id": benchmark_experiment_id,
        "experiment_key": experiment,
        "run_tag": safe_tag,
        "seed": actual_seed,
        "base_model_name": str(exp_cfg["base_model_name"]),
        "initialization_checkpoint": str(
            init_model_path if init_model_path is not None else exp_cfg.get("init_model_path", "")
        ),
        "split": "val",
        "threshold": 0.5,
        "best_epoch": best_epoch,
        "best_macro_f1": round(best_macro_f1, 4),
        "training_config": dict(train_cfg),
        "val_metrics": final_val_metrics,
        "val_ci95": val_ci95,
        "val_threshold_analysis": val_threshold_analysis,
        "epochs": epoch_records,
        "n_train": len(train_dataset),
        "n_val": len(val_dataset),
        "train_companies": sorted(frames["train"]["company"].astype(str).unique().tolist()),
        "val_companies": sorted(frames["val"]["company"].astype(str).unique().tolist()),
        "test_split_accessed": False,
        "device": str(device),
        "model_dtype": model_dtype,
        "training_seconds": round(time.perf_counter() - started, 3),
        "git_commit": get_git_commit_hash(),
        "best_model_dir": str(best_model_dir),
        "external_metrics": external_metrics,
    }
    write_json(report_file, metrics)
    if update_benchmark and max_steps is None:
        benchmark_row = {column: "" for column in BENCHMARK_COLUMNS}
        benchmark_row.update(
            {
                "experiment_id": benchmark_experiment_id,
                "model_name": metrics["base_model_name"],
                "split": "val",
                "seed": actual_seed,
                "threshold": 0.5,
                "n_samples": len(val_dataset),
                "n_positives": int(sum(val_labels)),
                "macro_f1": final_val_metrics["macro_f1"],
                "macro_f1_ci95": _fmt_ci(val_ci95, "macro_f1"),
                "recall": final_val_metrics["recall"],
                "recall_ci95": _fmt_ci(val_ci95, "recall"),
                "precision": final_val_metrics["precision"],
                "f1_pos": final_val_metrics["f1_pos"],
                "accuracy": final_val_metrics["accuracy"],
                "pr_auc": final_val_metrics["pr_auc"],
                "pr_auc_ci95": _fmt_ci(val_ci95, "pr_auc"),
                "git_commit": metrics["git_commit"],
                "notes": (
                    f"FP32; lr={resolved_lr:.0e}; max_len={resolved_max_length}; "
                    f"best epoch {best_epoch}/{epochs}; test split not accessed"
                ),
            }
        )
        upsert_benchmark_row(resolve_path(cfg["paths"]["benchmark_csv"]), benchmark_row)
    logger.info("Validation metrics written to %s", report_file)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/dapt_distilroberta.yaml")
    parser.add_argument("--experiment", choices=("E3", "E4", "E5a", "E5b"), default="E5a")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--labels")
    parser.add_argument("--splits")
    parser.add_argument("--output-dir")
    parser.add_argument("--metrics-path")
    parser.add_argument("--resume_from_checkpoint", "--resume-from-checkpoint")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--max-eval-batches", type=int)
    parser.add_argument("--num-train-epochs", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--max-length", type=int)
    parser.add_argument("--init-model-path")
    parser.add_argument("--run-tag")
    parser.add_argument("--skip-if-exists", action="store_true")
    parser.add_argument("--no-benchmark-update", action="store_true")
    parser.add_argument("--keep-all-checkpoints", action="store_true")
    parser.add_argument("--keep-checkpoints-on-finish", action="store_true")
    parser.add_argument("--eval-external", action="store_true")
    args = parser.parse_args()
    run_training(
        config_path=args.config,
        experiment=args.experiment,
        seed=args.seed,
        labels_path=args.labels,
        splits_path=args.splits,
        output_dir=args.output_dir,
        metrics_path=args.metrics_path,
        resume_from_checkpoint=args.resume_from_checkpoint,
        max_steps=args.max_steps,
        max_eval_batches=args.max_eval_batches,
        num_train_epochs=args.num_train_epochs,
        learning_rate=args.learning_rate,
        max_length=args.max_length,
        init_model_path=args.init_model_path,
        run_tag=args.run_tag,
        skip_if_exists=args.skip_if_exists,
        update_benchmark=not args.no_benchmark_update,
        keep_last_checkpoint=False if args.keep_all_checkpoints else None,
        cleanup_checkpoints_on_finish=False if args.keep_checkpoints_on_finish else None,
        eval_external=args.eval_external,
    )


if __name__ == "__main__":
    main()
