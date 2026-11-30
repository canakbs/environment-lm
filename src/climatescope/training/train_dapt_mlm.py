"""Run train-company-only Mini-DAPT with masked language modeling.

Usage:
    python -m climatescope.training.train_dapt_mlm
    python -m climatescope.training.train_dapt_mlm --resume_from_checkpoint artifacts/E5_dapt_mlm/seed_42/checkpoint-epoch-2
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from climatescope.training._transformer_utils import (
    TokenizedTextDataset,
    ensure_fp32_model,
    get_device,
    get_git_commit_hash,
    perplexity,
    prune_epoch_checkpoints,
    restore_training_checkpoint,
    save_training_checkpoint,
    seed_everything,
    to_device,
    write_json,
)
from climatescope.utils import get_logger, load_config, resolve_path

logger = get_logger(__name__)


def load_corpus(path: str | Path) -> pd.DataFrame:
    """Load a parquet or CSV export and require train-company provenance."""
    corpus_path = resolve_path(path)
    if not corpus_path.is_file():
        raise FileNotFoundError(f"Train-only DAPT corpus not found: {corpus_path}")
    if corpus_path.suffix.lower() == ".parquet":
        corpus = pd.read_parquet(corpus_path)
    elif corpus_path.suffix.lower() == ".csv":
        corpus = pd.read_csv(corpus_path)
    else:
        raise ValueError(f"Expected a parquet or CSV DAPT corpus, got {corpus_path.suffix!r}.")
    if not {"text", "company", "para_type"}.issubset(corpus.columns):
        raise ValueError(
            "DAPT corpus must contain 'text', 'company', and 'para_type' provenance columns."
        )
    if not corpus["para_type"].astype(str).eq("body").all():
        raise ValueError("DAPT corpus contains non-body paragraphs.")
    if corpus.empty or corpus["text"].isna().any() or corpus["text"].astype(str).str.strip().eq("").any():
        raise ValueError("DAPT corpus must contain non-empty paragraph text.")
    return corpus


def validate_train_only_companies(corpus: pd.DataFrame, splits_path: str | Path) -> list[str]:
    """Fail closed if a DAPT input contains any validation or test company."""
    split_file = resolve_path(splits_path)
    if not split_file.is_file():
        raise FileNotFoundError(f"Company split file not found: {split_file}")
    splits = json.loads(split_file.read_text(encoding="utf-8"))
    split_companies = splits.get("companies")
    if not isinstance(split_companies, dict) or not all(
        name in split_companies for name in ("train", "val", "test")
    ):
        raise ValueError("splits.json must define train, val, and test company lists.")
    train = set(map(str, split_companies["train"]))
    heldout = set(map(str, split_companies["val"])) | set(map(str, split_companies["test"]))
    if not train or train & heldout:
        raise ValueError("splits.json has empty training companies or cross-split company overlap.")
    observed = set(corpus["company"].astype(str))
    if observed != train:
        raise ValueError(
            "DAPT corpus must cover exactly the train companies; "
            f"missing={sorted(train - observed)}, unexpected={sorted(observed - train)}"
        )
    if observed & heldout:
        raise ValueError(f"DAPT corpus contains held-out companies: {sorted(observed & heldout)}")
    return sorted(train)


def _evaluate_mlm(
    model: Any,
    loader: DataLoader,
    device: torch.device,
    seed: int,
    max_batches: int | None = None,
) -> float:
    model.eval()
    loss_sum = 0.0
    batches = 0
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        with torch.no_grad():
            for batch in loader:
                outputs = model(**to_device(batch, device))
                loss_sum += float(outputs.loss.detach().cpu())
                batches += 1
                if max_batches is not None and batches >= max_batches:
                    break
    if batches == 0:
        raise ValueError("MLM evaluation loader produced no batches.")
    return loss_sum / batches


def run_dapt(
    config_path: str | Path = "configs/dapt_distilroberta.yaml",
    seed: int | None = None,
    corpus_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    metrics_path: str | Path | None = None,
    resume_from_checkpoint: str | Path | None = None,
    max_steps: int | None = None,
    max_eval_batches: int | None = None,
    num_train_epochs: int | None = None,
    skip_if_exists: bool = False,
    keep_last_checkpoint: bool | None = None,
    cleanup_checkpoints_on_finish: bool | None = None,
) -> dict[str, Any]:
    """Train MLM on a deterministic 90/10 split of train-company paragraphs."""
    cfg = load_config(config_path)
    dapt = cfg["dapt"]
    actual_seed = int(seed if seed is not None else cfg.get("seed", 42))
    destination = resolve_path(
        output_dir
        or Path(cfg["paths"]["artifacts_dir"])
        / str(dapt["experiment_id"])
        / f"seed_{actual_seed}"
    )
    report_file = resolve_path(
        metrics_path
        or Path(cfg["paths"]["runs_dir"])
        / str(dapt["experiment_id"])
        / f"seed_{actual_seed}"
        / "mlm_metrics.json"
    )
    if (
        skip_if_exists
        and resume_from_checkpoint is None
        and (destination / "best_model").is_dir()
        and report_file.is_file()
    ):
        cached = json.loads(report_file.read_text(encoding="utf-8"))
        logger.info(
            "Skipping Mini-DAPT (%s, seed=%d): existing best_model & metrics found (best_perplexity=%.4f).",
            dapt["experiment_id"],
            actual_seed,
            float(cached.get("best_eval_perplexity", 0.0)),
        )
        return cached

    seed_everything(actual_seed)

    data_path = resolve_path(corpus_path or cfg["paths"]["dapt_corpus"])
    split_path = resolve_path(cfg["paths"]["splits_json"])
    corpus = load_corpus(data_path)
    train_companies = validate_train_only_companies(corpus, split_path)
    texts = corpus["text"].astype(str).tolist()
    expected_paragraphs = dapt.get("expected_paragraphs")
    if expected_paragraphs is not None and len(texts) != int(expected_paragraphs):
        raise ValueError(
            f"Expected {expected_paragraphs} train-only paragraphs, found {len(texts)}."
        )
    word_count = sum(len(text.split()) for text in texts)
    expected_words = dapt.get("expected_words")
    if expected_words is not None and word_count != int(expected_words):
        raise ValueError(f"Expected {expected_words} train-only words, found {word_count}.")

    validation_fraction = float(dapt["validation_fraction"])
    if not 0.0 < validation_fraction < 1.0 or len(texts) < 2:
        raise ValueError("MLM validation_fraction must be in (0, 1) and corpus needs 2+ paragraphs.")
    indices = list(range(len(texts)))
    random.Random(actual_seed).shuffle(indices)
    n_validation = min(len(indices) - 1, max(1, round(len(indices) * validation_fraction)))
    val_indices = indices[:n_validation]
    train_indices = indices[n_validation:]

    try:
        from transformers import (
            AutoModelForMaskedLM,
            AutoTokenizer,
            DataCollatorForLanguageModeling,
            get_linear_schedule_with_warmup,
        )
    except ImportError as exc:
        raise ImportError("MLM training requires the optional 'ml' dependencies.") from exc

    checkpoint_path = resolve_path(resume_from_checkpoint) if resume_from_checkpoint else None
    model_name = str(checkpoint_path or dapt["base_model_name"])
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    model = AutoModelForMaskedLM.from_pretrained(model_name)
    if bool(dapt.get("fp16", False)) or bool(dapt.get("bf16", False)):
        raise ValueError("Phase 8 Mini-DAPT is FP32-only; disable fp16 and bf16 in the config.")

    max_length = int(dapt["max_length"])
    dataset = TokenizedTextDataset(texts, tokenizer, max_length=max_length)
    train_dataset = Subset(dataset, train_indices)
    val_dataset = Subset(dataset, val_indices)
    collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=True,
        mlm_probability=float(dapt["mlm_probability"]),
        return_tensors="pt",
    )
    batch_size = int(dapt["per_device_train_batch_size"])
    eval_batch_size = int(dapt["per_device_eval_batch_size"])
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collator,
    )
    val_loader = DataLoader(val_dataset, batch_size=eval_batch_size, collate_fn=collator)

    epochs = int(num_train_epochs or dapt["num_train_epochs"])
    grad_accum = int(dapt["gradient_accumulation_steps"])
    if epochs <= 0 or grad_accum <= 0:
        raise ValueError("num_train_epochs and gradient_accumulation_steps must be positive.")
    updates_per_epoch = math.ceil(len(train_loader) / grad_accum)
    total_steps = max_steps if max_steps is not None else updates_per_epoch * epochs
    if total_steps <= 0:
        raise ValueError("max_steps must be positive when supplied.")
    warmup_steps = int(total_steps * float(dapt.get("warmup_ratio", 0.0)))

    device = get_device()
    ensure_fp32_model(model).to(device)
    model_dtype = next(model.parameters()).dtype
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(dapt["learning_rate"]),
        weight_decay=float(dapt.get("weight_decay", 0.01)),
    )
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    start_epoch = 0
    global_step = 0
    best_eval_loss = float("inf")
    train_loss_history: list[float] = []
    initial_eval_loss: float | None = None
    if checkpoint_path is not None:
        state = restore_training_checkpoint(checkpoint_path, optimizer, scheduler)
        start_epoch = int(state["epoch"]) + 1
        global_step = int(state["global_step"])
        best_eval_loss = float(state["best_eval_loss"])
        train_loss_history = list(state.get("train_loss_history", []))
        initial_eval_loss = state.get("initial_eval_loss")

    keep_last = (
        bool(keep_last_checkpoint)
        if keep_last_checkpoint is not None
        else bool(dapt.get("keep_last_checkpoint", True))
    )
    cleanup_on_finish = (
        bool(cleanup_checkpoints_on_finish)
        if cleanup_checkpoints_on_finish is not None
        else bool(dapt.get("cleanup_checkpoints_on_finish", True))
    )
    if initial_eval_loss is None:
        initial_eval_loss = _evaluate_mlm(
            model, val_loader, device, actual_seed, max_eval_batches
        )
    logger.info(
        "MLM start | device=%s | dtype=%s | train=%d | val=%d | train companies=%d | initial perplexity=%.4f",
        device,
        model_dtype,
        len(train_indices),
        len(val_indices),
        len(train_companies),
        perplexity(initial_eval_loss),
    )

    final_eval_loss = initial_eval_loss
    stopped = False
    for epoch in range(start_epoch, epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        epoch_losses: list[float] = []
        for batch_index, batch in enumerate(train_loader):
            outputs = model(**to_device(batch, device))
            loss = outputs.loss
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite MLM loss at epoch {epoch + 1}.")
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
            raise RuntimeError("MLM training loader produced no batches.")
        final_eval_loss = _evaluate_mlm(
            model, val_loader, device, actual_seed, max_eval_batches
        )
        train_loss = sum(epoch_losses) / len(epoch_losses)
        train_loss_history.append(train_loss)
        if final_eval_loss < best_eval_loss:
            best_eval_loss = final_eval_loss
            model.save_pretrained(destination / "best_model")
            tokenizer.save_pretrained(destination / "best_model")
        checkpoint = destination / f"checkpoint-epoch-{epoch + 1}"
        save_training_checkpoint(
            model,
            tokenizer,
            optimizer,
            scheduler,
            checkpoint,
            {
                "epoch": epoch,
                "global_step": global_step,
                "best_eval_loss": best_eval_loss,
                "initial_eval_loss": initial_eval_loss,
                "train_loss_history": [*train_loss_history],
            },
        )
        if keep_last:
            prune_epoch_checkpoints(destination, keep_checkpoint=checkpoint)
        logger.info(
            "MLM epoch %d/%d | train loss=%.4f | eval loss=%.4f | eval perplexity=%.4f",
            epoch + 1,
            epochs,
            train_loss,
            final_eval_loss,
            perplexity(final_eval_loss),
        )
        if stopped:
            break

    final_eval_loss = _evaluate_mlm(
        model, val_loader, device, actual_seed, max_eval_batches
    )
    if not (destination / "best_model").is_dir():
        raise RuntimeError("No best MLM checkpoint was produced.")
    if cleanup_on_finish:
        prune_epoch_checkpoints(destination, keep_checkpoint=None)
    metrics = {
        "experiment_id": str(dapt["experiment_id"]),
        "seed": actual_seed,
        "base_model_name": str(dapt["base_model_name"]),
        "train_companies": train_companies,
        "n_paragraphs": len(texts),
        "n_words": word_count,
        "n_train_paragraphs": len(train_indices),
        "n_validation_paragraphs": len(val_indices),
        "training_config": dict(dapt),
        "initial_eval_loss": round(initial_eval_loss, 6),
        "initial_eval_perplexity": perplexity(initial_eval_loss),
        "final_eval_loss": round(final_eval_loss, 6),
        "final_eval_perplexity": perplexity(final_eval_loss),
        "best_eval_loss": round(best_eval_loss, 6),
        "best_eval_perplexity": perplexity(best_eval_loss),
        "train_loss_by_epoch": [round(value, 6) for value in train_loss_history],
        "global_step": global_step,
        "device": str(device),
        "git_commit": get_git_commit_hash(),
        "checkpoint_dir": str(destination / "best_model"),
    }
    write_json(report_file, metrics)
    logger.info("Mini-DAPT metrics written to %s", report_file)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/dapt_distilroberta.yaml")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--corpus")
    parser.add_argument("--output-dir")
    parser.add_argument("--metrics-path")
    parser.add_argument("--resume_from_checkpoint", "--resume-from-checkpoint")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--max-eval-batches", type=int)
    parser.add_argument("--num-train-epochs", type=int)
    parser.add_argument("--skip-if-exists", action="store_true")
    parser.add_argument("--keep-all-checkpoints", action="store_true")
    parser.add_argument("--keep-checkpoints-on-finish", action="store_true")
    args = parser.parse_args()
    run_dapt(
        config_path=args.config,
        seed=args.seed,
        corpus_path=args.corpus,
        output_dir=args.output_dir,
        metrics_path=args.metrics_path,
        resume_from_checkpoint=args.resume_from_checkpoint,
        max_steps=args.max_steps,
        max_eval_batches=args.max_eval_batches,
        num_train_epochs=args.num_train_epochs,
        skip_if_exists=args.skip_if_exists,
        keep_last_checkpoint=False if args.keep_all_checkpoints else None,
        cleanup_checkpoints_on_finish=False if args.keep_checkpoints_on_finish else None,
    )


if __name__ == "__main__":
    main()
