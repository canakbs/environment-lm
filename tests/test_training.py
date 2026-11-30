"""Focused tests for train-only corpus exports and Transformer training helpers."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from climatescope.training._transformer_utils import (
    TokenizedTextDataset,
    ensure_fp32_model,
    get_git_commit_hash,
    prune_epoch_checkpoints,
    restore_training_checkpoint,
    save_training_checkpoint,
)
from climatescope.training.export_dapt_corpus import build_train_only_corpus
from climatescope.training.summarize_phase9 import (
    build_phase9_summary,
    render_markdown_summary,
)
from climatescope.training.train_dapt_mlm import validate_train_only_companies
from climatescope.training.train_transformer import (
    _evaluate_classifier,
    _load_train_val_frames,
    _sanitize_run_tag,
)


class TinyTokenizer:
    def __call__(
        self,
        texts: list[str],
        truncation: bool,
        max_length: int,
        padding: bool,
    ) -> dict[str, list[list[int]]]:
        token_ids = [[int(token) for token in text.split()][:max_length] for text in texts]
        return {
            "input_ids": token_ids,
            "attention_mask": [[1] * len(row) for row in token_ids],
        }

    def pad(
        self,
        features: list[dict[str, torch.Tensor]],
        return_tensors: str,
    ) -> dict[str, torch.Tensor]:
        del return_tensors
        max_length = max(len(item["input_ids"]) for item in features)
        input_ids = torch.zeros((len(features), max_length), dtype=torch.long)
        attention_mask = torch.zeros_like(input_ids)
        for index, item in enumerate(features):
            length = len(item["input_ids"])
            input_ids[index, :length] = item["input_ids"]
            attention_mask[index, :length] = item["attention_mask"]
        result = {"input_ids": input_ids, "attention_mask": attention_mask}
        if "labels" in features[0]:
            result["labels"] = torch.stack([item["labels"] for item in features])
        return result

    def save_pretrained(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)


class TinyClassifier(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embedding = torch.nn.Embedding(100, 4)
        self.classifier = torch.nn.Linear(4, 2)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> SimpleNamespace:
        values = self.embedding(input_ids)
        mask = attention_mask.unsqueeze(-1)
        pooled = (values * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        logits = self.classifier(pooled)
        loss = torch.nn.functional.cross_entropy(logits, labels) if labels is not None else None
        return SimpleNamespace(loss=loss, logits=logits)


class TinySavableModel(torch.nn.Linear):
    def save_pretrained(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path / "weights.pt")


def _padding_collator(tokenizer: TinyTokenizer) -> Any:
    def collate(examples: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        return tokenizer.pad(examples, return_tensors="pt")

    return collate


def test_exporter_keeps_only_body_paragraphs_from_train_companies() -> None:
    paragraphs = pd.DataFrame(
        [
            {"paragraph_id": "tr-1", "company": "Train A", "para_type": "body", "text": "first text"},
            {"paragraph_id": "tr-2", "company": "Train B", "para_type": "body", "text": "second text"},
            {"paragraph_id": "val-1", "company": "Validation", "para_type": "body", "text": "held out"},
            {"paragraph_id": "idx-1", "company": "Train A", "para_type": "index", "text": "index"},
        ]
    )
    splits = {
        "companies": {
            "train": ["Train A", "Train B"],
            "val": ["Validation"],
            "test": ["Test"],
        }
    }

    corpus = build_train_only_corpus(paragraphs, splits)

    assert corpus["paragraph_id"].tolist() == ["tr-1", "tr-2"]
    assert set(corpus["company"]) == {"Train A", "Train B"}
    assert corpus["text"].tolist() == ["first text", "second text"]


def test_dapt_input_must_have_exactly_train_companies(tmp_path: Path) -> None:
    split_file = tmp_path / "splits.json"
    split_file.write_text(
        json.dumps(
            {
                "companies": {
                    "train": ["Train A", "Train B"],
                    "val": ["Validation"],
                    "test": ["Test"],
                }
            }
        ),
        encoding="utf-8",
    )
    safe_corpus = pd.DataFrame(
        {
            "company": ["Train A", "Train B"],
            "para_type": ["body", "body"],
            "text": ["a", "b"],
        }
    )
    assert validate_train_only_companies(safe_corpus, split_file) == ["Train A", "Train B"]

    leaked_corpus = pd.DataFrame(
        {
            "company": ["Train A", "Validation"],
            "para_type": ["body", "body"],
            "text": ["a", "held out"],
        }
    )
    with pytest.raises(ValueError, match="exactly the train companies"):
        validate_train_only_companies(leaked_corpus, split_file)


def test_classifier_data_loader_excludes_test_ids(tmp_path: Path) -> None:
    labels_path = tmp_path / "labels.csv"
    split_path = tmp_path / "splits.json"
    pd.DataFrame(
        [
            {"paragraph_id": "tr-1", "company": "Train", "text": "1 2", "label": 1},
            {"paragraph_id": "val-1", "company": "Validation", "text": "2 3", "label": 0},
            {"paragraph_id": "test-1", "company": "Test", "text": "3 4", "label": 1},
        ]
    ).to_csv(labels_path, index=False)
    split_path.write_text(
        json.dumps(
            {
                "companies": {"train": ["Train"], "val": ["Validation"], "test": ["Test"]},
                "paragraph_ids": {
                    "train": ["tr-1"],
                    "val": ["val-1"],
                    "test": ["test-1"],
                },
            }
        ),
        encoding="utf-8",
    )

    frames = _load_train_val_frames(labels_path, split_path)

    assert set(frames) == {"train", "val"}
    assert frames["train"]["paragraph_id"].tolist() == ["tr-1"]
    assert frames["val"]["paragraph_id"].tolist() == ["val-1"]
    assert "test-1" not in set(frames["train"]["paragraph_id"]) | set(
        frames["val"]["paragraph_id"]
    )


def test_tiny_cpu_dynamic_padding_training_and_evaluation() -> None:
    tokenizer = TinyTokenizer()
    dataset = TokenizedTextDataset(
        ["1 2", "3 4 5"],
        tokenizer,
        max_length=8,
        labels=[1, 0],
    )
    loader = DataLoader(dataset, batch_size=2, collate_fn=_padding_collator(tokenizer))
    batch = next(iter(loader))
    assert tuple(batch["input_ids"].shape) == (2, 3)

    model = TinyClassifier()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    model.train()
    model(**batch).loss.backward()
    optimizer.step()

    metrics, y_true, y_prob = _evaluate_classifier(model, loader, torch.device("cpu"))
    assert len(y_true) == len(y_prob) == 2
    assert metrics["n_samples"] == 2
    assert 0.0 <= metrics["macro_f1"] <= 1.0


def test_epoch_checkpoint_restores_optimizer_scheduler_and_rng(tmp_path: Path) -> None:
    model = TinySavableModel(2, 1)
    tokenizer = TinyTokenizer()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
    model(torch.ones((1, 2))).sum().backward()
    optimizer.step()
    scheduler.step()
    checkpoint = tmp_path / "checkpoint-epoch-1"
    save_training_checkpoint(
        model,
        tokenizer,
        optimizer,
        scheduler,
        checkpoint,
        {"epoch": 0, "global_step": 1},
    )

    resumed_model = TinySavableModel(2, 1)
    resumed_optimizer = torch.optim.AdamW(resumed_model.parameters(), lr=1e-3)
    resumed_scheduler = torch.optim.lr_scheduler.StepLR(
        resumed_optimizer, step_size=1, gamma=0.5
    )
    state = restore_training_checkpoint(
        checkpoint,
        resumed_optimizer,
        resumed_scheduler,
    )

    assert state["epoch"] == 0
    assert state["global_step"] == 1
    assert resumed_scheduler.state_dict()["last_epoch"] == scheduler.state_dict()["last_epoch"]
    assert resumed_optimizer.param_groups[0]["lr"] == pytest.approx(
        optimizer.param_groups[0]["lr"]
    )


def test_ensure_fp32_model_casts_fp16_weights_and_config() -> None:
    model = TinyClassifier().half()
    model.config = SimpleNamespace(dtype="float16")
    assert next(model.parameters()).dtype == torch.float16

    ensure_fp32_model(model)

    assert all(p.dtype == torch.float32 for p in model.parameters())
    assert model.config.dtype == "float32"


def test_val_ci95_and_threshold_analysis_call_signatures() -> None:
    import numpy as np
    from climatescope.evaluation.metrics import (
        bootstrap_confidence_intervals,
        find_best_threshold,
    )

    y_true = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1], dtype=int)
    y_prob = np.array([0.05, 0.1, 0.2, 0.3, 0.4, 0.6, 0.45, 0.65, 0.75, 0.85, 0.9, 0.95], dtype=float)
    y_pred = (y_prob >= 0.5).astype(int)

    ci95 = bootstrap_confidence_intervals(y_true, y_pred, y_prob, n_bootstrap=50, seed=42)
    assert "macro_f1" in ci95 and "pr_auc" in ci95

    best_f1 = find_best_threshold(y_true, y_prob, metric="macro_f1")
    recall_90 = find_best_threshold(y_true, y_prob, metric="macro_f1", min_recall=0.90)
    assert 0.1 <= best_f1["threshold"] <= 0.9
    assert recall_90["metrics"]["recall"] >= 0.90


def test_prune_epoch_checkpoints_preserves_best_model_and_kept_epoch(tmp_path: Path) -> None:
    best_dir = tmp_path / "best_model"
    ep1 = tmp_path / "checkpoint-epoch-1"
    ep2 = tmp_path / "checkpoint-epoch-2"
    ep3 = tmp_path / "checkpoint-epoch-3"
    for directory in (best_dir, ep1, ep2, ep3):
        directory.mkdir()
        (directory / "dummy.txt").write_text("ok", encoding="utf-8")

    removed = prune_epoch_checkpoints(tmp_path, keep_checkpoint=ep3)
    assert {p.name for p in removed} == {"checkpoint-epoch-1", "checkpoint-epoch-2"}
    assert best_dir.is_dir()
    assert ep3.is_dir()

    removed_all = prune_epoch_checkpoints(tmp_path, keep_checkpoint=None)
    assert {p.name for p in removed_all} == {"checkpoint-epoch-3"}
    assert best_dir.is_dir()


def test_git_commit_hash_uses_env_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fail_run(*args: Any, **kwargs: Any) -> Any:
        raise OSError("git unavailable")

    monkeypatch.setattr("climatescope.training._transformer_utils.subprocess.run", _fail_run)
    monkeypatch.setenv("CLIMATESCOPE_COMMIT", "abcdef1234567890")
    assert get_git_commit_hash() == "abcdef1"


def test_summarize_phase9_aggregates_lr_sweep_multiseed_and_ablation(tmp_path: Path) -> None:
    def _write_run(
        rel: str,
        exp_key: str,
        exp_id: str,
        seed: int,
        lr: float,
        max_len: int,
        macro_f1: float,
        recall: float,
        test_accessed: bool = False,
    ) -> None:
        path = tmp_path / rel / "val_metrics.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "experiment_id": exp_id,
                    "experiment_key": exp_key,
                    "seed": seed,
                    "split": "val",
                    "test_split_accessed": test_accessed,
                    "best_epoch": 5,
                    "training_config": {
                        "learning_rate": lr,
                        "max_length": max_len,
                        "num_train_epochs": 5,
                    },
                    "val_metrics": {
                        "macro_f1": macro_f1,
                        "recall": recall,
                        "precision": 0.85,
                        "f1_pos": 0.88,
                        "accuracy": 0.90,
                        "pr_auc": 0.95,
                        "loss": 0.25,
                    },
                    "git_commit": "abc1234",
                }
            ),
            encoding="utf-8",
        )

    _write_run("E5b/lr_1e-5/seed_42", "E5b", "E5b_distilroberta_own_dapt", 42, 1e-5, 512, 0.86, 0.88)
    _write_run("E5b/lr_3e-5/seed_42", "E5b", "E5b_distilroberta_own_dapt", 42, 3e-5, 512, 0.91, 0.94)
    _write_run("E5b/lr_3e-5/seed_123", "E5b", "E5b_distilroberta_own_dapt", 123, 3e-5, 512, 0.89, 0.92)
    _write_run("E5b/lr_3e-5/seed_2025", "E5b", "E5b_distilroberta_own_dapt", 2025, 3e-5, 512, 0.90, 0.93)
    _write_run("E5b/lr_3e-5_maxlen_256/seed_42", "E5b", "E5b_distilroberta_own_dapt", 42, 3e-5, 256, 0.87, 0.90)

    summary = build_phase9_summary(tmp_path)
    assert summary["test_split_accessed"] is False
    assert summary["best_lr_per_experiment"]["E5b"]["best_learning_rate"] == pytest.approx(3e-5)
    assert len(summary["multiseed_summaries"]) == 1
    ms = summary["multiseed_summaries"][0]
    assert ms["seeds"] == [42, 123, 2025]
    assert ms["macro_f1"]["mean"] == pytest.approx(0.9, abs=1e-4)
    assert len(summary["max_length_ablations"]) == 1
    md = render_markdown_summary(summary)
    assert "3e-5" in md and "256" in md

    # Reject any leaked test record.
    _write_run("E3/leak/seed_42", "E3", "E3_climatebert_f", 42, 2e-5, 512, 0.80, 0.75, test_accessed=True)
    with pytest.raises(ValueError, match="leakage"):
        build_phase9_summary(tmp_path)


def test_sanitize_run_tag_and_kaggle_runner_notebook_valid_json() -> None:
    assert _sanitize_run_tag("lr_3e-5") == "lr_3e-5"
    assert _sanitize_run_tag("lr 3e-5 / ep8") == "lr_3e-5_ep8"
    assert _sanitize_run_tag(None) == ""

    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "kaggle_runner.ipynb"
    notebook = json.loads(nb_path.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    assert len(notebook["cells"]) >= 9

