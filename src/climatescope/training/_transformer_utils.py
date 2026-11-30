"""Shared helpers for single-device Transformer training loops."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Sequence

import torch
from torch.utils.data import Dataset

from climatescope.utils import get_project_root, set_seed


class TokenizedTextDataset(Dataset[dict[str, torch.Tensor]]):
    """Pre-tokenized text examples; padding is deferred to the batch collator."""

    def __init__(
        self,
        texts: Sequence[str],
        tokenizer: Any,
        max_length: int,
        labels: Sequence[int] | None = None,
    ) -> None:
        if not texts:
            raise ValueError("Cannot create a tokenized dataset from no text examples.")
        if labels is not None and len(texts) != len(labels):
            raise ValueError("Text and label counts do not match.")
        self.encodings = tokenizer(
            list(texts),
            truncation=True,
            max_length=max_length,
            padding=False,
        )
        self.labels = list(labels) if labels is not None else None

    def __len__(self) -> int:
        return len(self.encodings["input_ids"])

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        item = {
            key: torch.tensor(value[index], dtype=torch.long)
            for key, value in self.encodings.items()
        }
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[index], dtype=torch.long)
        return item


def get_device() -> torch.device:
    """Use one CUDA device when available; this module intentionally avoids DDP."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed: int) -> None:
    set_seed(seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in batch.items()}


def save_training_checkpoint(
    model: Any,
    tokenizer: Any,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    output_dir: Path,
    state: dict[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    torch.save(
        {
            **state,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
        output_dir / "trainer_state.pt",
    )


def restore_training_checkpoint(
    checkpoint_dir: Path,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
) -> dict[str, Any]:
    state_path = checkpoint_dir / "trainer_state.pt"
    if not state_path.is_file():
        raise FileNotFoundError(f"Trainer state not found in checkpoint: {state_path}")
    state = torch.load(state_path, map_location="cpu", weights_only=False)
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    if "torch_rng_state" in state:
        torch.set_rng_state(state["torch_rng_state"])
    if torch.cuda.is_available() and state.get("cuda_rng_state") is not None:
        torch.cuda.set_rng_state_all(state["cuda_rng_state"])
    return state


def ensure_fp32_model(model: torch.nn.Module) -> torch.nn.Module:
    """Force full FP32 weights/buffers (prevents silent fp16 Hub loads in transformers 5.x)."""
    model.float()
    config = getattr(model, "config", None)
    if config is not None:
        if hasattr(config, "dtype"):
            config.dtype = "float32"
        if hasattr(config, "torch_dtype"):
            config.torch_dtype = "float32"
    return model


def prune_epoch_checkpoints(
    destination: Path,
    keep_checkpoint: Path | None = None,
) -> list[Path]:
    """Remove old `checkpoint-epoch-*` directories under `destination` to conserve disk."""
    removed: list[Path] = []
    if not destination.is_dir():
        return removed
    keep_resolved = keep_checkpoint.resolve() if keep_checkpoint is not None else None
    for candidate in sorted(destination.glob("checkpoint-epoch-*")):
        if not candidate.is_dir():
            continue
        if keep_resolved is not None and candidate.resolve() == keep_resolved:
            continue
        shutil.rmtree(candidate, ignore_errors=True)
        removed.append(candidate)
    return removed


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")


def get_git_commit_hash() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        commit = result.stdout.strip()
        if commit:
            return commit
    except (OSError, subprocess.CalledProcessError):
        pass

    env_commit = os.environ.get("CLIMATESCOPE_COMMIT", "").strip()
    if env_commit:
        return env_commit[:7]

    sha_file = get_project_root() / "COMMIT_SHA.txt"
    if sha_file.is_file():
        file_commit = sha_file.read_text(encoding="utf-8").strip()
        if file_commit:
            return file_commit[:7]

    return "unknown"


def perplexity(loss: float) -> float:
    """Convert loss to a finite JSON-safe perplexity value."""
    return round(math.exp(min(float(loss), 20.0)), 6)
