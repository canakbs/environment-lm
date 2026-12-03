"""Upload the winning ClimateScope Stage 1 checkpoint (E3@256) to Hugging Face Model Hub.

Uploads only inference-essential weights/tokenizer files plus a YAML-tagged Hugging Face
Model Card generated from `docs/model_card.md`.

Usage:
    # Preview files without uploading
    python scripts/upload_to_hf_hub.py --repo-id <hf-username>/climatescope-climatebert-f-256 --dry-run

    # Actual upload (requires HF_TOKEN in .env or environment)
    python scripts/upload_to_hf_hub.py --repo-id <hf-username>/climatescope-climatebert-f-256
"""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_DIR = REPO_ROOT / "artifacts/E3_climatebert_f/lr_3e-5_maxlen_256/seed_42/best_model"
DEFAULT_MODEL_CARD = REPO_ROOT / "docs/model_card.md"

REQUIRED_FILES = ("config.json",)
WEIGHT_CANDIDATES = ("model.safetensors", "pytorch_model.bin")
ALLOW_PATTERNS = [
    "config.json",
    "model.safetensors",
    "pytorch_model.bin",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
]

HF_CARD_FRONTMATTER = """\
---
language:
- en
license: apache-2.0
base_model: climatebert/distilroberta-base-climate-f
tags:
- climate
- esg
- sustainability
- text-classification
- climatebert
- distilroberta
- tcfd
- issb
pipeline_tag: text-classification
metrics:
- f1
- precision
- recall
- pr_auc
model-index:
- name: ClimateScope-ClimateBERT-F-256
  results:
  - task:
      type: text-classification
      name: Climate-Related Paragraph Classification
    dataset:
      name: ClimateScope Unseen Corporate ESG Test Split (Shell plc + Sims Limited)
      type: custom
      split: test
    metrics:
    - type: f1
      name: Macro F1 (3-seed mean)
      value: 0.9275
    - type: recall
      name: Positive Recall (3-seed mean)
      value: 0.8682
    - type: precision
      name: Positive Precision (3-seed mean)
      value: 0.9107
    - type: pr_auc
      name: PR-AUC (3-seed mean)
      value: 0.9633
---

"""


def validate_model_directory(model_dir: Path) -> list[Path]:
    """Validate that `model_dir` contains required config and weight files."""
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Model directory not found: {model_dir}")

    for req in REQUIRED_FILES:
        if not (model_dir / req).is_file():
            raise FileNotFoundError(f"Missing required model file `{req}` in {model_dir}")

    if not any((model_dir / cand).is_file() for cand in WEIGHT_CANDIDATES):
        raise FileNotFoundError(
            f"Missing model weights ({' or '.join(WEIGHT_CANDIDATES)}) in {model_dir}"
        )

    matched = [
        p for p in sorted(model_dir.iterdir())
        if p.is_file() and p.name in ALLOW_PATTERNS
    ]
    return matched


def build_hf_readme(model_card_path: Path, repo_id: str) -> str:
    """Combine HF Hub YAML metadata frontmatter with `docs/model_card.md`."""
    body = model_card_path.read_text(encoding="utf-8") if model_card_path.is_file() else ""
    for placeholder in (
        "<your-hf-username>/climatescope-climatebert-f-256",
        "canakbs0/climatescope-climatebert-f-256",
    ):
        body = body.replace(placeholder, repo_id)
    return HF_CARD_FRONTMATTER + body


def upload_model_to_hub(
    repo_id: str,
    model_dir: Path = DEFAULT_MODEL_DIR,
    model_card_path: Path = DEFAULT_MODEL_CARD,
    private: bool = False,
    dry_run: bool = False,
) -> dict[str, object]:
    """Upload validated checkpoint files + Model Card README to Hugging Face Hub."""
    files = validate_model_directory(model_dir)
    total_mb = round(sum(f.stat().st_size for f in files) / (1024 * 1024), 2)
    readme_text = build_hf_readme(model_card_path, repo_id)

    summary = {
        "repo_id": repo_id,
        "model_dir": str(model_dir),
        "private": private,
        "dry_run": dry_run,
        "files": [f.name for f in files] + ["README.md"],
        "total_size_mb": total_mb,
    }

    if dry_run:
        print(f"[DRY RUN] Would upload {len(files)} checkpoint files ({total_mb} MB) + README.md -> https://huggingface.co/{repo_id}")
        for f in files:
            print(f"  - {f.name} ({f.stat().st_size / (1024 * 1024):.2f} MB)")
        print("  - README.md (HF Model Card with YAML metadata)")
        return summary

    load_dotenv(REPO_ROOT / ".env")
    token = os.getenv("HF_TOKEN", "").strip()
    if not token:
        raise EnvironmentError(
            "Environment variable `HF_TOKEN` is not set. Add a Hugging Face write token to `.env` "
            "or export `HF_TOKEN` before uploading."
        )

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(
        folder_path=str(model_dir),
        repo_id=repo_id,
        repo_type="model",
        allow_patterns=ALLOW_PATTERNS,
        commit_message="Upload winning ClimateScope Stage 1 E3@256 (ClimateBERT-F, FP32) checkpoint",
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        readme_file = Path(tmpdir) / "README.md"
        readme_file.write_text(readme_text, encoding="utf-8")
        api.upload_file(
            path_or_fileobj=str(readme_file),
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type="model",
            commit_message="Add ClimateScope E3@256 Model Card",
        )

    print(f"Uploaded cleanly -> https://huggingface.co/{repo_id} ({total_mb} MB)")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Upload winning ClimateScope E3@256 checkpoint to HF Hub.")
    parser.add_argument("--repo-id", type=str, required=True, help="Target HF repo ID, e.g. canakbs/climatescope-climatebert-f-256")
    parser.add_argument("--model-dir", type=str, default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--model-card", type=str, default=str(DEFAULT_MODEL_CARD))
    parser.add_argument("--private", action="store_true", help="Create a private HF model repo.")
    parser.add_argument("--dry-run", action="store_true", help="Validate files and preview upload without network calls.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    upload_model_to_hub(
        repo_id=args.repo_id,
        model_dir=Path(args.model_dir),
        model_card_path=Path(args.model_card),
        private=args.private,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
