"""Export an unlabeled MLM corpus using only the company-based training split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from climatescope.utils import get_logger, load_config, resolve_path

logger = get_logger(__name__)


def build_train_only_corpus(
    paragraphs: pd.DataFrame,
    splits: dict[str, Any],
    expected_count: int | None = None,
) -> pd.DataFrame:
    """Return body paragraphs for precisely the companies assigned to train."""
    required = {"paragraph_id", "company", "para_type", "text"}
    missing = required.difference(paragraphs.columns)
    if missing:
        raise ValueError(f"Paragraph corpus is missing required columns: {sorted(missing)}")
    if not isinstance(splits.get("companies"), dict):
        raise ValueError("splits.json must contain a 'companies' mapping.")
    if not {"train", "val", "test"}.issubset(splits["companies"]):
        raise ValueError("splits.json must define train, val, and test companies.")

    train_companies = set(map(str, splits["companies"]["train"]))
    heldout_companies = set(map(str, splits["companies"]["val"])) | set(
        map(str, splits["companies"]["test"])
    )
    if not train_companies:
        raise ValueError("splits.json contains no training companies.")
    if train_companies & heldout_companies:
        raise ValueError("splits.json contains company overlap across train and held-out splits.")

    body = paragraphs.loc[paragraphs["para_type"].astype(str).eq("body")].copy()
    body["company"] = body["company"].astype(str)
    train = body.loc[body["company"].isin(train_companies)].copy()

    unexpected = set(train["company"].unique()) - train_companies
    absent = train_companies - set(train["company"].unique())
    if unexpected or absent:
        raise ValueError(
            f"Training-company mismatch: unexpected={sorted(unexpected)}, absent={sorted(absent)}"
        )
    leaked = set(train["company"].unique()) & heldout_companies
    if leaked:
        raise ValueError(f"Held-out companies found in DAPT corpus: {sorted(leaked)}")
    if train.empty:
        raise ValueError("No body paragraphs found for training companies.")
    if train["paragraph_id"].astype(str).duplicated().any():
        raise ValueError("DAPT corpus contains duplicate paragraph_id values.")
    if train["text"].isna().any() or train["text"].astype(str).str.strip().eq("").any():
        raise ValueError("DAPT corpus contains empty paragraph text.")

    result = train[["paragraph_id", "company", "para_type", "text"]].copy()
    result["paragraph_id"] = result["paragraph_id"].astype(str)
    result["text"] = result["text"].astype(str)
    if expected_count is not None and len(result) != expected_count:
        raise ValueError(
            f"Expected {expected_count} train-only body paragraphs, found {len(result)}."
        )
    return result.reset_index(drop=True)


def export_train_only_corpus(
    paragraphs_path: str | Path = "data/processed/paragraphs.parquet",
    splits_path: str | Path = "data/splits/splits.json",
    output_path: str | Path = "data/processed/train_unlabeled_dapt.parquet",
    expected_count: int | None = None,
    expected_words: int | None = None,
) -> Path:
    """Export the train-only `text` corpus for private Kaggle dataset upload."""
    source = resolve_path(paragraphs_path)
    split_file = resolve_path(splits_path)
    output = resolve_path(output_path)
    if not source.is_file():
        raise FileNotFoundError(f"Processed paragraph corpus not found: {source}")
    if not split_file.is_file():
        raise FileNotFoundError(f"Company split file not found: {split_file}")

    paragraphs = pd.read_parquet(source)
    splits = json.loads(split_file.read_text(encoding="utf-8"))
    corpus = build_train_only_corpus(paragraphs, splits, expected_count=expected_count)
    word_count = sum(len(text.split()) for text in corpus["text"])
    if expected_words is not None and word_count != expected_words:
        raise ValueError(f"Expected {expected_words} train-only words, found {word_count}.")
    output.parent.mkdir(parents=True, exist_ok=True)
    corpus.to_parquet(output, index=False)
    logger.info(
        "Exported %d train-only body paragraphs (%d whitespace-delimited words) across "
        "%d train companies -> %s",
        len(corpus),
        word_count,
        corpus["company"].nunique(),
        output,
    )
    return output


def main() -> None:
    cfg = load_config("configs/data.yaml")
    dapt_cfg = load_config("configs/dapt_distilroberta.yaml")["dapt"]
    paths = cfg["paths"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paragraphs", default=paths["processed_parquet"])
    parser.add_argument("--splits", default=paths["splits_json"])
    parser.add_argument("--out", default="data/processed/train_unlabeled_dapt.parquet")
    parser.add_argument("--expected-paragraphs", type=int, default=dapt_cfg["expected_paragraphs"])
    parser.add_argument("--expected-words", type=int, default=dapt_cfg["expected_words"])
    args = parser.parse_args()
    export_train_only_corpus(
        args.paragraphs,
        args.splits,
        args.out,
        expected_count=args.expected_paragraphs,
        expected_words=args.expected_words,
    )


if __name__ == "__main__":
    main()
