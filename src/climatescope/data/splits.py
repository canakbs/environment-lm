"""Company-based leakage-free Train / Validation / Test split builder (Phase 6).

Enforces strict group-level splitting by company (`8 train / 2 val / 2 test`) so
no company, paragraph ID, exact text, or near-duplicate text (3-gram Jaccard
>= 0.90) leaks across splits.

Outputs:
    - `data/splits/splits.json` (committed, contains IDs + metadata only, zero raw text)

Usage:
    python -m climatescope.data.splits
    python -m climatescope.data.splits --config configs/data.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from climatescope.processing.cleaner import build_shingles, exact_jaccard, exact_text_hash
from climatescope.utils import get_logger, load_config, resolve_path

logger = get_logger(__name__)

SPLIT_NAMES: tuple[str, str, str] = ("train", "val", "test")


@dataclass(frozen=True)
class SplitConfig:
    """Configuration for company-based split generation and validation."""

    train_companies_count: int = 8
    val_companies_count: int = 2
    test_companies_count: int = 2
    min_val_positives: int = 25
    min_test_positives: int = 25
    val_companies: tuple[str, ...] = ()
    test_companies: tuple[str, ...] = ()
    near_duplicate_jaccard: float = 0.90
    require_sector_diversity: bool = True
    seed: int = 42

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> SplitConfig:
        splits_cfg = cfg.get("splits", {})
        ann_cfg = cfg.get("annotation", {})
        dedup_cfg = cfg.get("deduplication", {})
        return cls(
            train_companies_count=int(splits_cfg.get("train_companies", 8)),
            val_companies_count=int(splits_cfg.get("val_companies", 2)),
            test_companies_count=int(splits_cfg.get("test_companies", 2)),
            min_val_positives=int(splits_cfg.get("min_val_positives", 25)),
            min_test_positives=int(splits_cfg.get("min_test_positives", 25)),
            val_companies=tuple(
                splits_cfg.get("val_company_names")
                or ann_cfg.get("gold_val_companies", [])
            ),
            test_companies=tuple(
                splits_cfg.get("test_company_names")
                or ann_cfg.get("gold_test_companies", [])
            ),
            near_duplicate_jaccard=float(dedup_cfg.get("near_duplicate_jaccard", 0.90)),
            require_sector_diversity=bool(splits_cfg.get("require_sector_diversity", True)),
            seed=int(cfg.get("seed", 42)),
        )


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_cross_split_leakage(
    df: pd.DataFrame,
    split_ids: dict[str, list[str]],
    near_duplicate_threshold: float = 0.90,
) -> dict[str, Any]:
    """Exhaustively check company, ID, exact-text, and near-duplicate overlap across splits."""
    indexed = df.set_index("paragraph_id")

    id_sets = {name: set(split_ids[name]) for name in SPLIT_NAMES}
    company_sets = {
        name: set(indexed.loc[split_ids[name], "company"].astype(str).unique())
        if split_ids[name]
        else set()
        for name in SPLIT_NAMES
    }

    id_overlap = (
        len(id_sets["train"] & id_sets["val"])
        + len(id_sets["train"] & id_sets["test"])
        + len(id_sets["val"] & id_sets["test"])
    )
    company_overlap = (
        len(company_sets["train"] & company_sets["val"])
        + len(company_sets["train"] & company_sets["test"])
        + len(company_sets["val"] & company_sets["test"])
    )

    hashes_by_split: dict[str, set[str]] = {}
    shingles_by_split: dict[str, list[tuple[str, set[str]]]] = {}
    for name in SPLIT_NAMES:
        hashes: set[str] = set()
        shingles_list: list[tuple[str, set[str]]] = []
        for pid in split_ids[name]:
            text = str(indexed.at[pid, "text"])
            hashes.add(exact_text_hash(text))
            shingles_list.append((pid, build_shingles(text, k=3)))
        hashes_by_split[name] = hashes
        shingles_by_split[name] = shingles_list

    exact_text_overlap = (
        len(hashes_by_split["train"] & hashes_by_split["val"])
        + len(hashes_by_split["train"] & hashes_by_split["test"])
        + len(hashes_by_split["val"] & hashes_by_split["test"])
    )

    near_dup_pairs: list[dict[str, Any]] = []
    max_jaccard = 0.0
    for left_name, right_name in (("train", "val"), ("train", "test"), ("val", "test")):
        left_items = shingles_by_split[left_name]
        right_items = shingles_by_split[right_name]
        for l_pid, l_shingles in left_items:
            for r_pid, r_shingles in right_items:
                score = exact_jaccard(l_shingles, r_shingles)
                if score > max_jaccard:
                    max_jaccard = score
                if score >= near_duplicate_threshold:
                    near_dup_pairs.append(
                        {
                            "left_split": left_name,
                            "left_id": l_pid,
                            "right_split": right_name,
                            "right_id": r_pid,
                            "jaccard": round(score, 4),
                        }
                    )

    return {
        "company_overlap": company_overlap,
        "paragraph_id_overlap": id_overlap,
        "exact_text_overlap": exact_text_overlap,
        "near_duplicate_overlap": len(near_dup_pairs),
        "near_duplicate_threshold": near_duplicate_threshold,
        "max_cross_split_jaccard": round(max_jaccard, 4),
        "near_duplicate_pairs": near_dup_pairs,
    }


def validate_splits(
    df: pd.DataFrame,
    companies_by_split: dict[str, list[str]],
    split_ids: dict[str, list[str]],
    config: SplitConfig,
) -> dict[str, Any]:
    """Verify all structural, positive-balance, diversity, and zero-leakage invariants."""
    required = {"paragraph_id", "company", "sector", "label", "text"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Labels dataframe missing required columns: {sorted(missing)}")

    # 1. Exact partition of all companies and paragraph IDs.
    all_assigned_companies = (
        companies_by_split["train"] + companies_by_split["val"] + companies_by_split["test"]
    )
    if len(all_assigned_companies) != len(set(all_assigned_companies)):
        raise ValueError("Duplicate company assignment detected across splits!")

    expected_companies = set(df["company"].astype(str).unique())
    if set(all_assigned_companies) != expected_companies:
        raise ValueError(
            f"Assigned companies ({len(all_assigned_companies)}) do not match corpus companies ({len(expected_companies)})."
        )

    if len(companies_by_split["train"]) != config.train_companies_count:
        raise ValueError(
            f"Expected {config.train_companies_count} train companies, got {len(companies_by_split['train'])}"
        )
    if len(companies_by_split["val"]) != config.val_companies_count:
        raise ValueError(
            f"Expected {config.val_companies_count} val companies, got {len(companies_by_split['val'])}"
        )
    if len(companies_by_split["test"]) != config.test_companies_count:
        raise ValueError(
            f"Expected {config.test_companies_count} test companies, got {len(companies_by_split['test'])}"
        )

    total_ids = sum(len(split_ids[name]) for name in SPLIT_NAMES)
    if total_ids != len(df):
        raise ValueError(f"Split IDs total ({total_ids}) does not match dataframe rows ({len(df)}).")

    # 2. Leakage checks (company, paragraph_id, exact text, near-duplicate text).
    leakage = check_cross_split_leakage(
        df=df,
        split_ids=split_ids,
        near_duplicate_threshold=config.near_duplicate_jaccard,
    )
    if leakage["company_overlap"] > 0:
        raise ValueError(f"Company overlap detected: {leakage['company_overlap']}")
    if leakage["paragraph_id_overlap"] > 0:
        raise ValueError(f"Paragraph ID overlap detected: {leakage['paragraph_id_overlap']}")
    if leakage["exact_text_overlap"] > 0:
        raise ValueError(f"Exact text leakage detected: {leakage['exact_text_overlap']}")
    if leakage["near_duplicate_overlap"] > 0:
        raise ValueError(
            f"Near-duplicate text leakage detected ({leakage['near_duplicate_overlap']} pairs >= "
            f"{config.near_duplicate_jaccard}): {leakage['near_duplicate_pairs'][:3]}"
        )

    # 3. Positive counts and sector diversity.
    indexed = df.set_index("paragraph_id")
    summary: dict[str, dict[str, Any]] = {}
    for name in SPLIT_NAMES:
        sub = indexed.loc[split_ids[name]]
        n_pos = int(sub["label"].astype(int).sum())
        n_tot = int(len(sub))
        sectors = sorted(sub["sector"].astype(str).unique().tolist())
        summary[name] = {
            "n_companies": len(companies_by_split[name]),
            "n_sectors": len(sectors),
            "sectors": sectors,
            "n_paragraphs": n_tot,
            "n_positives": n_pos,
            "n_negatives": n_tot - n_pos,
            "positive_rate": round(n_pos / n_tot, 4) if n_tot else 0.0,
        }

    if summary["val"]["n_positives"] < config.min_val_positives:
        raise ValueError(
            f"Validation positives ({summary['val']['n_positives']}) < min_val_positives ({config.min_val_positives})"
        )
    if summary["test"]["n_positives"] < config.min_test_positives:
        raise ValueError(
            f"Test positives ({summary['test']['n_positives']}) < min_test_positives ({config.min_test_positives})"
        )

    if config.require_sector_diversity:
        for split_name in ("val", "test"):
            if len(companies_by_split[split_name]) >= 2 and summary[split_name]["n_sectors"] < 2:
                raise ValueError(
                    f"Split '{split_name}' lacks sector diversity: sectors={summary[split_name]['sectors']}"
                )

    return {
        "summary": summary,
        "leakage_checks": {k: v for k, v in leakage.items() if k != "near_duplicate_pairs"},
    }


def build_company_splits(
    df: pd.DataFrame,
    config: SplitConfig,
    source_labels_sha256: str = "",
) -> dict[str, Any]:
    """Create deterministic, validated company-based Train/Val/Test split payload."""
    if not df["paragraph_id"].is_unique:
        raise ValueError("Duplicate paragraph_id found in labels dataframe.")
    valid_labels = set(df["label"].astype(int).unique())
    if not valid_labels.issubset({0, 1}):
        raise ValueError(f"Expected binary labels {{0, 1}}, found {sorted(valid_labels)}")

    all_companies = sorted(df["company"].astype(str).unique().tolist())
    val_companies = sorted(config.val_companies)
    test_companies = sorted(config.test_companies)

    if not val_companies or not test_companies:
        raise ValueError(
            "Both val_companies and test_companies must be specified in config or CLI."
        )

    unknown = sorted((set(val_companies) | set(test_companies)) - set(all_companies))
    if unknown:
        raise ValueError(f"Configured val/test companies not found in labels: {unknown}")
    if set(val_companies) & set(test_companies):
        raise ValueError("Overlap between configured val_companies and test_companies!")

    train_companies = sorted(set(all_companies) - set(val_companies) - set(test_companies))
    companies_by_split = {
        "train": train_companies,
        "val": val_companies,
        "test": test_companies,
    }

    # Deterministically shuffle paragraph IDs within each split so training/eval order is randomized.
    rng = random.Random(config.seed)
    split_ids: dict[str, list[str]] = {}
    for split_name in SPLIT_NAMES:
        comp_set = set(companies_by_split[split_name])
        ids = sorted(df[df["company"].astype(str).isin(comp_set)]["paragraph_id"].astype(str).tolist())
        rng.shuffle(ids)
        split_ids[split_name] = ids

    validation = validate_splits(
        df=df,
        companies_by_split=companies_by_split,
        split_ids=split_ids,
        config=config,
    )

    return {
        "schema_version": "1.0",
        "seed": config.seed,
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_labels_sha256": source_labels_sha256,
        "companies": companies_by_split,
        "summary": validation["summary"],
        "leakage_checks": validation["leakage_checks"],
        "paragraph_ids": split_ids,
    }


def load_split_dataframes(
    labels_csv: str | Path,
    splits_json: str | Path,
) -> dict[str, pd.DataFrame]:
    """Load `train`, `val`, and `test` DataFrames strictly matching `splits.json` IDs."""
    labels_path = resolve_path(labels_csv)
    splits_path = resolve_path(splits_json)

    df = pd.read_csv(labels_path)
    payload = json.loads(splits_path.read_text(encoding="utf-8"))
    indexed = df.set_index("paragraph_id", drop=False)

    frames: dict[str, pd.DataFrame] = {}
    for split_name in SPLIT_NAMES:
        ids = payload["paragraph_ids"][split_name]
        missing = [pid for pid in ids if pid not in indexed.index]
        if missing:
            raise KeyError(
                f"Split '{split_name}' references {len(missing)} paragraph_ids missing from {labels_path}"
            )
        sub = indexed.loc[ids].reset_index(drop=True)
        expected_cos = set(payload["companies"][split_name])
        actual_cos = set(sub["company"].astype(str).unique())
        if actual_cos != expected_cos:
            raise ValueError(
                f"Company mismatch in split '{split_name}': expected {sorted(expected_cos)}, got {sorted(actual_cos)}"
            )
        frames[split_name] = sub
    return frames


def run_build_splits(
    data_config_path: str | Path = "configs/data.yaml",
    val_companies: Sequence[str] | None = None,
    test_companies: Sequence[str] | None = None,
) -> Path:
    """Build, validate, and persist `data/splits/splits.json`."""
    cfg = load_config(data_config_path)
    base_cfg = SplitConfig.from_dict(cfg)
    split_cfg = SplitConfig(
        train_companies_count=base_cfg.train_companies_count,
        val_companies_count=base_cfg.val_companies_count,
        test_companies_count=base_cfg.test_companies_count,
        min_val_positives=base_cfg.min_val_positives,
        min_test_positives=base_cfg.min_test_positives,
        val_companies=tuple(val_companies) if val_companies is not None else base_cfg.val_companies,
        test_companies=tuple(test_companies) if test_companies is not None else base_cfg.test_companies,
        near_duplicate_jaccard=base_cfg.near_duplicate_jaccard,
        require_sector_diversity=base_cfg.require_sector_diversity,
        seed=base_cfg.seed,
    )

    labels_csv = resolve_path(cfg["paths"]["annotations_csv"])
    splits_json = resolve_path(cfg["paths"]["splits_json"])

    if not labels_csv.is_file():
        raise FileNotFoundError(
            f"Unified labels CSV not found at {labels_csv}. Run Phase 5 annotation/build_labels first."
        )

    df = pd.read_csv(labels_csv)
    payload = build_company_splits(
        df=df,
        config=split_cfg,
        source_labels_sha256=_file_sha256(labels_csv),
    )

    splits_json.parent.mkdir(parents=True, exist_ok=True)
    splits_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    s = payload["summary"]
    lc = payload["leakage_checks"]
    logger.info(
        "Splits written -> %s | train=%d (%d pos) | val=%d (%d pos) | test=%d (%d pos) | "
        "leakage: company=%d, id=%d, exact=%d, near=%d (max_jaccard=%.4f)",
        splits_json,
        s["train"]["n_paragraphs"],
        s["train"]["n_positives"],
        s["val"]["n_paragraphs"],
        s["val"]["n_positives"],
        s["test"]["n_paragraphs"],
        s["test"]["n_positives"],
        lc["company_overlap"],
        lc["paragraph_id_overlap"],
        lc["exact_text_overlap"],
        lc["near_duplicate_overlap"],
        lc["max_cross_split_jaccard"],
    )
    return splits_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build and validate leakage-free company-based splits.json."
    )
    parser.add_argument("--config", type=str, default="configs/data.yaml")
    parser.add_argument("--val-companies", nargs="*", default=None)
    parser.add_argument("--test-companies", nargs="*", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_build_splits(
        data_config_path=args.config,
        val_companies=args.val_companies,
        test_companies=args.test_companies,
    )


if __name__ == "__main__":
    main()
