"""Unit tests for Phase 6 company-based split generation and leakage guards."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from climatescope.data.splits import (
    SplitConfig,
    build_company_splits,
    check_cross_split_leakage,
    load_split_dataframes,
    validate_splits,
)
from climatescope.utils import resolve_path


def _make_multi_company_labels() -> pd.DataFrame:
    """Create a synthetic 6-company labeled dataset (2 train / 2 val / 2 test)."""
    specs = [
        ("TrainAlpha", "Energy", 10, 4),
        ("TrainBeta", "Technology", 10, 5),
        ("ValGamma", "Energy", 8, 4),
        ("ValDelta", "Materials", 8, 4),
        ("TestEpsilon", "Energy", 8, 4),
        ("TestZeta", "Industrials", 8, 4),
    ]
    rows = []
    for company, sector, n_rows, n_pos in specs:
        for i in range(n_rows):
            rows.append(
                {
                    "paragraph_id": f"{company.lower()}_P_{i + 1:04d}",
                    "company": company,
                    "sector": sector,
                    "label": 1 if i < n_pos else 0,
                    "text": (
                        f"Unique report paragraph {i} written strictly by {company} in the {sector} "
                        f"sector detailing distinct operational item number {i * 17 + len(company)}."
                    ),
                }
            )
    return pd.DataFrame(rows)


def test_build_company_splits_clean_and_deterministic() -> None:
    df = _make_multi_company_labels()
    cfg = SplitConfig(
        train_companies_count=2,
        val_companies_count=2,
        test_companies_count=2,
        min_val_positives=5,
        min_test_positives=5,
        val_companies=("ValGamma", "ValDelta"),
        test_companies=("TestEpsilon", "TestZeta"),
        seed=42,
    )
    payload1 = build_company_splits(df, cfg, source_labels_sha256="abc123")
    payload2 = build_company_splits(df, cfg, source_labels_sha256="abc123")

    assert payload1["paragraph_ids"] == payload2["paragraph_ids"]
    assert payload1["companies"] == {
        "train": ["TrainAlpha", "TrainBeta"],
        "val": ["ValDelta", "ValGamma"],
        "test": ["TestEpsilon", "TestZeta"],
    }
    assert payload1["leakage_checks"]["company_overlap"] == 0
    assert payload1["leakage_checks"]["paragraph_id_overlap"] == 0
    assert payload1["leakage_checks"]["exact_text_overlap"] == 0
    assert payload1["leakage_checks"]["near_duplicate_overlap"] == 0
    assert payload1["summary"]["val"]["n_positives"] == 8
    assert payload1["summary"]["test"]["n_positives"] == 8
    # Verify serialized JSON contains zero raw text.
    raw_json = json.dumps(payload1)
    assert "Unique report paragraph" not in raw_json


def test_validate_splits_rejects_company_overlap_and_low_positives() -> None:
    df = _make_multi_company_labels()
    cfg = SplitConfig(
        train_companies_count=2,
        val_companies_count=2,
        test_companies_count=2,
        min_val_positives=50,  # impossibly high
        min_test_positives=5,
        val_companies=("ValGamma", "ValDelta"),
        test_companies=("TestEpsilon", "TestZeta"),
    )
    with pytest.raises(ValueError, match="Validation positives"):
        build_company_splits(df, cfg)

    # Overlapping val & test company must be rejected.
    bad_cfg = SplitConfig(
        train_companies_count=2,
        val_companies_count=2,
        test_companies_count=2,
        min_val_positives=1,
        min_test_positives=1,
        val_companies=("ValGamma", "TestZeta"),
        test_companies=("TestEpsilon", "TestZeta"),
    )
    with pytest.raises(ValueError, match="Overlap"):
        build_company_splits(df, bad_cfg)


def test_validate_splits_catches_exact_and_near_duplicate_text_leakage() -> None:
    df = _make_multi_company_labels()
    cfg = SplitConfig(
        train_companies_count=2,
        val_companies_count=2,
        test_companies_count=2,
        min_val_positives=5,
        min_test_positives=5,
        val_companies=("ValGamma", "ValDelta"),
        test_companies=("TestEpsilon", "TestZeta"),
        near_duplicate_jaccard=0.80,
    )

    # 1. Exact duplicate copied from train into test must fail.
    df_exact = df.copy()
    train_text = df_exact.loc[df_exact["company"] == "TrainAlpha", "text"].iloc[0]
    test_idx = df_exact[df_exact["company"] == "TestEpsilon"].index[0]
    df_exact.at[test_idx, "text"] = train_text
    with pytest.raises(ValueError, match="Exact text leakage"):
        build_company_splits(df_exact, cfg)

    # 2. Near-duplicate (one word changed out of ~20 -> Jaccard >= 0.80) must fail.
    df_near = df.copy()
    long_text = (
        "Our company targets net zero greenhouse gas emissions across Scope one and Scope two "
        "operations by two thousand fifty through renewable electricity procurement and methane reduction."
    )
    near_text = (
        "Our company targets net zero greenhouse gas emissions across Scope one and Scope two "
        "operations by two thousand fifty through renewable electricity procurement and methane abatement."
    )
    tr_idx = df_near[df_near["company"] == "TrainAlpha"].index[0]
    te_idx = df_near[df_near["company"] == "TestEpsilon"].index[0]
    df_near.at[tr_idx, "text"] = long_text
    df_near.at[te_idx, "text"] = near_text
    with pytest.raises(ValueError, match="Near-duplicate text leakage"):
        build_company_splits(df_near, cfg)


def test_load_split_dataframes_returns_exact_disjoint_frames(tmp_path: Path) -> None:
    df = _make_multi_company_labels()
    cfg = SplitConfig(
        train_companies_count=2,
        val_companies_count=2,
        test_companies_count=2,
        min_val_positives=5,
        min_test_positives=5,
        val_companies=("ValGamma", "ValDelta"),
        test_companies=("TestEpsilon", "TestZeta"),
    )
    payload = build_company_splits(df, cfg)

    labels_csv = tmp_path / "labels.csv"
    splits_json = tmp_path / "splits.json"
    df.to_csv(labels_csv, index=False)
    splits_json.write_text(json.dumps(payload), encoding="utf-8")

    frames = load_split_dataframes(labels_csv, splits_json)
    assert set(frames.keys()) == {"train", "val", "test"}
    assert len(frames["train"]) == 20
    assert len(frames["val"]) == 16
    assert len(frames["test"]) == 16
    assert not (set(frames["train"]["company"]) & set(frames["test"]["company"]))
    assert not (set(frames["train"]["paragraph_id"]) & set(frames["val"]["paragraph_id"]))


def test_committed_splits_json_integrity() -> None:
    """Audit the committed `data/splits/splits.json` for zero company/ID overlap and quotas."""
    splits_path = resolve_path("data/splits/splits.json")
    assert splits_path.is_file(), "Committed data/splits/splits.json is missing!"
    payload = json.loads(splits_path.read_text(encoding="utf-8"))

    assert len(payload["companies"]["train"]) == 8
    assert len(payload["companies"]["val"]) == 2
    assert len(payload["companies"]["test"]) == 2

    train_cos = set(payload["companies"]["train"])
    val_cos = set(payload["companies"]["val"])
    test_cos = set(payload["companies"]["test"])
    assert not (train_cos & val_cos)
    assert not (train_cos & test_cos)
    assert not (val_cos & test_cos)

    train_ids = set(payload["paragraph_ids"]["train"])
    val_ids = set(payload["paragraph_ids"]["val"])
    test_ids = set(payload["paragraph_ids"]["test"])
    assert len(train_ids) == 452
    assert len(val_ids) == 118
    assert len(test_ids) == 180
    assert not (train_ids & val_ids)
    assert not (train_ids & test_ids)
    assert not (val_ids & test_ids)

    assert payload["summary"]["val"]["n_positives"] >= 25
    assert payload["summary"]["test"]["n_positives"] >= 25
    assert payload["summary"]["val"]["n_sectors"] >= 2
    assert payload["summary"]["test"]["n_sectors"] >= 2

    lc = payload["leakage_checks"]
    assert lc["company_overlap"] == 0
    assert lc["paragraph_id_overlap"] == 0
    assert lc["exact_text_overlap"] == 0
    assert lc["near_duplicate_overlap"] == 0

    # If local labels.csv exists, also verify live cross-split text leakage is strictly zero.
    labels_path = resolve_path("data/annotations/labels.csv")
    if labels_path.is_file():
        df = pd.read_csv(labels_path)
        live_lc = check_cross_split_leakage(df, payload["paragraph_ids"], near_duplicate_threshold=0.90)
        assert live_lc["company_overlap"] == 0
        assert live_lc["paragraph_id_overlap"] == 0
        assert live_lc["exact_text_overlap"] == 0
        assert live_lc["near_duplicate_overlap"] == 0
