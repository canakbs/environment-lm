"""Unit tests for Phase 4 annotation sampling and blind labeling CLI."""

from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd
import pytest

from climatescope.annotation.labeler_cli import (
    LABEL_COLUMNS,
    load_existing_labels,
    run_labeler,
)
from climatescope.annotation.sampler import (
    SamplingConfig,
    compute_company_quotas,
    sample_annotation_pool,
    write_sampling_summary,
)


def _make_synthetic_corpus() -> pd.DataFrame:
    """Create a small multi-company corpus with body + non-body rows and climate keywords."""
    rows = []
    specs = [
        ("Alpha Energy", "Energy", 40, 14),
        ("Beta Tech", "Technology", 30, 12),
        ("Gamma Materials", "Materials", 10, 2),
    ]
    for company, sector, n_body, n_kw in specs:
        doc_id = company.lower().replace(" ", "_") + "_2024"
        for i in range(n_body):
            is_kw = i < n_kw
            text = (
                f"Company {company} reduced Scope 1 CO2 emissions and greenhouse gas intensity in year {i}."
                if is_kw
                else f"Company {company} expanded employee training and governance audits across offices in year {i}."
            )
            rows.append(
                {
                    "document_id": doc_id,
                    "company": company,
                    "sector": sector,
                    "report_year": 2024,
                    "report_type": "sustainability",
                    "page": i + 1,
                    "paragraph_id": f"{doc_id}_P_{i + 1:05d}",
                    "para_type": "body",
                    "text": text,
                    "n_words": len(text.split()),
                }
            )
        # Add non-body rows that must NEVER enter the annotation pool.
        for j, ptype in enumerate(("index", "footnote", "disclaimer", "quote"), start=1):
            text = f"Climate CO2 net-zero {ptype} text for {company} number {j}."
            rows.append(
                {
                    "document_id": doc_id,
                    "company": company,
                    "sector": sector,
                    "report_year": 2024,
                    "report_type": "sustainability",
                    "page": 99,
                    "paragraph_id": f"{doc_id}_NONBODY_{j:03d}",
                    "para_type": ptype,
                    "text": text,
                    "n_words": len(text.split()),
                }
            )
    return pd.DataFrame(rows)


def test_compute_company_quotas_water_filling_and_unbiased_priority() -> None:
    available = {"BigCo": 500, "MedCo": 200, "SmallCo": 20, "HoldoutCo": 120}
    quotas = compute_company_quotas(
        available_by_company=available,
        target_total=200,
        max_per_company=60,
        unbiased_companies=("HoldoutCo",),
        unbiased_per_company=80,
    )
    assert quotas["HoldoutCo"] == 80
    assert quotas["SmallCo"] == 20
    # Remaining budget = 200 - 80 - 20 = 100 split evenly across BigCo & MedCo.
    assert quotas["BigCo"] == 50
    assert quotas["MedCo"] == 50
    assert sum(quotas.values()) == 200

    with pytest.raises(ValueError, match="Unknown unbiased_companies"):
        compute_company_quotas(available, target_total=100, max_per_company=50, unbiased_companies=("Nope",))


def test_sample_annotation_pool_filters_body_only_and_reproducible() -> None:
    df = _make_synthetic_corpus()
    cfg = SamplingConfig(
        target_total=46,
        max_per_company=20,
        random_ratio=0.60,
        unbiased_companies=("Beta Tech",),
        unbiased_per_company=20,
        seed=42,
    )
    pool1, summary1 = sample_annotation_pool(df, cfg)
    pool2, _ = sample_annotation_pool(df, cfg)

    # Strict body-only filtering and unique paragraph IDs.
    assert len(pool1) == 46
    assert set(pool1["para_type"]) == {"body"}
    assert pool1["paragraph_id"].is_unique
    assert pool1["paragraph_id"].tolist() == pool2["paragraph_id"].tolist()

    # Check unbiased stratum vs hybrid stratum guarantees.
    beta_rows = pool1[pool1["company"] == "Beta Tech"]
    assert len(beta_rows) == 20
    assert set(beta_rows["sampling_stratum"]) == {"unbiased_random"}
    assert set(beta_rows["sampling_source"]) == {"random"}

    alpha_rows = pool1[pool1["company"] == "Alpha Energy"]
    assert set(alpha_rows["sampling_stratum"]) == {"hybrid"}
    assert "keyword" in set(alpha_rows["sampling_source"])
    assert "random" in set(alpha_rows["sampling_source"])
    kw_rows = alpha_rows[alpha_rows["sampling_source"] == "keyword"]
    assert (kw_rows["matched_keywords"].str.len() > 0).all()

    # Gamma Materials only has 10 body rows and 2 keyword rows -> backfills cleanly without error.
    gamma_rows = pool1[pool1["company"] == "Gamma Materials"]
    assert len(gamma_rows) == 10
    assert int(summary1["sampled_total"].sum()) == 46


def test_write_sampling_summary_contains_no_raw_text(tmp_path: Path) -> None:
    df = _make_synthetic_corpus()
    cfg = SamplingConfig(target_total=30, max_per_company=15, seed=42)
    _, summary_df = sample_annotation_pool(df, cfg)

    csv_path, md_path = write_sampling_summary(
        summary_df=summary_df,
        config=cfg,
        summary_csv=tmp_path / "sampling_summary.csv",
        summary_md=tmp_path / "sampling_summary.md",
    )
    assert csv_path.is_file()
    assert md_path.is_file()
    md_text = md_path.read_text(encoding="utf-8")
    assert "Alpha Energy" in md_text
    assert "expanded employee training" not in md_text


def _write_pool_csv(path: Path, n: int = 4) -> list[str]:
    fieldnames = [
        "paragraph_id",
        "document_id",
        "company",
        "sector",
        "report_year",
        "report_type",
        "page",
        "para_type",
        "n_words",
        "sampling_stratum",
        "sampling_source",
        "matched_keywords",
        "text",
    ]
    pids = []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for i in range(1, n + 1):
            pid = f"doc_P_{i:05d}"
            pids.append(pid)
            writer.writerow(
                {
                    "paragraph_id": pid,
                    "document_id": "doc_2024",
                    "company": "SecretCorp",
                    "sector": "Energy",
                    "report_year": "2024",
                    "report_type": "sustainability",
                    "page": str(i),
                    "para_type": "body",
                    "n_words": "12",
                    "sampling_stratum": "hybrid",
                    "sampling_source": "keyword",
                    "matched_keywords": "co2;methane",
                    "text": f"Paragraph number {i} discussing corporate operations and targets.",
                }
            )
    return pids


def test_labeler_cli_blind_output_undo_note_and_persistence(tmp_path: Path) -> None:
    pool_csv = tmp_path / "pool.csv"
    labels_csv = tmp_path / "labels.csv"
    pids = _write_pool_csv(pool_csv, n=4)

    # Sequence:
    # item 1 -> 'g' (guide), 'n edge case', '1'
    # item 2 -> '0', then 'b' (go back to item 2? Wait: after '0' idx=2 (item 3), 'b' returns to item 2!)
    # item 2 (revise) -> '1'
    # item 3 -> 's' (skip)
    # item 4 -> 'q' (quit)
    inputs = iter(["g", "n edge case", "1", "0", "b", "1", "s", "q"])
    outputs: list[str] = []

    stats = run_labeler(
        pool_csv=pool_csv,
        labels_csv=labels_csv,
        show_meta=False,
        input_fn=lambda _prompt: next(inputs),
        output_fn=outputs.append,
    )

    rendered = "\n".join(outputs)
    # Blind guarantee: never expose company name, sampling source, or matched keywords.
    assert "SecretCorp" not in rendered
    assert "keyword" not in rendered
    assert "co2;methane" not in rendered
    assert "ClimateScope Quick Guideline Reference" in rendered

    assert stats == {
        "total": 4,
        "labeled_1": 2,
        "labeled_0": 0,
        "skipped": 1,
        "done": 3,
        "remaining": 1,
    }

    saved = load_existing_labels(labels_csv)
    assert set(saved.keys()) == {pids[0], pids[1], pids[2]}
    assert saved[pids[0]]["label"] == "1"
    assert saved[pids[0]]["note"] == "edge case"
    assert saved[pids[1]]["label"] == "1"  # revised from 0 -> 1 via back ('b')
    assert saved[pids[2]]["label"] == "skip"
    # Verify persisted CSV header matches LABEL_COLUMNS exactly.
    with labels_csv.open("r", encoding="utf-8", newline="") as handle:
        header = next(csv.reader(handle))
    assert header == LABEL_COLUMNS


def test_labeler_cli_resume_and_review_skipped(tmp_path: Path) -> None:
    pool_csv = tmp_path / "pool.csv"
    labels_csv = tmp_path / "labels.csv"
    pids = _write_pool_csv(pool_csv, n=3)

    # First session: label item 1 as '1', skip item 2, quit before item 3.
    first_inputs = iter(["1", "s", "q"])
    run_labeler(
        pool_csv=pool_csv,
        labels_csv=labels_csv,
        input_fn=lambda _: next(first_inputs),
        output_fn=lambda _: None,
    )

    # Second session (resume): should jump straight to item 3 and label it '0'.
    second_inputs = iter(["0"])
    stats_after_resume = run_labeler(
        pool_csv=pool_csv,
        labels_csv=labels_csv,
        input_fn=lambda _: next(second_inputs),
        output_fn=lambda _: None,
    )
    assert stats_after_resume["remaining"] == 0
    assert stats_after_resume["skipped"] == 1

    # Third session (--review-skipped): should visit only item 2 and resolve it to '0'.
    review_inputs = iter(["0"])
    stats_after_review = run_labeler(
        pool_csv=pool_csv,
        labels_csv=labels_csv,
        review_skipped=True,
        input_fn=lambda _: next(review_inputs),
        output_fn=lambda _: None,
    )
    assert stats_after_review == {
        "total": 3,
        "labeled_1": 1,
        "labeled_0": 2,
        "skipped": 0,
        "done": 3,
        "remaining": 0,
    }
    saved = load_existing_labels(labels_csv)
    assert saved[pids[1]]["label"] == "0"
