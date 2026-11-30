"""Unit tests for Phase 4 annotation sampling and blind labeling CLI."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from climatescope.annotation.agreement import (
    RELABEL_POOL_COLUMNS,
    compute_agreement,
    sample_relabel_subset,
)
from climatescope.annotation.build_labels import (
    UNIFIED_LABEL_COLUMNS,
    build_unified_labels,
)
from climatescope.annotation.labeler_cli import (
    LABEL_COLUMNS,
    load_existing_labels,
    run_labeler,
)
from climatescope.annotation.llm_labeler import (
    SILVER_LABEL_COLUMNS,
    LLMLabelerConfig,
    parse_batch_response,
    parse_duration_seconds,
    run_llm_labeler,
)
from climatescope.annotation.sampler import (
    SamplingConfig,
    compute_company_quotas,
    sample_annotation_pool,
    split_gold_silver_pools,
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


def test_split_gold_silver_pools_disjoint_companies(tmp_path: Path) -> None:
    df = _make_synthetic_corpus()
    cfg = SamplingConfig(target_total=40, max_per_company=20, seed=42)
    pool_df, _ = sample_annotation_pool(df, cfg)

    gold_csv = tmp_path / "gold.csv"
    silver_csv = tmp_path / "silver.csv"
    gold_df, silver_df = split_gold_silver_pools(
        pool_df=pool_df,
        gold_companies=["Beta Tech"],
        gold_pool_csv=gold_csv,
        silver_pool_csv=silver_csv,
    )
    assert gold_csv.is_file()
    assert silver_csv.is_file()
    assert set(gold_df["company"]) == {"Beta Tech"}
    assert "Beta Tech" not in set(silver_df["company"])
    assert len(gold_df) + len(silver_df) == len(pool_df)


def test_parse_duration_seconds_and_batch_response() -> None:
    assert parse_duration_seconds("1.995s") == pytest.approx(1.995)
    assert parse_duration_seconds("1m26.4s") == pytest.approx(86.4)
    assert parse_duration_seconds("500ms") == pytest.approx(0.5)
    assert parse_duration_seconds(None) == 0.0

    # Valid + one invalid item + one missing ID -> salvages valid item and flags missing IDs.
    raw = json.dumps(
        {
            "items": [
                {"paragraph_id": "p1", "label": 1, "confidence": "high", "rationale": "Scope 1 GHG"},
                {"paragraph_id": "p2", "label": 9, "confidence": "high", "rationale": "Bad label"},
            ]
        }
    )
    valid, missing = parse_batch_response(raw, ["p1", "p2", "p3"])
    assert list(valid.keys()) == ["p1"]
    assert valid["p1"].label == 1
    assert missing == ["p2", "p3"]


class _FakeRawResponse:
    def __init__(self, content: str, rem_tokens: int = 6000) -> None:
        self._content = content
        self.headers = {
            "x-ratelimit-remaining-tokens": str(rem_tokens),
            "x-ratelimit-reset-tokens": "1.0s",
        }

    def parse(self) -> SimpleNamespace:
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self._content))],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=40, total_tokens=140),
        )


class _FakeOpenAIClient:
    """Mock OpenAI client simulating a missing item in batch 1 and successful fallback + resume."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(
                with_raw_response=SimpleNamespace(create=self._create)
            )
        )

    def _create(self, **kwargs: object) -> _FakeRawResponse:
        messages = kwargs["messages"]
        user_msg = messages[1]["content"]
        json_part = user_msg.split("\n\n", 1)[1]
        batch = json.loads(json_part)
        pids = [item["paragraph_id"] for item in batch]
        self.calls.append(pids)

        # On first multi-item call, omit the last item to verify single-item fallback.
        returned_pids = pids[:-1] if len(self.calls) == 1 and len(pids) > 1 else pids
        items = [
            {
                "paragraph_id": pid,
                "label": 1 if pid.endswith("1") else 0,
                "confidence": "high",
                "rationale": "Mock guideline judgment",
            }
            for pid in returned_pids
        ]
        return _FakeRawResponse(json.dumps({"items": items}))


def test_run_llm_labeler_batching_fallback_resume_and_gold_guardrail(tmp_path: Path) -> None:
    pool_csv = tmp_path / "silver_pool.csv"
    out_csv = tmp_path / "silver_labels.csv"
    summary_json = tmp_path / "summary.json"
    pids = _write_pool_csv(pool_csv, n=3)

    cfg = LLMLabelerConfig(batch_size=2, min_remaining_tokens_buffer=1000)
    fake_client = _FakeOpenAIClient()

    # Guardrail: must refuse writing to gold_labels.csv.
    with pytest.raises(ValueError, match="gold_labels.csv"):
        run_llm_labeler(
            pool_csv=pool_csv,
            out_csv=tmp_path / "gold_labels.csv",
            config=cfg,
            client=fake_client,  # type: ignore[arg-type]
            sleep_fn=lambda _: None,
        )

    # First run with limit=2: batch of 2 omits pid[1], triggers single-item fallback for pid[1].
    stats1 = run_llm_labeler(
        pool_csv=pool_csv,
        out_csv=out_csv,
        config=cfg,
        limit=2,
        client=fake_client,  # type: ignore[arg-type]
        sleep_fn=lambda _: None,
    )
    assert stats1["labeled_total"] == 2
    assert stats1["single_item_fallbacks_this_run"] == 1
    assert stats1["remaining"] == 1

    # Second run (resume): only pid[2] should be sent.
    stats2 = run_llm_labeler(
        pool_csv=pool_csv,
        out_csv=out_csv,
        config=cfg,
        summary_json=summary_json,
        client=fake_client,  # type: ignore[arg-type]
        sleep_fn=lambda _: None,
    )
    assert stats2["labeled_total"] == 3
    assert stats2["remaining"] == 0
    assert stats2["api_requests_this_run"] == 1
    assert summary_json.is_file()

    saved = load_existing_labels(out_csv)
    assert set(saved.keys()) == set(pids)
    assert saved[pids[0]]["label"] == "1"
    assert saved[pids[0]]["label_source"] == "llm_groq"
    with out_csv.open("r", encoding="utf-8", newline="") as handle:
        header = next(csv.reader(handle))
    assert header == SILVER_LABEL_COLUMNS


def test_agreement_compare_and_sample_relabel(tmp_path: Path) -> None:
    ref_csv = tmp_path / "gold.csv"
    pred_csv = tmp_path / "groq.csv"
    summary_json = tmp_path / "agreement.json"
    disagreements_csv = tmp_path / "disagreements.csv"
    relabel_pool_csv = tmp_path / "relabel_pool.csv"

    rows_ref = [
        {"paragraph_id": f"p{i}", "company": "TestCo", "sector": "Energy", "page": str(i), "label": str(lbl), "note": "", "text": f"Text {i}"}
        for i, lbl in enumerate([1, 1, 1, 0, 0, 0, 1, 0, 0, 1], start=1)
    ]
    # 1 disagreement on p10 (ref=1, pred=0) -> 9/10 agree -> kappa = 0.80.
    rows_pred = [
        {"paragraph_id": f"p{i}", "company": "TestCo", "sector": "Energy", "page": str(i), "label": str(lbl), "confidence": "high", "rationale": "r", "text": f"Text {i}"}
        for i, lbl in enumerate([1, 1, 1, 0, 0, 0, 1, 0, 0, 0], start=1)
    ]
    for path, rows in ((ref_csv, rows_ref), (pred_csv, rows_pred)):
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    summary = compute_agreement(
        ref_csv=ref_csv,
        pred_csv=pred_csv,
        summary_json=summary_json,
        disagreements_csv=disagreements_csv,
    )
    assert summary["n_shared"] == 10
    assert summary["n_disagreements"] == 1
    assert summary["cohen_kappa"] == pytest.approx(0.8, abs=1e-4)
    assert summary["accuracy"] == pytest.approx(0.9, abs=1e-4)
    assert summary_json.is_file()
    assert disagreements_csv.is_file()

    sample_relabel_subset(gold_csv=ref_csv, out_pool_csv=relabel_pool_csv, fraction=0.20, seed=42)
    with relabel_pool_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == RELABEL_POOL_COLUMNS
        assert "label" not in (reader.fieldnames or [])
        relabel_rows = list(reader)
    assert len(relabel_rows) == 2


def test_build_unified_labels_merges_and_adjudicates(tmp_path: Path) -> None:
    def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    train_csv = tmp_path / "train.csv"
    vt_p_csv = tmp_path / "vt_p.csv"
    vt_s_csv = tmp_path / "vt_s.csv"
    adj_json = tmp_path / "adj.json"
    out_csv = tmp_path / "labels.csv"
    summary_json = tmp_path / "summary.json"
    summary_md = tmp_path / "summary.md"

    _write_csv(
        train_csv,
        [
            {
                "paragraph_id": "tr_1", "document_id": "tr_doc", "company": "TrainCo",
                "sector": "Tech", "report_year": 2024, "page": 1, "n_words": 40,
                "sampling_source": "random", "sampling_stratum": "hybrid",
                "label": 1, "confidence": "high", "rationale": "Scope 1",
                "label_source": "llm_groq", "model_id": "openai/gpt-oss-120b",
                "labeled_at_utc": "2026-11-30T00:00:00Z", "text": "Scope 1 emissions.",
            }
        ],
    )
    _write_csv(
        vt_p_csv,
        [
            {
                "paragraph_id": "val_1", "document_id": "val_doc", "company": "ValCo",
                "sector": "Materials", "report_year": 2024, "page": 2, "n_words": 45,
                "sampling_source": "random", "sampling_stratum": "hybrid",
                "label": 1, "confidence": "high", "rationale": "TCFD",
                "label_source": "llm_groq", "model_id": "openai/gpt-oss-120b",
                "labeled_at_utc": "2026-11-30T00:00:00Z", "text": "TCFD risk.",
            },
            {
                "paragraph_id": "test_1", "document_id": "test_doc", "company": "TestCo",
                "sector": "Energy", "report_year": 2024, "page": 3, "n_words": 50,
                "sampling_source": "random", "sampling_stratum": "unbiased_random",
                "label": 0, "confidence": "medium", "rationale": "Water only",
                "label_source": "llm_groq", "model_id": "openai/gpt-oss-120b",
                "labeled_at_utc": "2026-11-30T00:00:00Z", "text": "TCFD water risk.",
            },
        ],
    )
    _write_csv(
        vt_s_csv,
        [
            {
                "paragraph_id": "val_1", "document_id": "val_doc", "company": "ValCo",
                "sector": "Materials", "report_year": 2024, "page": 2, "n_words": 45,
                "sampling_source": "random", "sampling_stratum": "hybrid",
                "label": 1, "confidence": "high", "rationale": "TCFD",
                "label_source": "llm_groq", "model_id": "qwen/qwen3.8-27b",
                "labeled_at_utc": "2026-11-30T00:00:00Z", "text": "TCFD risk.",
            },
            {
                "paragraph_id": "test_1", "document_id": "test_doc", "company": "TestCo",
                "sector": "Energy", "report_year": 2024, "page": 3, "n_words": 50,
                "sampling_source": "random", "sampling_stratum": "unbiased_random",
                "label": 1, "confidence": "high", "rationale": "TCFD climate risk",
                "label_source": "llm_groq", "model_id": "qwen/qwen3.8-27b",
                "labeled_at_utc": "2026-11-30T00:00:00Z", "text": "TCFD water risk.",
            },
        ],
    )
    adj_json.write_text(
        json.dumps({"adjudications": {"test_1": {"label": 1, "rule": "Section 3.5: TCFD"}}}),
        encoding="utf-8",
    )

    out_df, summary = build_unified_labels(
        train_csv=train_csv,
        val_test_primary_csv=vt_p_csv,
        val_test_secondary_csv=vt_s_csv,
        adjudications_json=adj_json,
        out_labels_csv=out_csv,
        val_companies=["ValCo"],
        test_companies=["TestCo"],
        summary_json=summary_json,
        summary_md=summary_md,
    )
    assert list(out_df.columns) == UNIFIED_LABEL_COLUMNS
    assert len(out_df) == 3
    assert summary["val_test_dual_llm"] == {
        "total": 2, "unanimous": 1, "adjudicated": 1, "unanimous_rate": 0.5
    }
    test_row = out_df[out_df["paragraph_id"] == "test_1"].iloc[0]
    assert int(test_row["label"]) == 1
    assert test_row["label_provenance"] == "dual_llm_adjudicated"
    assert summary_json.is_file()
    assert summary_md.is_file()
    assert "TCFD water risk." not in summary_md.read_text(encoding="utf-8")
