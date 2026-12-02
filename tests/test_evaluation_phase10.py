"""Unit tests for Phase 10 evaluation modules (synthetic fixtures; never touches real test split)."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from climatescope.evaluation.benchmark import (
    compute_group_breakdown,
    compute_token_reduction_stats,
    evaluate_model_on_test,
    summarize_multiseed_test,
)
from climatescope.evaluation.error_analysis import categorize_error, run_error_analysis
from climatescope.evaluation.latency import run_latency_benchmark
from climatescope.evaluation.report import generate_evaluation_report


def _build_synthetic_dataset(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Create synthetic labels.csv, splits.json, and a fitted sklearn model under tmp_path."""
    rows = [
        # Train
        ("p_tr_1", "TrainCoA", "Energy", "doc1", 1, 1, "We target net zero Scope 1 and Scope 2 GHG emissions by 2040."),
        ("p_tr_2", "TrainCoA", "Energy", "doc1", 2, 1, "Carbon capture and methane reduction cut CO2e across upstream assets."),
        ("p_tr_3", "TrainCoA", "Energy", "doc1", 3, 0, "Employee safety training hours increased across all regional facilities."),
        ("p_tr_4", "TrainCoB", "Materials", "doc2", 1, 0, "Plastic waste recycling and water stewardship programs expanded."),
        # Val
        ("p_va_1", "ValCo", "Energy", "doc3", 1, 1, "TCFD physical climate risk assessment guides our decarbonization plan."),
        ("p_va_2", "ValCo", "Energy", "doc3", 2, 0, "Board governance committee reviewed executive compensation."),
        # Test
        ("p_te_1", "TestCoA", "Energy", "doc4", 1, 1, "Scope 1, Scope 2, and Scope 3 greenhouse gas emissions fell 12 percent."),
        ("p_te_2", "TestCoA", "Energy", "doc4", 2, 1, "Renewable electricity procurement supports our Paris Agreement net-zero goal."),
        ("p_te_3", "TestCoA", "Energy", "doc4", 3, 0, "Water recycling and wastewater treatment reduced freshwater withdrawal."),
        ("p_te_4", "TestCoB", "Industrials", "doc5", 1, 1, "Low-carbon steel production lowers embodied carbon footprint and CO2."),
        ("p_te_5", "TestCoB", "Industrials", "doc5", 2, 0, "Community volunteering and workplace diversity initiatives grew this year."),
        ("p_te_6", "TestCoB", "Industrials", "doc5", 3, 0, "Scrap metal sorting and landfill waste diversion improved site efficiency."),
    ]
    df = pd.DataFrame(
        rows,
        columns=["paragraph_id", "company", "sector", "doc_id", "page", "label", "text"],
    )
    labels_csv = tmp_path / "labels.csv"
    df.to_csv(labels_csv, index=False)

    splits = {
        "companies": {
            "train": ["TrainCoA", "TrainCoB"],
            "val": ["ValCo"],
            "test": ["TestCoA", "TestCoB"],
        },
        "paragraph_ids": {
            "train": ["p_tr_1", "p_tr_2", "p_tr_3", "p_tr_4"],
            "val": ["p_va_1", "p_va_2"],
            "test": ["p_te_1", "p_te_2", "p_te_3", "p_te_4", "p_te_5", "p_te_6"],
        },
    }
    splits_json = tmp_path / "splits.json"
    splits_json.write_text(json.dumps(splits), encoding="utf-8")

    train_df = df[df["paragraph_id"].isin(splits["paragraph_ids"]["train"])]
    pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer()),
            ("clf", LogisticRegression(max_iter=500, random_state=42)),
        ]
    )
    pipe.fit(train_df["text"].tolist(), train_df["label"].tolist())
    model_path = tmp_path / "model.joblib"
    joblib.dump({"pipeline": pipe, "seed": 42, "experiment_id": "E1_tfidf_logreg"}, model_path)
    return labels_csv, splits_json, model_path


def test_group_breakdown_and_token_reduction() -> None:
    df = pd.DataFrame(
        {
            "company": ["CoA", "CoA", "CoB", "CoB"],
            "text": ["a b c d", "e f", "g h i j k l", "m n"],
        }
    )
    y_true = np.array([1, 0, 1, 0])
    y_pred = np.array([1, 0, 0, 0])
    y_prob = np.array([0.9, 0.1, 0.4, 0.2])

    by_comp = compute_group_breakdown(df, y_true, y_pred, y_prob, "company")
    assert set(by_comp.keys()) == {"CoA", "CoB"}
    assert by_comp["CoA"]["recall"] == 1.0
    assert by_comp["CoB"]["recall"] == 0.0

    tr = compute_token_reduction_stats(df["text"].tolist(), y_pred)
    assert tr["n_total_paragraphs"] == 4
    assert tr["n_passed_paragraphs"] == 1
    assert tr["paragraph_reduction_pct"] == 75.0
    assert tr["total_words"] == 14
    assert tr["passed_words"] == 4


def test_benchmark_latency_error_analysis_and_report_end_to_end(tmp_path: Path) -> None:
    labels_csv, splits_json, model_path = _build_synthetic_dataset(tmp_path)
    reports_dir = tmp_path / "reports"
    runs_dir = reports_dir / "runs"
    diag_dir = reports_dir / "diagnostics"
    bench_csv = reports_dir / "benchmark_results.csv"
    preds_dir = tmp_path / "preds"

    # 1. Benchmark (sklearn backend)
    payload = evaluate_model_on_test(
        model_type="sklearn",
        model_path=model_path,
        seed=42,
        n_bootstrap=50,
        labels_csv=labels_csv,
        splits_json=splits_json,
        benchmark_csv=bench_csv,
        runs_dir=runs_dir,
        predictions_dir=preds_dir,
        update_benchmark=True,
    )
    assert payload["split"] == "test"
    assert payload["test_metrics"]["n_samples"] == 6
    assert set(payload["per_company_metrics"].keys()) == {"TestCoA", "TestCoB"}
    assert set(payload["per_sector_metrics"].keys()) == {"Energy", "Industrials"}
    assert bench_csv.is_file()
    assert (runs_dir / "E1_tfidf_logreg" / "seed_42" / "test_metrics.json").is_file()

    # Multi-seed summary aggregation
    summary = summarize_multiseed_test(
        runs_dir=runs_dir,
        output_json=diag_dir / "phase10_test_summary.json",
    )
    assert summary["n_test_runs"] == 1
    assert summary["leaderboard"][0]["benchmark_experiment_id"] == "E1_tfidf_logreg"

    # 2. Latency benchmark (CPU sklearn)
    lat = run_latency_benchmark(
        model_type="sklearn",
        model_path=model_path,
        split="test",
        n_repeats=2,
        labels_csv=labels_csv,
        splits_json=splits_json,
        output_json=diag_dir / "latency_cpu.json",
    )
    assert lat["device"] == "cpu"
    assert lat["throughput_para_per_sec"] > 0
    assert (diag_dir / "latency_cpu.json").is_file()

    # 3. Error analysis (verify commit-safe outputs omit raw text)
    preds_csv = Path(payload["predictions_path"])
    err = run_error_analysis(
        primary_preds_csv=preds_csv,
        preds_dir=preds_dir,
        output_json=diag_dir / "error_analysis_summary.json",
        output_md=diag_dir / "error_analysis_summary.md",
    )
    assert err["primary_model"]["n_samples"] == 6
    err_json_text = (diag_dir / "error_analysis_summary.json").read_text(encoding="utf-8")
    assert "Scope 1, Scope 2, and Scope 3 greenhouse gas" not in err_json_text
    assert Path(err["local_full_text_error_cases_csv"]).is_file()

    # 4. Programmatic report
    report_md = generate_evaluation_report(
        reports_dir=reports_dir,
        output_md=reports_dir / "evaluation_report.md",
    )
    assert "E1_tfidf_logreg" in report_md
    assert "TestCoA" in report_md
    assert "TODO" in report_md  # missing annotation/phase9 files stay explicitly TODO


def test_categorize_error_rules() -> None:
    assert categorize_error("Water recycling and plastic waste management.", 0, 1, 0.72, 60) == "general_env_non_climate"
    assert categorize_error("Board sustainability governance committee met twice.", 0, 1, 0.65, 50) == "generic_esg_boilerplate"
    assert categorize_error("Long operational paragraph " * 80, 1, 0, 0.30, 240, max_length_hint=256) == "truncation_risk_long_para"
    assert categorize_error("Solar panels were installed on factory roofs.", 1, 0, 0.30, 40) == "implicit_climate_cue"
    assert categorize_error("Scope 2 emissions declined.", 1, 0, 0.42, 40) == "borderline_probability"
