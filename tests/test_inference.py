"""Unit tests for Phase 11 Stage 1 inference engine and CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import fitz
import numpy as np
import pandas as pd

from climatescope.inference.predict import (
    analyze_pdf_stage1,
    extract_clean_body_paragraphs,
    resolve_default_model_ref,
    save_stage1_outputs,
)


def _create_synthetic_esg_pdf(pdf_path: Path) -> Path:
    """Create a 2-page synthetic corporate sustainability PDF with PyMuPDF."""
    doc = fitz.open()

    p1 = doc.new_page()
    p1.insert_textbox(
        fitz.Rect(72, 100, 520, 320),
        (
            "Our company has committed to achieving net-zero Scope 1 and Scope 2 greenhouse "
            "gas emissions across all global operations by 2040, supported by a 45 percent "
            "interim reduction target aligned with the Paris Agreement and verified under SBTi. "
            "We also disclosed our Scope 3 value-chain carbon footprint in accordance with TCFD."
        ),
        fontsize=11,
    )
    p1.insert_textbox(
        fitz.Rect(72, 340, 520, 540),
        (
            "Employee health and workplace safety remained our highest operational priority "
            "during the fiscal year. Over twelve thousand employees completed mandatory safety "
            "leadership training, and our independent board governance committee reviewed "
            "executive compensation policies and regional community volunteering programs."
        ),
        fontsize=11,
    )

    p2 = doc.new_page()
    p2.insert_textbox(
        fitz.Rect(72, 100, 520, 320),
        (
            "To mitigate physical and transition climate risks, we expanded renewable electricity "
            "procurement to seventy percent of total facility consumption and commissioned two "
            "carbon capture and methane abatement projects at our upstream industrial sites."
        ),
        fontsize=11,
    )
    p2.insert_textbox(
        fitz.Rect(72, 340, 520, 540),
        (
            "Water stewardship and municipal waste recycling programs across our packaging plants "
            "reduced freshwater withdrawals by eight percent compared with the prior baseline year, "
            "while supplier diversity initiatives expanded local procurement partnerships."
        ),
        fontsize=11,
    )

    doc.save(pdf_path)
    doc.close()
    return pdf_path


class _StubStage1Classifier:
    """Deterministic keyword-based stub matching Stage1Classifier interface."""

    model_ref = "stub-climatebert-f-256"
    device = "cpu"
    max_length = 256
    positive_index = 1

    def predict_proba(
        self,
        texts: list[str],
        batch_size: int = 16,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        probs: list[float] = []
        for idx, text in enumerate(texts, start=1):
            low = text.lower()
            is_climate = any(kw in low for kw in ("net-zero", "greenhouse", "scope 1", "climate risk", "methane"))
            probs.append(0.95 if is_climate else 0.05)
            if on_progress is not None:
                on_progress(idx, len(texts))
        return np.asarray(probs, dtype=float), {
            "device": "cpu",
            "max_length": 256,
            "batch_size": batch_size,
            "elapsed_seconds": 0.05,
            "throughput_para_per_sec": round(len(texts) / 0.05, 2),
        }


def test_resolve_default_model_ref_hf_and_env(monkeypatch: Any) -> None:
    assert resolve_default_model_ref("canakbs/climatescope-climatebert-f") == "canakbs/climatescope-climatebert-f"
    monkeypatch.setenv("CLIMATESCOPE_MODEL_ID", "org/custom-climate-model")
    assert resolve_default_model_ref(None) == "org/custom-climate-model"


def test_extract_clean_body_paragraphs_on_synthetic_pdf(tmp_path: Path) -> None:
    pdf_path = _create_synthetic_esg_pdf(tmp_path / "sample_esg_2025.pdf")
    paragraphs, stats = extract_clean_body_paragraphs(pdf_path)

    assert stats["document_id"] == "sample_esg_2025"
    assert stats["n_pages"] == 2
    assert len(paragraphs) == 4
    assert all(p["para_type"] == "body" for p in paragraphs)
    assert all(p["paragraph_id"].startswith("sample_esg_2025_P_") for p in paragraphs)


def test_analyze_pdf_stage1_and_save_outputs(tmp_path: Path) -> None:
    pdf_path = _create_synthetic_esg_pdf(tmp_path / "sample_esg_2025.pdf")
    progress_calls: list[tuple[int, int]] = []

    analysis = analyze_pdf_stage1(
        pdf_path=pdf_path,
        classifier=_StubStage1Classifier(),  # type: ignore[arg-type]
        threshold=0.50,
        on_progress=lambda done, total: progress_calls.append((done, total)),
    )

    summary = analysis["stage1_summary"]
    assert summary["n_scored_paragraphs"] == 4
    assert summary["n_climate_paragraphs"] == 2
    assert summary["n_non_climate_paragraphs"] == 2
    assert summary["paragraph_reduction_pct"] == 50.0
    assert summary["positive_pages"] == [1, 2]
    assert progress_calls[-1] == (4, 4)

    out_dir = tmp_path / "stage1_out"
    json_path, csv_path = save_stage1_outputs(analysis, out_dir)
    assert json_path.is_file()
    assert csv_path.is_file()

    saved_json = json.loads(json_path.read_text(encoding="utf-8"))
    assert "all_paragraphs" not in saved_json
    assert len(saved_json["climate_paragraphs"]) == 2
    assert saved_json["stage1_summary"]["positive_pages"] == [1, 2]

    saved_df = pd.read_csv(csv_path)
    assert len(saved_df) == 2
    assert set(saved_df["label"].tolist()) == {1}
