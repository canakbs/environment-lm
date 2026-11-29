"""Unit tests for Phase 2 PDF extraction quality diagnostics."""

from __future__ import annotations

from pathlib import Path

import fitz

from climatescope.processing.diagnostics import analyze_pdf, write_diagnostics_markdown


def _make_single_column_pdf(path: Path) -> Path:
    doc = fitz.open()
    body = " ".join(
        [
            "Our company measures Scope 1 and Scope 2 greenhouse gas emissions annually across all global facilities."
        ]
        * 12
    )
    for _ in range(2):
        page = doc.new_page(width=612, height=792)
        page.insert_textbox(fitz.Rect(72, 100, 540, 700), body, fontsize=11)
    doc.save(path)
    doc.close()
    return path


def _make_multi_column_pdf(path: Path) -> Path:
    doc = fitz.open()
    left_col = " ".join(["Left column climate disclosure discussing net zero transition risks."] * 10)
    right_col = " ".join(["Right column emissions inventory covering Scope 1 and Scope 2 metrics."] * 10)
    page = doc.new_page(width=612, height=792)
    page.insert_textbox(fitz.Rect(50, 100, 280, 700), left_col, fontsize=10)
    page.insert_textbox(fitz.Rect(320, 100, 560, 700), right_col, fontsize=10)
    doc.save(path)
    doc.close()
    return path


def _make_empty_low_text_pdf(path: Path) -> Path:
    doc = fitz.open()
    for idx in range(3):
        page = doc.new_page(width=612, height=792)
        page.insert_text((72, 72), f"Page {idx + 1}")
    doc.save(path)
    doc.close()
    return path


def test_single_column_pdf_passes_diagnostics(tmp_path: Path) -> None:
    pdf_path = _make_single_column_pdf(tmp_path / "single.pdf")
    result = analyze_pdf(pdf_path, document_id="single_2024", company="SingleCo")
    assert result["pages"] == 2
    assert result["avg_words_per_page"] > 100
    assert result["empty_pages"] == 0
    assert result["multi_column_page_ratio"] == 0.0
    assert result["needs_ocr_flag"] is False
    assert result["status"] == "ok"


def test_multi_column_pdf_detected(tmp_path: Path) -> None:
    pdf_path = _make_multi_column_pdf(tmp_path / "multi.pdf")
    result = analyze_pdf(pdf_path, document_id="multi_2024", company="MultiCo")
    assert result["pages"] == 1
    assert result["multi_column_page_ratio"] == 1.0
    assert result["needs_ocr_flag"] is False


def test_low_text_pdf_flagged_for_ocr(tmp_path: Path) -> None:
    pdf_path = _make_empty_low_text_pdf(tmp_path / "low_text.pdf")
    result = analyze_pdf(pdf_path, document_id="low_2024", company="LowTextCo")
    assert result["pages"] == 3
    assert result["empty_pages"] == 3
    assert result["empty_page_ratio"] == 1.0
    assert result["needs_ocr_flag"] is True
    assert result["status"] == "flagged_low_text_or_ocr"
    assert "avg_words_per_page" in result["flag_reason"]


def test_write_diagnostics_markdown(tmp_path: Path) -> None:
    pdf_path = _make_single_column_pdf(tmp_path / "single.pdf")
    row = analyze_pdf(pdf_path, document_id="single_2024", company="SingleCo")
    out_md = write_diagnostics_markdown(
        rows=[row],
        sectors_by_doc={"single_2024": "Technology"},
        output_md=tmp_path / "summary.md",
        min_avg_words=80.0,
    )
    content = out_md.read_text(encoding="utf-8")
    assert "# PDF Extraction Quality Diagnostics Summary" in content
    assert "| SingleCo | Technology |" in content
    assert "`ok`" in content
