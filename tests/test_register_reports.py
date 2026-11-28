"""Unit tests for Phase 1 report registration and metadata validation."""

from __future__ import annotations

from pathlib import Path

import fitz
import pytest

from climatescope.ingestion.register_reports import (
    build_report_records,
    compute_sha256,
    validate_records,
    write_reports_csv,
)


def _create_dummy_pdf(path: Path, text: str, pages: int = 2) -> Path:
    doc = fitz.open()
    for idx in range(pages):
        page = doc.new_page()
        page.insert_text((72, 72), f"{text} - page {idx + 1}")
    doc.save(path)
    doc.close()
    return path


def test_build_and_write_reports_csv(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    pdf_a = _create_dummy_pdf(raw_dir / "company_a_2024.pdf", "Company A Sustainability", pages=3)
    pdf_b = _create_dummy_pdf(raw_dir / "company_b_2023.pdf", "Company B ESG", pages=1)

    overrides = {
        "company_a_2024.pdf": {
            "document_id": "company_a_2024",
            "company": "Company A",
            "sector": "Technology",
            "report_year": 2024,
            "report_type": "sustainability",
            "source_url": "not_recorded",
        },
        "company_b_2023.pdf": {
            "document_id": "company_b_2023",
            "company": "Company B",
            "sector": "Energy",
            "report_year": 2023,
            "report_type": "esg",
            "source_url": "not_recorded",
        },
    }

    records = build_report_records(raw_dir, overrides)
    assert len(records) == 2
    assert records[0]["pages"] == 3
    assert records[1]["pages"] == 1
    assert records[0]["sha256"] == compute_sha256(pdf_a)
    assert records[1]["sha256"] == compute_sha256(pdf_b)
    assert records[0]["sha256"] != records[1]["sha256"]

    out_csv = write_reports_csv(records, tmp_path / "reports.csv")
    assert out_csv.is_file()


def test_validate_rejects_duplicate_hash() -> None:
    base = {
        "document_id": "doc_1",
        "filename": "a.pdf",
        "company": "A",
        "sector": "Tech",
        "report_year": 2024,
        "report_type": "sustainability",
        "source_url": "not_recorded",
        "sha256": "abc123",
        "pages": 10,
        "file_size_mb": 1.2,
    }
    dup = {**base, "document_id": "doc_2", "filename": "b.pdf"}
    with pytest.raises(ValueError, match="Duplicate SHA-256"):
        validate_records([base, dup])


def test_validate_rejects_empty_field_and_bad_report_type() -> None:
    bad_empty = {
        "document_id": "doc_1",
        "filename": "a.pdf",
        "company": "",
        "sector": "Tech",
        "report_year": 2024,
        "report_type": "sustainability",
        "source_url": "not_recorded",
        "sha256": "abc123",
        "pages": 10,
        "file_size_mb": 1.2,
    }
    with pytest.raises(ValueError, match="empty field 'company'"):
        validate_records([bad_empty])

    bad_type = {**bad_empty, "company": "A", "report_type": "marketing"}
    with pytest.raises(ValueError, match="invalid report_type"):
        validate_records([bad_type])
