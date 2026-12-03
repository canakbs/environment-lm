"""Unit tests for Phase 13 Streamlit demo helpers, HF Hub upload script, and packaging docs."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from climatescope.extraction.table_extractor import extract_tables_from_pages
from climatescope.inference.predict import extract_clean_body_paragraphs

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_module_from_path(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_streamlit_app_demo_pdf_and_helpers(tmp_path: Path, monkeypatch: Any) -> None:
    app_mod = _load_module_from_path("climatescope_app", REPO_ROOT / "app.py")

    # Built-in 3-page synthetic demo PDF extracts cleanly and passes selective table rules
    demo_bytes = app_mod.build_sample_demo_pdf_bytes()
    assert demo_bytes.startswith(b"%PDF")
    demo_pdf = tmp_path / "demo.pdf"
    demo_pdf.write_bytes(demo_bytes)

    paragraphs, stats = extract_clean_body_paragraphs(demo_pdf)
    assert stats["n_pages"] == 3
    assert len(paragraphs) >= 5

    tables, tstats = extract_tables_from_pages(demo_pdf, pages=[1, 3], document_id="demo")
    assert tstats["n_pages_scanned"] == 2
    assert len(tables) == 1
    assert tables[0].page == 1
    assert "129,500" in tables[0].markdown
    assert "TRIR" not in tables[0].markdown

    # CSV export helper (populated + empty)
    csv_bytes = app_mod.format_climate_paragraphs_csv(
        [
            {
                "document_id": "demo",
                "paragraph_id": "demo_P_00001",
                "page": 1,
                "n_words": 40,
                "prob_climate": 0.98,
                "label": 1,
                "text": "Net-zero Scope 1 and 2 emissions by 2050.",
            }
        ]
    )
    df = pd.read_csv(tmp_path / "dummy.csv" if False else pd.io.common.BytesIO(csv_bytes))
    assert len(df) == 1
    assert df.iloc[0]["paragraph_id"] == "demo_P_00001"

    empty_csv = app_mod.format_climate_paragraphs_csv([])
    assert b"paragraph_id" in empty_csv

    # GROQ_API_KEY detection
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert app_mod.check_groq_available() is False
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_123")
    assert app_mod.check_groq_available() is True


def test_hf_hub_upload_script_validation_and_dry_run(tmp_path: Path) -> None:
    upload_mod = _load_module_from_path(
        "upload_to_hf_hub", REPO_ROOT / "scripts/upload_to_hf_hub.py"
    )

    model_dir = tmp_path / "best_model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"architectures": ["RobertaForSequenceClassification"]}', encoding="utf-8")

    with pytest.raises(FileNotFoundError):
        upload_mod.validate_model_directory(model_dir)

    (model_dir / "model.safetensors").write_bytes(b"fake-weights")
    (model_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (model_dir / "ignored_optimizer.pt").write_bytes(b"should-not-upload")

    files = upload_mod.validate_model_directory(model_dir)
    names = {f.name for f in files}
    assert names == {"config.json", "model.safetensors", "tokenizer.json"}

    readme = upload_mod.build_hf_readme(REPO_ROOT / "docs/model_card.md", "canakbs/climatescope-climatebert-f-256")
    assert readme.startswith("---\n")
    assert "base_model: climatebert/distilroberta-base-climate-f" in readme
    assert "canakbs/climatescope-climatebert-f-256" in readme

    summary = upload_mod.upload_model_to_hub(
        repo_id="canakbs/climatescope-climatebert-f-256",
        model_dir=model_dir,
        model_card_path=REPO_ROOT / "docs/model_card.md",
        dry_run=True,
    )
    assert summary["dry_run"] is True
    assert "README.md" in summary["files"]


def test_packaging_and_portfolio_docs_present() -> None:
    dockerfile = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "EXPOSE 7860" in dockerfile
    assert "streamlit" in dockerfile and "app.py" in dockerfile

    assert (REPO_ROOT / ".dockerignore").is_file()

    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "0.9275" in readme
    assert "79.73%" in readme

    data_card = (REPO_ROOT / "docs/data_card.md").read_text(encoding="utf-8")
    assert "0.9057" in data_card
    assert "0.0851" in data_card

    model_card = (REPO_ROOT / "docs/model_card.md").read_text(encoding="utf-8")
    assert "237.19" in model_card
    assert "12.72" in model_card
