"""Unit tests for Phase 12 Stage 2 selective table extraction, LLM extraction, and verification."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import fitz
import numpy as np

from climatescope.extraction import (
    EvidenceRef,
    ExtractedTable,
    Stage2Config,
    Stage2LLMConfig,
    TableExtractionConfig,
    analyze_pdf_end_to_end,
    clean_table_matrix,
    extract_tables_from_pages,
    matrix_to_markdown,
    parse_structured_extraction,
    render_executive_summary_markdown,
    run_stage2_extraction,
    save_stage2_outputs,
    validate_table_matrix,
    verify_extraction_evidence,
)


def _draw_ruled_table(
    page: fitz.Page,
    x0: float,
    y0: float,
    col_widths: list[float],
    row_height: float,
    rows: list[list[str]],
    fontsize: float = 9.5,
) -> None:
    """Draw a clean vector-ruled grid table onto a PyMuPDF page."""
    n_rows = len(rows)
    n_cols = len(col_widths)
    total_w = sum(col_widths)
    total_h = n_rows * row_height

    shape = page.new_shape()
    # Horizontal lines
    for r in range(n_rows + 1):
        y = y0 + r * row_height
        shape.draw_line(fitz.Point(x0, y), fitz.Point(x0 + total_w, y))
    # Vertical lines
    cx = x0
    for c in range(n_cols + 1):
        shape.draw_line(fitz.Point(cx, y0), fitz.Point(cx, y0 + total_h))
        if c < n_cols:
            cx += col_widths[c]
    shape.finish(color=(0, 0, 0), width=0.8)
    shape.commit()

    # Cell text
    for r_idx, row in enumerate(rows):
        cx = x0
        for c_idx, cell_text in enumerate(row):
            rect = fitz.Rect(
                cx + 4,
                y0 + r_idx * row_height + 4,
                cx + col_widths[c_idx] - 4,
                y0 + (r_idx + 1) * row_height - 2,
            )
            page.insert_textbox(rect, cell_text, fontsize=fontsize)
            cx += col_widths[c_idx]


def _create_synthetic_stage2_pdf(pdf_path: Path) -> Path:
    """Create a 3-page synthetic ESG PDF with narrative paragraphs and ruled tables."""
    doc = fitz.open()

    # Page 1: Climate-positive narrative + Climate emissions/targets table
    p1 = doc.new_page()
    p1.insert_textbox(
        fitz.Rect(50, 55, 540, 210),
        (
            "Acme Industrials is committed to achieving net-zero Scope 1 and Scope 2 greenhouse "
            "gas emissions by 2050, backed by an interim target to reduce operational emissions "
            "by 42 percent by 2030 against our FY20 baseline. Our TCFD-aligned climate governance "
            "framework assigns direct board sustainability committee oversight and links executive "
            "incentives to annual decarbonization milestones."
        ),
        fontsize=11,
    )
    _draw_ruled_table(
        p1,
        x0=50,
        y0=240,
        col_widths=[180, 100, 100, 110],
        row_height=28,
        rows=[
            ["Climate Metric", "FY20 Baseline", "FY23 Actual", "FY25 Target"],
            ["Scope 1 Emissions (tCO2e)", "95,000", "72,400", "65,000"],
            ["Scope 2 Market-Based (tCO2e)", "52,900", "28,800", "15,000"],
            ["Renewable Electricity (%)", "12%", "84%", "100%"],
        ],
    )

    # Page 2: Non-climate HR/safety narrative + Non-climate safety table (should NOT be scanned when page 2 is negative)
    p2 = doc.new_page()
    p2.insert_textbox(
        fitz.Rect(50, 55, 540, 210),
        (
            "Workplace health, safety training, and employee wellbeing remain foundational to our "
            "global manufacturing sites. During the reporting period over fourteen thousand staff "
            "completed leadership workshops, and our community foundation supported regional "
            "scholarships and supplier diversity initiatives across twenty local municipalities."
        ),
        fontsize=11,
    )
    _draw_ruled_table(
        p2,
        x0=50,
        y0=240,
        col_widths=[200, 120, 120],
        row_height=28,
        rows=[
            ["Safety KPI", "FY22", "FY23"],
            ["TRIFR", "1.18", "1.08"],
            ["LTIFR", "0.23", "0.19"],
        ],
    )

    # Page 3: Climate physical risk narrative + noisy 1-row decorative box (must be filtered out)
    p3 = doc.new_page()
    p3.insert_textbox(
        fitz.Rect(50, 55, 540, 220),
        (
            "Extreme weather events driven by climate change pose acute physical risks to our "
            "coastal logistics hubs, while carbon pricing mechanisms introduce transition policy "
            "exposure across European operations. To mitigate emissions, we deployed solar microgrids "
            "and electrified forty percent of our yard forklift fleet in FY23."
        ),
        fontsize=11,
    )
    _draw_ruled_table(
        p3,
        x0=50,
        y0=250,
        col_widths=[220, 220],
        row_height=26,
        rows=[["Case Study", "Coastal Resilience"]],
    )

    doc.save(pdf_path)
    doc.close()
    return pdf_path


class _StubStage1Classifier:
    model_ref = "stub-e3-256"
    device = "cpu"
    max_length = 256
    positive_index = 1

    def predict_proba(
        self,
        texts: list[str],
        batch_size: int = 16,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        probs = []
        for idx, text in enumerate(texts, start=1):
            low = text.lower()
            is_climate = any(kw in low for kw in ("net-zero", "scope 1", "tcfd", "climate change", "carbon pricing"))
            probs.append(0.96 if is_climate else 0.04)
            if on_progress:
                on_progress(idx, len(texts))
        return np.asarray(probs, dtype=float), {
            "device": "cpu",
            "max_length": 256,
            "batch_size": batch_size,
            "elapsed_seconds": 0.02,
            "throughput_para_per_sec": 150.0,
        }


class _MockOpenAIClient:
    """Mock OpenAI client supporting `.chat.completions.with_raw_response.create(...)`."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(
                with_raw_response=SimpleNamespace(create=self._create)
            )
        )

    def _create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        idx = min(len(self.calls) - 1, len(self._responses) - 1)
        content = self._responses[idx]
        parsed = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
            usage=SimpleNamespace(prompt_tokens=620, completion_tokens=310, total_tokens=930),
        )
        return SimpleNamespace(
            headers={"x-ratelimit-remaining-tokens": "9000", "x-ratelimit-reset-tokens": "1s"},
            parse=lambda: parsed,
        )


def test_load_stage2_config_yaml() -> None:
    cfg = Stage2Config.from_yaml("configs/extraction.yaml")
    assert cfg.table_extraction.backend == "auto"
    assert cfg.table_extraction.min_rows == 2
    assert cfg.llm.provider == "groq"
    assert cfg.llm.model == "openai/gpt-oss-120b"


def test_table_cleaning_validation_and_markdown_rendering() -> None:
    cfg = TableExtractionConfig()
    raw = [
        ["Metric | Unit", None, "FY22\nActual", "FY23"],
        [None, None, None, None],
        ["Scope 1 (tCO2e)", "", "80,000", "72,400"],
        ["Scope 1 (tCO2e)", "", "80,000", "72,400"],  # duplicate consecutive row
        ["Scope 2 (tCO2e)", "", "35,000", "28,800"],
    ]
    cleaned = clean_table_matrix(raw, cfg)
    assert len(cleaned) == 3  # blank row + dup row removed
    assert len(cleaned[0]) == 3  # blank middle col removed
    assert cleaned[0][0] == "Metric \\| Unit"

    ok, reason, meta = validate_table_matrix(cleaned, cfg)
    assert ok is True
    assert reason is None
    assert meta["n_rows"] == 3 and meta["n_cols"] == 3

    md, headers = matrix_to_markdown(cleaned)
    assert headers == ["Metric \\| Unit", "FY22 Actual", "FY23"]
    assert "| Scope 1 (tCO2e) | 80,000 | 72,400 |" in md

    # Reject prose layout box & TOC dotted leaders
    prose_box = [
        [" ".join(["word"] * 45), " ".join(["text"] * 45)],
        [" ".join(["more"] * 45), " ".join(["prose"] * 45)],
    ]
    ok_prose, reason_prose, _ = validate_table_matrix(prose_box, cfg)
    assert ok_prose is False and reason_prose == "prose_layout_box"

    toc_box = [
        ["Introduction ............", "Page 1"],
        ["Climate Strategy ........", "Page 10"],
        ["Governance ..............", "Page 20"],
    ]
    ok_toc, reason_toc, _ = validate_table_matrix(toc_box, cfg)
    assert ok_toc is False and reason_toc == "toc_dotted_leaders"


def test_selective_table_extraction_positive_pages_only(tmp_path: Path) -> None:
    pdf_path = _create_synthetic_stage2_pdf(tmp_path / "acme_esg_2023.pdf")

    # Only pages 1 and 3 are Stage-1 climate-positive; page 2 safety table MUST be skipped,
    # and page 3's 1-row decorative box MUST be filtered out.
    tables, stats = extract_tables_from_pages(
        pdf_path=pdf_path,
        pages=[1, 3],
        document_id="acme_esg_2023",
    )

    assert stats["pages_requested"] == [1, 3]
    assert stats["n_pages_scanned"] == 2
    assert len(tables) == 1
    assert tables[0].table_id == "acme_esg_2023_P001_T01"
    assert tables[0].page == 1
    assert tables[0].climate_signal_hits > 0
    assert "72,400" in tables[0].markdown
    assert "TRIFR" not in tables[0].markdown

    # Empty pages fast-path
    empty_tables, empty_stats = extract_tables_from_pages(pdf_path=pdf_path, pages=[])
    assert empty_tables == []
    assert empty_stats["n_pages_scanned"] == 0

    # Non-climate safety table on page 2 is dropped by climate signal filter even if page 2 is scanned
    p2_tables, p2_stats = extract_tables_from_pages(pdf_path=pdf_path, pages=[2])
    assert p2_tables == []
    assert p2_stats["dropped_reasons"].get("no_climate_signal", 0) >= 1


def test_parse_structured_extraction_and_deterministic_verification() -> None:
    paragraphs = [
        {
            "paragraph_id": "acme_P_00001",
            "page": 1,
            "n_words": 42,
            "text": (
                "Acme Industrials is committed to achieving net-zero Scope 1 and Scope 2 "
                "greenhouse gas emissions by 2050, backed by a 42 percent interim reduction by 2030."
            ),
        }
    ]
    tables = [
        ExtractedTable(
            table_id="acme_P001_T01",
            document_id="acme",
            page=1,
            table_index_on_page=1,
            n_rows=3,
            n_cols=3,
            n_words=24,
            fill_ratio=1.0,
            backend="pymupdf",
            climate_signal_hits=5,
            headers=["Metric", "FY20", "FY23"],
            markdown="| Metric | FY20 | FY23 |\n| --- | --- | --- |\n| Scope 1 Emissions (tCO2e) | 95,000 | 72,400 |",
        )
    ]

    payload = {
        "company_name": "Acme Industrials",
        "reporting_period": "FY23",
        "emissions_metrics": [
            {
                "scope": "scope_1",
                "metric_name": "Scope 1 Emissions",
                "value": "72,400",
                "unit": "tCO2e",
                "reporting_year": "FY23",
                "methodology_or_note": "Down from 95,000 in FY20",
                "evidence": [
                    {
                        "source_type": "table",
                        "source_id": "acme_P001_T01",
                        "page": 1,
                        "quote": "Scope 1 Emissions (tCO2e) 95,000 72,400",
                    }
                ],
            },
            {
                # Hallucinated number in quote -> should downgrade to id_page_only (partial)
                "scope": "scope_3",
                "metric_name": "Scope 3 Emissions",
                "value": "999,999",
                "unit": "tCO2e",
                "reporting_year": "FY23",
                "evidence": [
                    {
                        "source_type": "table",
                        "source_id": "acme_P001_T01",
                        "page": 1,
                        "quote": "Scope 3 Emissions 999,999 tCO2e",
                    }
                ],
            },
        ],
        "climate_targets": [
            {
                "target_type": "net_zero",
                "description": "Achieve net-zero Scope 1 and Scope 2 GHG emissions by 2050.",
                "target_year": "2050",
                "scope_covered": "Scope 1 and 2",
                "evidence": [
                    {
                        "source_type": "paragraph",
                        "source_id": "acme_P_00001",
                        "page": 1,
                        "quote": "achieving net-zero Scope 1 and Scope 2 greenhouse gas emissions by 2050",
                    }
                ],
            }
        ],
        "climate_risks": [
            {
                # Fabricated source_id -> must be flagged as unverified!
                "risk_category": "physical_acute",
                "title": "Fabricated risk",
                "description": "Invented drought risk.",
                "evidence": [
                    {
                        "source_type": "paragraph",
                        "source_id": "acme_P_99999",
                        "page": 9,
                        "quote": "invented drought risk",
                    }
                ],
            }
        ],
        "governance_and_frameworks": [],
        "mitigation_actions": [
            {
                # Custom LLM action_type should normalize cleanly to "other" instead of being dropped
                "action_type": "circular_economy_recycling",
                "title": "Circular decarbonization",
                "description": "Operational emissions target pathway.",
                "evidence": [
                    {
                        "source_type": "paragraph",
                        "source_id": "acme_P_00001",
                        "page": 1,
                        "quote": "net-zero Scope 1 and Scope 2 greenhouse gas emissions by 2050",
                    }
                ],
            }
        ],
        "executive_summary": {
            "overview": "Acme targets net-zero by 2050 [acme_P_00001, p.1; acme_P001_T01, p.1].",
            "key_takeaways": [
                {
                    "statement": "Net-zero Scope 1 & 2 committed for 2050.",
                    "evidence": [
                        {
                            "source_type": "paragraph",
                            "source_id": "acme_P_00001",
                            "page": 1,
                            "quote": "net-zero Scope 1 and Scope 2 greenhouse gas emissions by 2050",
                        }
                    ],
                }
            ],
            "notable_gaps_or_limitations": ["Scope 3 inventory not reported."],
        },
    }

    parsed = parse_structured_extraction("```json\n" + json.dumps(payload) + "\n```")
    assert parsed.mitigation_actions[0].action_type == "other"
    ver = verify_extraction_evidence(parsed, paragraphs, tables)

    assert ver["total_claims"] == 6
    assert ver["verified_claims"] == 4  # Scope 1 metric, Net-zero target, Mitigation action, Key takeaway
    assert ver["partial_claims"] == 1  # Hallucinated 999,999 quote caught!
    assert ver["unverified_claims"] == 1  # Fabricated acme_P_99999 caught!
    assert ver["overview_inline_ids_valid"] == ["acme_P_00001", "acme_P001_T01"]
    assert ver["overview_inline_ids_invalid"] == []
    assert len(ver["flagged_items"]) == 2


def test_end_to_end_stage1_stage2_and_save_outputs(tmp_path: Path) -> None:
    pdf_path = _create_synthetic_stage2_pdf(tmp_path / "acme_esg_2023.pdf")

    mock_json = json.dumps(
        {
            "company_name": "Acme Industrials",
            "reporting_period": "FY23",
            "emissions_metrics": [
                {
                    "scope": "scope_1",
                    "metric_name": "Scope 1 Emissions",
                    "value": "72,400",
                    "unit": "tCO2e",
                    "reporting_year": "FY23",
                    "methodology_or_note": "FY20 baseline 95,000 tCO2e",
                    "evidence": [
                        {
                            "source_type": "table",
                            "source_id": "acme_esg_2023_P001_T01",
                            "page": 1,
                            "quote": "Scope 1 Emissions (tCO2e) 95,000 72,400 65,000",
                        }
                    ],
                },
                {
                    "scope": "renewable_energy",
                    "metric_name": "Renewable Electricity Share",
                    "value": "84%",
                    "unit": "%",
                    "reporting_year": "FY23",
                    "evidence": [
                        {
                            "source_type": "table",
                            "source_id": "acme_esg_2023_P001_T01",
                            "page": 1,
                            "quote": "Renewable Electricity (%) 12% 84% 100%",
                        }
                    ],
                },
            ],
            "climate_targets": [
                {
                    "target_type": "net_zero",
                    "description": "Achieve net-zero Scope 1 and Scope 2 greenhouse gas emissions by 2050.",
                    "target_year": "2050",
                    "baseline_year": "FY20",
                    "reduction_pct_or_value": "42% interim by 2030; net-zero by 2050",
                    "scope_covered": "Scope 1 and Scope 2",
                    "evidence": [
                        {
                            "source_type": "paragraph",
                            "source_id": "acme_esg_2023_P_00001",
                            "page": 1,
                            "quote": "net-zero Scope 1 and Scope 2 greenhouse gas emissions by 2050",
                        }
                    ],
                }
            ],
            "climate_risks": [
                {
                    "risk_category": "physical_acute",
                    "title": "Extreme weather impact on coastal hubs",
                    "description": "Extreme weather events driven by climate change pose acute physical risks to coastal logistics hubs.",
                    "evidence": [
                        {
                            "source_type": "paragraph",
                            "source_id": "acme_esg_2023_P_00003",
                            "page": 3,
                            "quote": "Extreme weather events driven by climate change pose acute physical risks to our coastal logistics hubs",
                        }
                    ],
                }
            ],
            "governance_and_frameworks": [
                {
                    "category": "tcfd",
                    "title": "TCFD-aligned board oversight",
                    "description": "TCFD-aligned climate governance assigns board sustainability committee oversight and links executive incentives.",
                    "evidence": [
                        {
                            "source_type": "paragraph",
                            "source_id": "acme_esg_2023_P_00001",
                            "page": 1,
                            "quote": "TCFD-aligned climate governance framework assigns direct board sustainability committee oversight",
                        }
                    ],
                }
            ],
            "mitigation_actions": [
                {
                    "action_type": "electrification",
                    "title": "Solar microgrids and forklift electrification",
                    "description": "Deployed solar microgrids and electrified forty percent of yard forklift fleet in FY23.",
                    "quantified_impact": "40% yard forklift fleet electrified",
                    "evidence": [
                        {
                            "source_type": "paragraph",
                            "source_id": "acme_esg_2023_P_00003",
                            "page": 3,
                            "quote": "deployed solar microgrids and electrified forty percent of our yard forklift fleet in FY23",
                        }
                    ],
                }
            ],
            "executive_summary": {
                "overview": (
                    "Acme Industrials reduced Scope 1 emissions to 72,400 tCO2e and reached 84% renewable electricity "
                    "[acme_esg_2023_P001_T01, p.1], while targeting net-zero by 2050 [acme_esg_2023_P_00001, p.1]."
                ),
                "key_takeaways": [
                    {
                        "statement": "Scope 1 emissions fell from 95,000 to 72,400 tCO2e in FY23.",
                        "evidence": [
                            {
                                "source_type": "table",
                                "source_id": "acme_esg_2023_P001_T01",
                                "page": 1,
                                "quote": "Scope 1 Emissions (tCO2e) 95,000 72,400",
                            }
                        ],
                    }
                ],
                "notable_gaps_or_limitations": ["Scope 3 emissions are not quantified in the extracted disclosures."],
            },
        }
    )

    mock_client = _MockOpenAIClient([mock_json])
    progress_msgs: list[str] = []

    bundle = analyze_pdf_end_to_end(
        pdf_path=pdf_path,
        classifier=_StubStage1Classifier(),  # type: ignore[arg-type]
        llm_client=mock_client,  # type: ignore[arg-type]
        on_stage2_progress=progress_msgs.append,
    )

    s1 = bundle["stage1"]
    s2 = bundle["stage2"]
    assert s1["stage1_summary"]["positive_pages"] == [1, 3]
    assert len(s2["extracted_tables"]) == 1
    assert s2["evidence_verification"]["verified_claims"] == 7
    assert s2["evidence_verification"]["claim_verification_rate_pct"] == 100.0
    assert s2["token_savings"]["positive_pages_scanned_for_tables"] == 2
    assert s2["token_savings"]["stage1_climate_words"] == s1["stage1_summary"]["passed_words"]
    assert s2["token_savings"]["stage1_climate_words"] > 0
    assert s2["token_savings"]["stage2_hybrid_input_words"] == (
        s2["token_savings"]["stage1_climate_words"] + s2["token_savings"]["stage2_table_words"]
    )
    assert s2["token_savings"]["actual_llm_total_tokens"] == 930
    assert len(mock_client.calls) == 1
    assert progress_msgs

    out_dir = tmp_path / "stage2_out"
    json_path, md_path, tables_path = save_stage2_outputs(s2, out_dir)
    assert json_path.is_file()
    assert md_path.is_file()
    assert tables_path.is_file()
    md_text = md_path.read_text(encoding="utf-8")
    assert "72,400" in md_text
    assert "Two-Stage Efficiency & Token Reduction Report" in md_text


def test_stage2_skips_llm_gracefully_when_zero_climate_paragraphs(tmp_path: Path) -> None:
    pdf_path = _create_synthetic_stage2_pdf(tmp_path / "empty_climate.pdf")
    stage1_empty = {
        "document": {"document_id": "empty_climate", "filename": "empty_climate.pdf", "n_pages": 3},
        "stage1_summary": {
            "n_scored_paragraphs": 3,
            "n_climate_paragraphs": 0,
            "n_non_climate_paragraphs": 3,
            "positive_pages": [],
            "n_positive_pages": 0,
            "total_words": 150,
            "kept_words": 0,
            "word_reduction_pct": 100.0,
            "paragraph_reduction_pct": 100.0,
        },
        "climate_paragraphs": [],
    }
    mock_client = _MockOpenAIClient(["{}"])
    s2 = run_stage2_extraction(pdf_path=pdf_path, stage1_analysis=stage1_empty, client=mock_client)  # type: ignore[arg-type]
    assert len(mock_client.calls) == 0
    assert s2["llm"]["api_requests"] == 0
    assert s2["evidence_verification"]["total_claims"] == 0
    assert "No climate-related narrative paragraphs" in render_executive_summary_markdown(s2)


def test_stage2_multi_chunk_merge_and_synthesis(tmp_path: Path) -> None:
    pdf_path = _create_synthetic_stage2_pdf(tmp_path / "acme_chunked.pdf")
    stage1_two_pages = {
        "document": {"document_id": "acme_chunked", "filename": "acme_chunked.pdf", "n_pages": 3},
        "stage1_summary": {
            "n_scored_paragraphs": 3,
            "n_climate_paragraphs": 2,
            "n_non_climate_paragraphs": 1,
            "positive_pages": [1, 3],
            "n_positive_pages": 2,
            "total_words": 180,
            "kept_words": 120,
            "word_reduction_pct": 33.3,
            "paragraph_reduction_pct": 33.3,
        },
        "climate_paragraphs": [
            {
                "paragraph_id": "acme_chunked_P_00001",
                "page": 1,
                "n_words": 60,
                "prob_climate": 0.96,
                "text": "Acme commits to net-zero Scope 1 and Scope 2 greenhouse gas emissions by 2050.",
            },
            {
                "paragraph_id": "acme_chunked_P_00003",
                "page": 3,
                "n_words": 60,
                "prob_climate": 0.95,
                "text": "Extreme weather poses acute physical climate risks to coastal logistics hubs.",
            },
        ],
    }

    chunk1_resp = json.dumps(
        {
            "company_name": "Acme",
            "reporting_period": "FY23",
            "climate_targets": [
                {
                    "target_type": "net_zero",
                    "description": "Net-zero Scope 1 and 2 by 2050",
                    "target_year": "2050",
                    "evidence": [
                        {
                            "source_type": "paragraph",
                            "source_id": "acme_chunked_P_00001",
                            "page": 1,
                            "quote": "net-zero Scope 1 and Scope 2 greenhouse gas emissions by 2050",
                        }
                    ],
                }
            ],
            "executive_summary": {"overview": "Chunk 1 summary.", "key_takeaways": [], "notable_gaps_or_limitations": []},
        }
    )
    chunk2_resp = json.dumps(
        {
            "company_name": "Acme",
            "reporting_period": "FY23",
            "climate_risks": [
                {
                    "risk_category": "physical_acute",
                    "title": "Extreme weather risk",
                    "description": "Acute physical risk to coastal hubs.",
                    "evidence": [
                        {
                            "source_type": "paragraph",
                            "source_id": "acme_chunked_P_00003",
                            "page": 3,
                            "quote": "Extreme weather poses acute physical climate risks to coastal logistics hubs",
                        }
                    ],
                }
            ],
            "executive_summary": {"overview": "Chunk 2 summary.", "key_takeaways": [], "notable_gaps_or_limitations": []},
        }
    )
    synth_resp = json.dumps(
        {
            "overview": "Acme targets net-zero by 2050 [acme_chunked_P_00001, p.1] and flags physical coastal risks [acme_chunked_P_00003, p.3].",
            "key_takeaways": [
                {
                    "statement": "Net-zero target by 2050.",
                    "evidence": [
                        {
                            "source_type": "paragraph",
                            "source_id": "acme_chunked_P_00001",
                            "page": 1,
                            "quote": "net-zero Scope 1 and Scope 2 greenhouse gas emissions by 2050",
                        }
                    ],
                }
            ],
            "notable_gaps_or_limitations": ["Scope 3 not disclosed."],
        }
    )

    mock_client = _MockOpenAIClient([chunk1_resp, chunk2_resp, synth_resp])
    cfg = Stage2Config(llm=Stage2LLMConfig(max_context_words_per_chunk=70))
    s2 = run_stage2_extraction(
        pdf_path=pdf_path,
        stage1_analysis=stage1_two_pages,
        config=cfg,
        client=mock_client,  # type: ignore[arg-type]
        include_tables=False,
        sleep_fn=lambda _: None,
    )
    assert s2["llm"]["n_chunks"] == 2
    assert s2["llm"]["api_requests"] == 3  # 2 extraction chunks + 1 synthesis pass
    assert len(s2["structured_extraction"]["climate_targets"]) == 1
    assert len(s2["structured_extraction"]["climate_risks"]) == 1
    assert s2["evidence_verification"]["verified_claims"] == 3
    assert s2["evidence_verification"]["claim_verification_rate_pct"] == 100.0
