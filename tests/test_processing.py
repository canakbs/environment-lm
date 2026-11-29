"""Unit tests for Phase 3 PDF extraction, segmentation, cleaning, tagging, and dedup."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import fitz

from climatescope.processing.cleaner import (
    CleaningConfig,
    classify_para_type,
    classify_paragraph_quality,
    deduplicate_records,
)
from climatescope.processing.paragraph_splitter import (
    fix_line_break_hyphenation,
    merge_across_pages,
    merge_broken_blocks,
    normalize_whitespace_and_unicode,
    split_long_paragraph,
    strip_embedded_footnote_markers,
)
from climatescope.processing.pdf_extractor import (
    ExtractedBlock,
    _block_dict_to_extracted,
    extract_pdf_blocks,
    sort_blocks_reading_order,
)


def test_header_footer_removal_across_pages(tmp_path: Path) -> None:
    pdf_path = tmp_path / "hf.pdf"
    doc = fitz.open()
    for page_num in range(1, 6):
        page = doc.new_page(width=612, height=792)
        page.insert_text((72, 30), f"ACME Sustainability Report 2025 | Page {page_num}", fontsize=9)
        page.insert_textbox(
            fitz.Rect(72, 120, 540, 300),
            f"Body paragraph on page {page_num} describing our greenhouse gas reduction pathway and annual emissions inventory across operations.",
            fontsize=11,
        )
        page.insert_text((300, 765), str(page_num), fontsize=9)
    doc.save(pdf_path)
    doc.close()

    ordered_pages, stats = extract_pdf_blocks(
        pdf_path,
        header_footer_margin_ratio=0.08,
        min_header_footer_page_ratio=0.30,
    )
    assert stats["removed_hf_blocks"] == 10
    all_texts = [b.text for page in ordered_pages for b in page]
    assert len(all_texts) == 5
    assert all("ACME Sustainability Report" not in t for t in all_texts)
    assert all("Body paragraph on page" in t for t in all_texts)


def test_bold_heading_separated_from_body_block() -> None:
    # Mirrors Bayer/Phillips layout where a bold heading sits directly above body lines in one block.
    synthetic_block = {
        "type": 0,
        "bbox": (50.0, 100.0, 280.0, 180.0),
        "lines": [
            {
                "bbox": (50.0, 100.0, 180.0, 112.0),
                "spans": [{"text": "Product accessibility", "size": 8.0, "flags": 20, "font": "Helvetica-Bold", "bbox": (50.0, 100.0, 180.0, 112.0)}],
            },
            {
                "bbox": (50.0, 115.0, 280.0, 128.0),
                "spans": [{"text": "In 2025, our products reached patients in 121 countries.", "size": 9.0, "flags": 4, "font": "Helvetica-Light", "bbox": (50.0, 115.0, 280.0, 128.0)}],
            },
            {
                "bbox": (50.0, 130.0, 280.0, 143.0),
                "spans": [{"text": "This expansion reflects long-term commitments.", "size": 9.0, "flags": 4, "font": "Helvetica-Light", "bbox": (50.0, 130.0, 280.0, 143.0)}],
            },
        ],
    }
    blocks = _block_dict_to_extracted(synthetic_block, page_num=10)
    assert len(blocks) == 2
    assert blocks[0].text == "Product accessibility"
    assert blocks[0].is_bold is True
    assert blocks[1].text.startswith("In 2025, our products")
    assert blocks[1].is_bold is False


def test_superscript_footnote_span_stripped_while_preserving_co2() -> None:
    synthetic_block = {
        "type": 0,
        "bbox": (50.0, 100.0, 400.0, 130.0),
        "lines": [
            {
                "bbox": (50.0, 100.0, 400.0, 114.0),
                "spans": [
                    {"text": "We reduced CO", "size": 10.0, "flags": 4, "font": "Arial", "bbox": (50.0, 100.0, 130.0, 114.0)},
                    {"text": "2", "size": 6.0, "flags": 4, "font": "Arial", "bbox": (130.0, 107.0, 135.0, 115.0)},  # subscript CO2 -> keep!
                    {"text": " emissions for a year.", "size": 10.0, "flags": 4, "font": "Arial", "bbox": (136.0, 100.0, 260.0, 114.0)},
                    {"text": " 68", "size": 5.8, "flags": 5, "font": "Arial", "bbox": (261.0, 100.5, 272.0, 107.5)},  # superscript -> strip!
                ],
            }
        ],
    }
    blocks = _block_dict_to_extracted(synthetic_block, page_num=19)
    assert len(blocks) == 1
    assert blocks[0].text == "We reduced CO2 emissions for a year."


def test_multi_column_reading_order_with_full_width_banners() -> None:
    blocks = [
        ExtractedBlock(1, (50, 60, 560, 90), "FULL_WIDTH_TITLE", 16.0, 1),
        ExtractedBlock(1, (320, 120, 560, 220), "RIGHT_TOP", 10.0, 4),
        ExtractedBlock(1, (50, 260, 280, 360), "LEFT_BOTTOM", 10.0, 4),
        ExtractedBlock(1, (50, 120, 280, 220), "LEFT_TOP", 10.0, 4),
        ExtractedBlock(1, (320, 260, 560, 360), "RIGHT_BOTTOM", 10.0, 4),
        ExtractedBlock(1, (50, 420, 560, 460), "FULL_WIDTH_FOOTER_NOTE", 9.0, 2),
    ]
    ordered = sort_blocks_reading_order(blocks, page_width=612.0)
    assert [b.text for b in ordered] == [
        "FULL_WIDTH_TITLE",
        "LEFT_TOP",
        "LEFT_BOTTOM",
        "RIGHT_TOP",
        "RIGHT_BOTTOM",
        "FULL_WIDTH_FOOTER_NOTE",
    ]


def test_hyphenation_repair_preserves_all_compounds() -> None:
    vocab = Counter(
        {
            "decarbonization": 50,
            "emissions": 200,
            "responsibility": 80,
            "operations": 120,
            "risk": 90,
            "based": 70,
            "supplier": 60,
            "specific": 50,
            "gas": 100,
            "fired": 10,
            "diet": 15,
            "related": 80,
            "next": 40,
            "generation": 45,
            "owner": 20,
        }
    )
    raw = (
        "Our decarboni-\nzation and re-\nsponsibility plan covers over-the-\ncounter, "
        "risk-\nbased, next-\ngeneration, diet-\nrelated, supplier-\nspecific, "
        "gas-\nfired, year-on-\nyear, and co-\nowner emis-\nsions across opera-\ntions."
    )
    cleaned = normalize_whitespace_and_unicode(raw, fix_hyphenation=True, corpus_vocab=vocab)
    assert "decarbonization" in cleaned
    assert "responsibility" in cleaned
    assert "emissions" in cleaned
    assert "operations" in cleaned
    for compound in (
        "over-the-counter",
        "risk-based",
        "next-generation",
        "diet-related",
        "supplier-specific",
        "gas-fired",
        "year-on-year",
        "co-owner",
    ):
        assert compound in cleaned, f"Expected compound '{compound}' in: {cleaned}"


def test_embedded_footnote_cleanup_and_protections() -> None:
    raw = (
        "We cut water withdrawal4 by 20% and reduced CO2 emissions by 50% off the road for a year. 68 "
        "We also gained 20% of market share.2,3,4 Scope1 and COVID19 impacts remain tracked."
    )
    cleaned = strip_embedded_footnote_markers(raw)
    assert "water withdrawal by 20%" in cleaned
    assert "for a year. We also" in cleaned
    assert "market share. Scope1" in cleaned
    assert "CO2" in cleaned
    assert "50%" in cleaned
    assert "COVID19" in cleaned


def test_merge_broken_blocks_within_column_cross_column_and_cross_page() -> None:
    # Same-page column-1 -> column-2 break + page 1 -> page 2 break
    p1_col1 = ExtractedBlock(1, (50, 620, 280, 700), "We aim to save up to 2 million gallons of", 10.0, 3)
    p1_col2 = ExtractedBlock(1, (320, 100, 560, 160), "water annually at our Moffett Park facility.", 10.0, 2)
    p1_tail = ExtractedBlock(1, (320, 650, 560, 700), "We also monitor climate risks across our", 10.0, 2)
    p2_head = ExtractedBlock(2, (50, 100, 280, 150), "global supply chain and logistics partners.", 10.0, 2)
    p2_next = ExtractedBlock(2, (50, 170, 280, 210), "This new paragraph starts cleanly.", 10.0, 2)

    same_page = merge_broken_blocks([p1_col1, p1_col2])
    assert len(same_page) == 1
    assert "gallons of\nwater annually" in same_page[0].text

    cross_page = merge_across_pages([[p1_col1, p1_col2, p1_tail], [p2_head, p2_next]])
    assert len(cross_page) == 3
    assert cross_page[1].page == 1
    assert "across our\nglobal supply chain" in cross_page[1].text
    assert cross_page[2].text == "This new paragraph starts cleanly."


def test_split_long_paragraph_at_sentences() -> None:
    sent = "We monitor Scope 1 and Scope 2 greenhouse gas emissions across every operating facility annually. "
    long_text = (sent * 25).strip()
    chunks = split_long_paragraph(long_text, max_words=250)
    assert len(chunks) == 2
    assert all(len(c.split()) <= 250 for c in chunks)


def test_quality_filters() -> None:
    cfg = CleaningConfig(min_words=10, max_words=60)

    good = (
        "In 2024, we reduced our Scope 1 and Scope 2 greenhouse gas emissions by "
        "eighteen percent compared with our 2019 baseline across all manufacturing sites."
    )
    assert classify_paragraph_quality(good, cfg) is None
    assert classify_paragraph_quality("Too short sentence.", cfg) == "too_short"
    assert (
        classify_paragraph_quality("Overview of Sustainability ............... 12 ............... 14 " * 2, cfg)
        == "toc_or_dot_leaders"
    )
    assert (
        classify_paragraph_quality(
            "About This Report 1 CEO Message 2 Highlights 3 About Us 4 Material Issues 11 Physical Risk 12 Goals 14",
            cfg,
        )
        == "toc_or_dot_leaders"
    )
    assert (
        classify_paragraph_quality(
            "T R I P L E F L A G 2022 S U S T A I N A B I L I T Y R E P O R T 2",
            cfg,
        )
        == "all_caps_heading"
    )
    assert (
        classify_paragraph_quality(
            "Scope 1 12,450 11,200 10,800 9,500 8,400 7,900 2019 2020 2021 2022 2023 2024",
            cfg,
        )
        == "table_or_numeric_noise"
    )
    assert (
        classify_paragraph_quality(
            "Diese Nachhaltigkeitsbericht beschreibt unsere Umweltziele und Massnahmen fuer alle Standorte im Jahr zweitausendvierundzwanzig.",
            cfg,
        )
        == "non_english"
    )


def test_classify_para_type() -> None:
    assert (
        classify_para_type(
            "Compared to 2022, our total Scope 3 emissions increased by 8% due to data center construction."
        )
        == "body"
    )
    assert (
        classify_para_type(
            "Percentage of proved reserves in indigenous land Quantitative EM-EP-210a.2 See section."
        )
        == "index"
    )
    assert (
        classify_para_type(
            "201-2 Financial implications and other risks and opportunities due to climate change."
        )
        == "index"
    )
    assert (
        classify_para_type(
            "1 Target is for net equity Scope 1 and 2 greenhouse gas emissions relative to 2016-2020."
        )
        == "footnote"
    )
    assert (
        classify_para_type(
            "[A] In line with industry standards, we distinguish three contract modes. [B] Severe incident..."
        )
        == "footnote"
    )
    assert (
        classify_para_type(
            "In addition, historical, current, and forward-looking sustainability-related statements are based on assumptions."
        )
        == "disclaimer"
    )
    assert (
        classify_para_type(
            "“It’s truly inspiring to see our Singapore team actively sharing their Good Energy,” said Mark Hughes."
        )
        == "quote"
    )
    assert (
        classify_para_type(
            "What has been your role to date? I excel at bridging gaps and I recognise unique challenges and I understand operations."
        )
        == "quote"
    )


def test_exact_and_near_deduplication() -> None:
    base_text = (
        "Our climate transition strategy focuses on reducing Scope 1 and Scope 2 greenhouse gas "
        "emissions by fifty percent before 2030 through renewable electricity procurement, energy "
        "efficiency upgrades, fleet electrification, and low carbon heat investments across our "
        "global manufacturing and logistics sites while tracking annual progress against science "
        "based targets and TCFD guidance."
    )
    near_dup_text = (
        "Our climate transition strategy focuses on reducing Scope 1 and Scope 2 greenhouse gas "
        "emissions by fifty percent before 2030 through renewable electricity procurement, energy "
        "efficiency upgrades, fleet electrification, and low carbon heat investments across our "
        "global manufacturing and logistics sites while tracking annual progress against science "
        "based targets and TCFD frameworks."
    )
    distinct_text = (
        "Employee safety training programs reached ninety eight percent participation across all "
        "regional subsidiaries during the reporting period, supporting zero harm workplace goals "
        "and community engagement initiatives."
    )

    records = [
        {"document_id": "co_a_2023", "company": "CoA", "text": base_text},
        {"document_id": "co_a_2023", "company": "CoA", "text": base_text.upper()},
        {"document_id": "co_b_2024", "company": "CoB", "text": near_dup_text},
        {"document_id": "co_b_2024", "company": "CoB", "text": distinct_text},
    ]

    kept, stats = deduplicate_records(records, exact=True, near_threshold=0.90, num_perm=128)
    assert len(kept) == 2
    assert kept[0]["text"] == base_text
    assert kept[1]["text"] == distinct_text
    assert stats["summary"]["exact_within_company"] == 1
    assert stats["summary"]["near_cross_company"] == 1
