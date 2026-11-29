"""End-to-end Phase 3 corpus builder: extraction -> segmentation -> cleaning -> tagging -> dedup.

Outputs:
    - data/processed/paragraphs.parquet (with para_type column)
    - reports/diagnostics/paragraph_counts.csv
    - reports/diagnostics/spot_check.md

Usage:
    python -m climatescope.processing.build_corpus
    python -m climatescope.processing.build_corpus --config configs/data.yaml --spot-check-n 20
"""

from __future__ import annotations

import argparse
import csv
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

from climatescope.processing.cleaner import (
    CleaningConfig,
    classify_para_type,
    classify_paragraph_quality,
    deduplicate_records,
)
from climatescope.processing.paragraph_splitter import (
    blocks_to_paragraphs,
    build_corpus_vocabulary,
)
from climatescope.processing.pdf_extractor import ExtractedBlock, extract_pdf_blocks
from climatescope.utils import get_logger, load_config, resolve_path, set_seed

logger = get_logger(__name__)

PARQUET_COLUMNS = [
    "document_id",
    "company",
    "sector",
    "report_year",
    "report_type",
    "page",
    "paragraph_id",
    "para_type",
    "text",
    "n_words",
]

PARA_TYPES = ("body", "index", "footnote", "disclaimer", "quote")

COUNTS_COLUMNS = [
    "document_id",
    "company",
    "sector",
    "pages",
    "raw_blocks",
    "removed_hf_blocks",
    "candidate_paragraphs",
    "dropped_too_short",
    "dropped_too_long",
    "dropped_table_or_numeric_noise",
    "dropped_toc_or_dot_leaders",
    "dropped_all_caps_heading",
    "dropped_non_english",
    "exact_dups_removed",
    "near_dups_removed",
    "final_paragraphs",
    "n_body",
    "n_index",
    "n_footnote",
    "n_disclaimer",
    "n_quote",
    "mean_words",
    "median_words",
]


def _load_flagged_document_ids(diagnostics_csv: Path) -> set[str]:
    """Read document IDs flagged for OCR/low text from Phase 2 diagnostics, if present."""
    if not diagnostics_csv.is_file():
        return set()
    flagged: set[str] = set()
    with diagnostics_csv.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if str(row.get("needs_ocr_flag", "")).strip().lower() == "true":
                flagged.add(row["document_id"])
    return flagged


def write_spot_check_markdown(
    df: pd.DataFrame,
    output_md: Path,
    samples_per_company: int = 20,
    seed: int = 42,
) -> Path:
    """Sample random paragraphs per company for manual Phase 3 visual quality auditing."""
    rng = random.Random(seed)
    type_counts = df["para_type"].value_counts().to_dict()
    type_summary = ", ".join(f"`{t}`: {type_counts.get(t, 0):,}" for t in PARA_TYPES)

    lines = [
        "# Phase 3 Extraction Spot Check",
        "",
        f"> Randomly sampled up to **{samples_per_company} paragraphs per company** (`seed={seed}`) "
        "from `data/processed/paragraphs.parquet` for manual extraction quality verification.",
        "",
        f"- **Total clean paragraphs in corpus:** {len(df):,}",
        f"- **Companies covered:** {df['company'].nunique()}",
        f"- **Paragraph types (`para_type`):** {type_summary}",
        "",
    ]

    for company in sorted(df["company"].unique()):
        comp_df = df[df["company"] == company]
        n_total = len(comp_df)
        n_body = int((comp_df["para_type"] == "body").sum())
        n_sample = min(samples_per_company, n_total)
        indices = sorted(rng.sample(range(n_total), n_sample))
        sampled = comp_df.iloc[indices]

        doc_id = sampled.iloc[0]["document_id"]
        sector = sampled.iloc[0]["sector"]
        lines.extend(
            [
                f"## {company} (`{doc_id}` | {sector} | {n_total} total, {n_body} body | showing {n_sample})",
                "",
            ]
        )

        for rank, (_, row) in enumerate(sampled.iterrows(), start=1):
            lines.append(
                f"**{rank}. `{row['paragraph_id']}` (p. {int(row['page'])}, "
                f"{int(row['n_words'])} words, `{row['para_type']}`)**"
            )
            lines.append(f"> {row['text']}")
            lines.append("")

    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text("\n".join(lines), encoding="utf-8")
    return output_md


def build_corpus(
    data_config_path: str | Path = "configs/data.yaml",
    spot_check_n: int = 20,
) -> Path:
    """Run extraction, segmentation, cleaning, para_type tagging, dedup, and reporting."""
    cfg = load_config(data_config_path)
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    raw_dir = resolve_path(cfg["paths"]["raw_pdfs_dir"])
    metadata_csv = resolve_path(cfg["paths"]["metadata_csv"])
    output_parquet = resolve_path(cfg["paths"]["processed_parquet"])
    diagnostics_dir = resolve_path(cfg["paths"]["diagnostics_dir"])
    diagnostics_csv = diagnostics_dir / "pdf_diagnostics.csv"
    counts_csv = diagnostics_dir / "paragraph_counts.csv"
    spot_check_md = diagnostics_dir / "spot_check.md"

    ext_cfg = cfg.get("extraction", {})
    hf_margin = float(ext_cfg.get("header_footer_margin_ratio", 0.08))
    min_hf_ratio = float(ext_cfg.get("min_header_footer_page_ratio", 0.30))
    fix_hyphens = bool(ext_cfg.get("fix_hyphenation", True))
    cleaning_cfg = CleaningConfig.from_dict(cfg)

    if not metadata_csv.is_file():
        raise FileNotFoundError(
            f"Metadata CSV not found at {metadata_csv}. Run Phase 1 register_reports first."
        )

    flagged_docs = _load_flagged_document_ids(diagnostics_csv)
    with metadata_csv.open("r", encoding="utf-8", newline="") as handle:
        reports = list(csv.DictReader(handle))

    # Pass 1: Extract ordered, heading-separated blocks for all non-flagged reports.
    logger.info("Pass 1/2: Extracting layout-aware blocks from %d reports...", len(reports))
    active_reports: list[dict[str, str]] = []
    extracted_docs: list[list[list[ExtractedBlock]]] = []
    ext_stats_by_doc: dict[str, dict[str, int]] = {}

    for report in reports:
        doc_id = report["document_id"]
        if doc_id in flagged_docs:
            logger.warning("Skipping flagged OCR/low-text report: %s", doc_id)
            continue

        pdf_path = raw_dir / report["filename"]
        logger.info("Extracting %s (%s)...", report["filename"], report["company"])
        ordered_pages, ext_stats = extract_pdf_blocks(
            pdf_path=pdf_path,
            header_footer_margin_ratio=hf_margin,
            min_header_footer_page_ratio=min_hf_ratio,
        )
        active_reports.append(report)
        extracted_docs.append(ordered_pages)
        ext_stats_by_doc[doc_id] = ext_stats

    # Build corpus-grounded vocabulary for accurate dehyphenation.
    corpus_vocab = build_corpus_vocabulary(extracted_docs)
    logger.info("Built corpus dehyphenation vocabulary (%d unique tokens).", len(corpus_vocab))

    # Pass 2: Cross-column/page merge, dehyphenate, filter, and tag para_type.
    logger.info("Pass 2/2: Merging, normalizing, filtering, and tagging paragraphs...")
    pre_dedup_records: list[dict[str, Any]] = []
    per_doc_stats: dict[str, dict[str, Any]] = {}

    for report, ordered_pages in zip(active_reports, extracted_docs):
        doc_id = report["document_id"]
        ext_stats = ext_stats_by_doc[doc_id]
        candidates = blocks_to_paragraphs(
            ordered_pages=ordered_pages,
            fix_hyphenation=fix_hyphens,
            max_words=cleaning_cfg.max_words,
            corpus_vocab=corpus_vocab,
        )

        drop_reasons: Counter[str] = Counter()
        for cand in candidates:
            reason = classify_paragraph_quality(cand.text, cleaning_cfg)
            if reason is not None:
                drop_reasons[reason] += 1
                continue
            pre_dedup_records.append(
                {
                    "document_id": doc_id,
                    "company": report["company"],
                    "sector": report["sector"],
                    "report_year": int(report["report_year"]),
                    "report_type": report["report_type"],
                    "page": cand.page,
                    "para_type": classify_para_type(cand.text),
                    "text": cand.text,
                    "n_words": cand.n_words,
                }
            )

        per_doc_stats[doc_id] = {
            "document_id": doc_id,
            "company": report["company"],
            "sector": report["sector"],
            "pages": int(report["pages"]),
            "raw_blocks": ext_stats["raw_blocks"],
            "removed_hf_blocks": ext_stats["removed_hf_blocks"],
            "candidate_paragraphs": len(candidates),
            "dropped_too_short": drop_reasons["too_short"],
            "dropped_too_long": drop_reasons["too_long"],
            "dropped_table_or_numeric_noise": drop_reasons["table_or_numeric_noise"],
            "dropped_toc_or_dot_leaders": drop_reasons["toc_or_dot_leaders"],
            "dropped_all_caps_heading": drop_reasons["all_caps_heading"],
            "dropped_non_english": drop_reasons["non_english"],
        }

    logger.info(
        "Pre-dedup clean paragraphs: %d. Running exact + MinHash near-dedup (Jaccard >= %.2f)...",
        len(pre_dedup_records),
        cleaning_cfg.near_duplicate_jaccard,
    )
    deduped_records, dedup_stats = deduplicate_records(
        records=pre_dedup_records,
        exact=cleaning_cfg.exact_dedup,
        near_threshold=cleaning_cfg.near_duplicate_jaccard,
        num_perm=cleaning_cfg.minhash_num_perm,
    )

    # Assign sequential, traceable paragraph IDs per document.
    doc_counters: Counter[str] = Counter()
    doc_word_lengths: dict[str, list[int]] = defaultdict(list)
    doc_type_counts: dict[str, Counter[str]] = defaultdict(Counter)
    final_rows: list[dict[str, Any]] = []
    for rec in deduped_records:
        doc_id = rec["document_id"]
        doc_counters[doc_id] += 1
        paragraph_id = f"{doc_id}_P_{doc_counters[doc_id]:05d}"
        doc_word_lengths[doc_id].append(int(rec["n_words"]))
        doc_type_counts[doc_id][rec["para_type"]] += 1
        final_rows.append(
            {
                "document_id": doc_id,
                "company": rec["company"],
                "sector": rec["sector"],
                "report_year": rec["report_year"],
                "report_type": rec["report_type"],
                "page": int(rec["page"]),
                "paragraph_id": paragraph_id,
                "para_type": rec["para_type"],
                "text": rec["text"],
                "n_words": int(rec["n_words"]),
            }
        )

    df = pd.DataFrame(final_rows, columns=PARQUET_COLUMNS)
    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_parquet, index=False)

    # Write per-company paragraph funnel and para_type breakdown CSV.
    counts_rows: list[dict[str, Any]] = []
    for doc_id, stats in per_doc_stats.items():
        lengths = doc_word_lengths.get(doc_id, [])
        tcounts = doc_type_counts.get(doc_id, Counter())
        counts_rows.append(
            {
                **stats,
                "exact_dups_removed": dedup_stats["exact_dropped_by_doc"][doc_id],
                "near_dups_removed": dedup_stats["near_dropped_by_doc"][doc_id],
                "final_paragraphs": len(lengths),
                "n_body": tcounts["body"],
                "n_index": tcounts["index"],
                "n_footnote": tcounts["footnote"],
                "n_disclaimer": tcounts["disclaimer"],
                "n_quote": tcounts["quote"],
                "mean_words": round(sum(lengths) / len(lengths), 1) if lengths else 0.0,
                "median_words": round(float(statistics.median(lengths)), 1) if lengths else 0.0,
            }
        )

    diagnostics_dir.mkdir(parents=True, exist_ok=True)
    with counts_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COUNTS_COLUMNS)
        writer.writeheader()
        writer.writerows(counts_rows)

    write_spot_check_markdown(
        df=df,
        output_md=spot_check_md,
        samples_per_company=spot_check_n,
        seed=seed,
    )

    summary = dedup_stats["summary"]
    logger.info(
        "Corpus built -> %s (%d final paragraphs | body=%d, index=%d, footnote=%d, disclaimer=%d, quote=%d | "
        "exact_dups: %d within, %d cross | near_dups: %d within, %d cross)",
        output_parquet,
        len(df),
        int((df["para_type"] == "body").sum()),
        int((df["para_type"] == "index").sum()),
        int((df["para_type"] == "footnote").sum()),
        int((df["para_type"] == "disclaimer").sum()),
        int((df["para_type"] == "quote").sum()),
        summary["exact_within_company"],
        summary["exact_cross_company"],
        summary["near_within_company"],
        summary["near_cross_company"],
    )
    logger.info("Diagnostics written -> %s and %s", counts_csv, spot_check_md)
    return output_parquet


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build cleaned paragraph dataset from registered PDFs.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/data.yaml",
        help="Path to data YAML config (default: configs/data.yaml).",
    )
    parser.add_argument(
        "--spot-check-n",
        type=int,
        default=20,
        help="Number of random paragraphs per company for spot_check.md (default: 20).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_corpus(data_config_path=args.config, spot_check_n=args.spot_check_n)


if __name__ == "__main__":
    main()
