"""Compute PDF extraction quality diagnostics before paragraph segmentation.

Usage:
    python -m climatescope.processing.diagnostics
    python -m climatescope.processing.diagnostics --config configs/data.yaml
"""

from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path
from typing import Any

import fitz

from climatescope.utils import get_logger, load_config, resolve_path

logger = get_logger(__name__)

DIAGNOSTICS_COLUMNS = [
    "document_id",
    "filename",
    "company",
    "pages",
    "total_words",
    "avg_words_per_page",
    "median_words_per_page",
    "empty_pages",
    "empty_page_ratio",
    "avg_image_area_ratio",
    "multi_column_page_ratio",
    "needs_ocr_flag",
    "status",
    "flag_reason",
]


def _compute_image_area_ratio(page: fitz.Page) -> float:
    """Estimate fraction of page area covered by embedded images (clamped to [0, 1])."""
    page_rect = page.rect
    page_area = float(page_rect.width * page_rect.height)
    if page_area <= 0:
        return 0.0

    # Collect unique image bounding boxes clipped to the visible page rectangle.
    rects: list[fitz.Rect] = []
    for img_info in page.get_image_info(xrefs=False):
        bbox = img_info.get("bbox")
        if not bbox:
            continue
        clipped = fitz.Rect(bbox) & page_rect
        if clipped.width > 0 and clipped.height > 0:
            rects.append(clipped)

    if not rects:
        return 0.0

    # Sweep-line union area over x-intervals so overlapping images never exceed 1.0.
    xs = sorted({r.x0 for r in rects} | {r.x1 for r in rects})
    union_area = 0.0
    for idx in range(len(xs) - 1):
        x_left, x_right = xs[idx], xs[idx + 1]
        dx = x_right - x_left
        if dx <= 0:
            continue

        y_intervals = sorted(
            (r.y0, r.y1) for r in rects if r.x0 <= x_left and r.x1 >= x_right
        )
        if not y_intervals:
            continue

        cur_y0, cur_y1 = y_intervals[0]
        covered_y = 0.0
        for y0, y1 in y_intervals[1:]:
            if y0 <= cur_y1:
                cur_y1 = max(cur_y1, y1)
            else:
                covered_y += cur_y1 - cur_y0
                cur_y0, cur_y1 = y0, y1
        covered_y += cur_y1 - cur_y0
        union_area += dx * covered_y

    return min(1.0, max(0.0, union_area / page_area))


def _is_multi_column_page(
    page: fitz.Page,
    x_gap_ratio: float = 0.15,
    header_footer_margin_ratio: float = 0.08,
    min_block_words: int = 5,
) -> bool:
    """Detect multi-column layout via side-by-side text blocks with vertical overlap."""
    page_width = float(page.rect.width)
    page_height = float(page.rect.height)
    if page_width <= 0 or page_height <= 0:
        return False

    top_cut = page_height * header_footer_margin_ratio
    bottom_cut = page_height * (1.0 - header_footer_margin_ratio)

    text_blocks: list[tuple[float, float, float, float]] = []
    page_dict = page.get_text("dict")
    for block in page_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        x0, y0, x1, y1 = block["bbox"]
        if y1 < top_cut or y0 > bottom_cut:
            continue
        block_width = x1 - x0
        if block_width <= 0 or block_width > page_width * 0.65:
            continue

        # Count words inside this text block.
        words = 0
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                words += len(span.get("text", "").split())
        if words >= min_block_words:
            text_blocks.append((x0, y0, x1, y1))

    if len(text_blocks) < 2:
        return False

    min_center_gap = page_width * x_gap_ratio
    for i in range(len(text_blocks)):
        ax0, ay0, ax1, ay1 = text_blocks[i]
        a_center = 0.5 * (ax0 + ax1)
        for j in range(i + 1, len(text_blocks)):
            bx0, by0, bx1, by1 = text_blocks[j]
            # Must overlap vertically (side-by-side on the page).
            y_overlap = min(ay1, by1) - max(ay0, by0)
            if y_overlap <= 0:
                continue

            # Must not overlap horizontally (allow small 2pt tolerance).
            horizontally_disjoint = (ax1 <= bx0 + 2.0) or (bx1 <= ax0 + 2.0)
            if not horizontally_disjoint:
                continue

            b_center = 0.5 * (bx0 + bx1)
            if abs(a_center - b_center) >= min_center_gap:
                return True

    return False


def analyze_pdf(
    pdf_path: Path,
    document_id: str,
    company: str,
    empty_page_word_threshold: int = 20,
    min_avg_words_per_page: float = 80.0,
    multi_column_x_gap_ratio: float = 0.15,
    header_footer_margin_ratio: float = 0.08,
) -> dict[str, Any]:
    """Compute extraction quality metrics for a single PDF."""
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    word_counts: list[int] = []
    image_ratios: list[float] = []
    multi_column_pages = 0
    non_empty_pages = 0

    with fitz.open(pdf_path) as doc:
        n_pages = len(doc)
        for page in doc:
            words = page.get_text("words")
            n_words = len(words)
            word_counts.append(n_words)

            image_ratios.append(_compute_image_area_ratio(page))

            if n_words >= empty_page_word_threshold:
                non_empty_pages += 1
                if _is_multi_column_page(
                    page,
                    x_gap_ratio=multi_column_x_gap_ratio,
                    header_footer_margin_ratio=header_footer_margin_ratio,
                ):
                    multi_column_pages += 1

    total_words = sum(word_counts)
    avg_words = round(total_words / n_pages, 2) if n_pages > 0 else 0.0
    median_words = round(float(statistics.median(word_counts)), 2) if word_counts else 0.0
    empty_pages = sum(1 for c in word_counts if c < empty_page_word_threshold)
    empty_ratio = round(empty_pages / n_pages, 4) if n_pages > 0 else 0.0
    avg_img_ratio = round(sum(image_ratios) / n_pages, 4) if n_pages > 0 else 0.0
    mc_ratio = round(multi_column_pages / non_empty_pages, 4) if non_empty_pages > 0 else 0.0

    needs_ocr = avg_words < min_avg_words_per_page
    status = "flagged_low_text_or_ocr" if needs_ocr else "ok"
    flag_reason = (
        f"avg_words_per_page ({avg_words}) < {min_avg_words_per_page} (possible outlined text / OCR required)"
        if needs_ocr
        else ""
    )

    return {
        "document_id": document_id,
        "filename": pdf_path.name,
        "company": company,
        "pages": n_pages,
        "total_words": total_words,
        "avg_words_per_page": avg_words,
        "median_words_per_page": median_words,
        "empty_pages": empty_pages,
        "empty_page_ratio": empty_ratio,
        "avg_image_area_ratio": avg_img_ratio,
        "multi_column_page_ratio": mc_ratio,
        "needs_ocr_flag": needs_ocr,
        "status": status,
        "flag_reason": flag_reason,
    }


def write_diagnostics_markdown(
    rows: list[dict[str, Any]],
    sectors_by_doc: dict[str, str],
    output_md: Path,
    min_avg_words: float,
) -> Path:
    """Write a human-readable Markdown summary table derived directly from diagnostics rows."""
    sorted_rows = sorted(rows, key=lambda r: float(r["avg_words_per_page"]), reverse=True)
    total_pages = sum(int(r["pages"]) for r in rows)
    total_words = sum(int(r["total_words"]) for r in rows)
    flagged_count = sum(1 for r in rows if r["needs_ocr_flag"])

    lines = [
        "# PDF Extraction Quality Diagnostics Summary",
        "",
        "> Auto-generated by `python -m climatescope.processing.diagnostics` from `reports/diagnostics/pdf_diagnostics.csv`.",
        "",
        "## Corpus Overview",
        "",
        f"- **Registered Reports:** {len(rows)}",
        f"- **Total Pages:** {total_pages:,}",
        f"- **Total Extracted Words:** {total_words:,}",
        f"- **OCR / Low-Text Flag Threshold:** `< {min_avg_words}` avg words/page",
        f"- **Flagged Reports:** {flagged_count}",
        "",
        "## Per-Report Diagnostics",
        "",
        "| Company | Sector | Pages | Total Words | Avg Words/Page | Empty Pages (<20w) | Image Area | Multi-Column | Status |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]

    for row in sorted_rows:
        sector = sectors_by_doc.get(row["document_id"], "unassigned")
        lines.append(
            f"| {row['company']} | {sector} | {int(row['pages'])} | {int(row['total_words']):,} | "
            f"{float(row['avg_words_per_page']):.1f} | {float(row['empty_page_ratio']) * 100:.1f}% | "
            f"{float(row['avg_image_area_ratio']) * 100:.1f}% | "
            f"{float(row['multi_column_page_ratio']) * 100:.1f}% | `{row['status']}` |"
        )

    lines.append("")
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text("\n".join(lines), encoding="utf-8")
    return output_md


def run_diagnostics(data_config_path: str | Path = "configs/data.yaml") -> Path:
    """Run PDF diagnostics over all reports listed in metadata CSV and save report CSV + Markdown."""
    cfg = load_config(data_config_path)
    raw_dir = resolve_path(cfg["paths"]["raw_pdfs_dir"])
    metadata_csv = resolve_path(cfg["paths"]["metadata_csv"])
    diagnostics_dir = resolve_path(cfg["paths"]["diagnostics_dir"])
    output_csv = diagnostics_dir / "pdf_diagnostics.csv"
    output_md = diagnostics_dir / "pdf_diagnostics_summary.md"

    diag_cfg = cfg.get("diagnostics", {})
    ext_cfg = cfg.get("extraction", {})

    empty_thresh = int(diag_cfg.get("empty_page_word_threshold", 20))
    min_avg_words = float(diag_cfg.get("min_avg_words_per_page", 80.0))
    mc_gap_ratio = float(diag_cfg.get("multi_column_x_gap_ratio", 0.15))
    hf_margin = float(ext_cfg.get("header_footer_margin_ratio", 0.08))

    if not metadata_csv.is_file():
        raise FileNotFoundError(
            f"Metadata CSV not found at {metadata_csv}. Run Phase 1 register_reports first."
        )

    with metadata_csv.open("r", encoding="utf-8", newline="") as handle:
        reports = list(csv.DictReader(handle))

    sectors_by_doc = {r["document_id"]: r.get("sector", "unassigned") for r in reports}

    logger.info("Running PDF diagnostics on %d registered reports...", len(reports))
    rows: list[dict[str, Any]] = []
    for report in reports:
        pdf_path = raw_dir / report["filename"]
        logger.info("Analyzing %s (%s)...", report["filename"], report["company"])
        metrics = analyze_pdf(
            pdf_path=pdf_path,
            document_id=report["document_id"],
            company=report["company"],
            empty_page_word_threshold=empty_thresh,
            min_avg_words_per_page=min_avg_words,
            multi_column_x_gap_ratio=mc_gap_ratio,
            header_footer_margin_ratio=hf_margin,
        )
        rows.append(metrics)

    diagnostics_dir.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=DIAGNOSTICS_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    write_diagnostics_markdown(
        rows=rows,
        sectors_by_doc=sectors_by_doc,
        output_md=output_md,
        min_avg_words=min_avg_words,
    )

    flagged = [r for r in rows if r["needs_ocr_flag"]]
    logger.info(
        "Diagnostics saved -> %s and %s (%d total, %d flagged).",
        output_csv,
        output_md,
        len(rows),
        len(flagged),
    )
    return output_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute PDF extraction quality diagnostics.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/data.yaml",
        help="Path to data YAML config (default: configs/data.yaml).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_diagnostics(data_config_path=args.config)


if __name__ == "__main__":
    main()
