"""Phase 12 selective Markdown table extraction on Stage-1 climate-positive pages.

Implements Option 2 Hybrid Architecture:
- Stage 1 trains and predicts strictly on clean narrative paragraphs (`para_type == "body"`).
- Stage 2 selectively extracts Markdown tables ONLY from pages that Stage 1 flagged as
  climate-positive (`stage1_summary["positive_pages"]`), preserving tabular Scope 1/2/3
  emissions inventories, interim/net-zero target tables, and renewable energy metrics
  without polling non-climate pages or polluting Stage 1.

Backends:
- Primary: PyMuPDF `page.find_tables()` (fast, handles ruled ESG tables cleanly).
- Optional fallback (`backend="auto"` or `"pdfplumber"`): `pdfplumber` table extraction
  when PyMuPDF detects no tables on a positive page.
"""

from __future__ import annotations

import re
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import fitz

from climatescope.utils import get_logger

logger = get_logger(__name__)

_CLIMATE_TABLE_SIGNAL_RE = re.compile(
    r"\b("
    r"scope\s*[123]|ghg|greenhouse|co2e?|tco2e?|tcoe|mtco2e?|ktco2e?|emissions?|"
    r"net[- ]?zero|carbon|methane|ch4|decarboni[sz]\w*|renewable|electri\w*|"
    r"tcfd|issb|sbti|paris\s+agreement|climate|energy\s+intensity|offsets?|ccs|ccus|"
    r"solar|wind|hydrogen|fossil|fuel|gigajoules?|mwh|gwh|twh"
    r")\b",
    re.IGNORECASE,
)
_DOTTED_LEADER_RE = re.compile(r"\.{4,}")
_MULTI_SPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class TableExtractionConfig:
    """Filtering and formatting parameters for selective PDF table extraction."""

    backend: str = "auto"  # "auto" | "pymupdf" | "pdfplumber"
    min_rows: int = 2
    min_cols: int = 2
    min_non_empty_cells: int = 4
    min_fill_ratio: float = 0.25
    min_alnum_chars: int = 25
    max_cell_chars: int = 240
    max_avg_cell_words: float = 35.0
    max_rows_per_table: int = 40
    max_tables_per_page: int = 4
    max_tables_total: int = 20
    max_chars_per_table: int = 4500
    min_climate_signal_hits: int = 1

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> TableExtractionConfig:
        tcfg = cfg.get("table_extraction", cfg)
        backend = str(tcfg.get("backend", "auto")).strip().lower()
        if backend not in ("auto", "pymupdf", "pdfplumber"):
            raise ValueError(f"Unsupported table extraction backend: {backend!r}")
        return cls(
            backend=backend,
            min_rows=int(tcfg.get("min_rows", 2)),
            min_cols=int(tcfg.get("min_cols", 2)),
            min_non_empty_cells=int(tcfg.get("min_non_empty_cells", 4)),
            min_fill_ratio=float(tcfg.get("min_fill_ratio", 0.25)),
            min_alnum_chars=int(tcfg.get("min_alnum_chars", 25)),
            max_cell_chars=int(tcfg.get("max_cell_chars", 240)),
            max_avg_cell_words=float(tcfg.get("max_avg_cell_words", 35.0)),
            max_rows_per_table=int(tcfg.get("max_rows_per_table", 40)),
            max_tables_per_page=int(tcfg.get("max_tables_per_page", 4)),
            max_tables_total=int(tcfg.get("max_tables_total", 20)),
            max_chars_per_table=int(tcfg.get("max_chars_per_table", 4500)),
            min_climate_signal_hits=int(tcfg.get("min_climate_signal_hits", 1)),
        )


@dataclass(frozen=True)
class ExtractedTable:
    """Single cleaned, traceable Markdown table extracted from a climate-positive page."""

    table_id: str
    document_id: str
    page: int  # 1-indexed
    table_index_on_page: int  # 1-indexed
    n_rows: int
    n_cols: int
    n_words: int
    fill_ratio: float
    backend: str
    climate_signal_hits: int
    headers: list[str]
    markdown: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sanitize_doc_id(pdf_path: Path) -> str:
    stem = re.sub(r"[^a-zA-Z0-9]+", "_", pdf_path.stem.strip().lower()).strip("_")
    return stem or "document"


def _clean_cell(value: Any, max_chars: int) -> str:
    """Normalize whitespace, line breaks, and Markdown pipe delimiters in a table cell."""
    if value is None:
        return ""
    text = str(value).replace("\r", " ").replace("\n", " ").replace("\t", " ")
    text = text.replace("<br>", " ").replace("<br/>", " ")
    text = _MULTI_SPACE_RE.sub(" ", text).strip()
    text = text.replace("|", "\\|")
    if len(text) > max_chars:
        text = text[: max(1, max_chars - 1)].rstrip() + "…"
    return text


def clean_table_matrix(
    raw_rows: list[list[Any]],
    config: TableExtractionConfig,
) -> list[list[str]]:
    """Normalize a raw 2D cell grid by stripping empty rows/columns and padding rows."""
    if not raw_rows:
        return []

    max_cols = max((len(row) for row in raw_rows if row is not None), default=0)
    if max_cols == 0:
        return []

    normalized: list[list[str]] = []
    for row in raw_rows:
        if row is None:
            continue
        cleaned_row = [_clean_cell(cell, config.max_cell_chars) for cell in row]
        if len(cleaned_row) < max_cols:
            cleaned_row.extend([""] * (max_cols - len(cleaned_row)))
        # Drop completely empty rows
        if any(cell != "" for cell in cleaned_row):
            # Drop exact consecutive duplicate rows (common PDF border artifact)
            if not normalized or cleaned_row != normalized[-1]:
                normalized.append(cleaned_row)

    if not normalized:
        return []

    # Drop completely empty columns
    keep_col_indices = [
        col_idx
        for col_idx in range(max_cols)
        if any(row[col_idx] != "" for row in normalized)
    ]
    if not keep_col_indices:
        return []

    compact = [[row[c] for c in keep_col_indices] for row in normalized]
    if len(compact) > config.max_rows_per_table:
        compact = compact[: config.max_rows_per_table]
    return compact


def count_climate_signal_hits(matrix: list[list[str]]) -> int:
    """Count distinct climate/emissions/target keyword matches inside a cleaned table."""
    joined = " ".join(cell for row in matrix for cell in row if cell)
    return len(_CLIMATE_TABLE_SIGNAL_RE.findall(joined))


def validate_table_matrix(
    matrix: list[list[str]],
    config: TableExtractionConfig,
) -> tuple[bool, str | None, dict[str, Any]]:
    """Filter out empty, sparse, decorative, or multi-column prose pseudo-tables."""
    n_rows = len(matrix)
    n_cols = len(matrix[0]) if matrix else 0
    if n_rows < config.min_rows or n_cols < config.min_cols:
        return False, "too_small", {"n_rows": n_rows, "n_cols": n_cols}

    total_cells = n_rows * n_cols
    non_empty = [cell for row in matrix for cell in row if cell]
    n_non_empty = len(non_empty)
    fill_ratio = n_non_empty / max(1, total_cells)

    if n_non_empty < config.min_non_empty_cells:
        return False, "too_few_cells", {"n_non_empty": n_non_empty}
    if fill_ratio < config.min_fill_ratio:
        return False, "too_sparse", {"fill_ratio": round(fill_ratio, 3)}

    joined = " ".join(non_empty)
    alnum_chars = sum(1 for ch in joined if ch.isalnum())
    if alnum_chars < config.min_alnum_chars:
        return False, "low_alnum_content", {"alnum_chars": alnum_chars}

    word_counts = [len(cell.split()) for cell in non_empty]
    avg_cell_words = sum(word_counts) / max(1, len(word_counts))
    if avg_cell_words > config.max_avg_cell_words:
        return False, "prose_layout_box", {"avg_cell_words": round(avg_cell_words, 2)}

    # Reject table-of-contents / dotted-leader grids
    dotted_cells = sum(1 for cell in non_empty if _DOTTED_LEADER_RE.search(cell))
    if dotted_cells / max(1, n_non_empty) >= 0.50:
        return False, "toc_dotted_leaders", {"dotted_cells": dotted_cells}

    total_words = sum(word_counts)
    return True, None, {
        "n_rows": n_rows,
        "n_cols": n_cols,
        "n_non_empty": n_non_empty,
        "fill_ratio": round(fill_ratio, 3),
        "n_words": total_words,
        "avg_cell_words": round(avg_cell_words, 2),
    }


def matrix_to_markdown(
    matrix: list[list[str]],
    max_chars: int = 4500,
) -> tuple[str, list[str]]:
    """Render a cleaned 2D table matrix into a compact GitHub-Flavored Markdown table."""
    if not matrix:
        return "", []

    n_cols = len(matrix[0])
    headers = [
        cell if cell else f"Col {idx + 1}"
        for idx, cell in enumerate(matrix[0])
    ]
    header_line = "| " + " | ".join(headers) + " |"
    sep_line = "| " + " | ".join(["---"] * n_cols) + " |"

    lines = [header_line, sep_line]
    cur_len = len(header_line) + len(sep_line) + 2

    for row_idx, row in enumerate(matrix[1:], start=1):
        row_line = "| " + " | ".join(row) + " |"
        if cur_len + len(row_line) + 1 > max_chars:
            remaining = len(matrix) - row_idx
            trunc_cells = [f"... ({remaining} more rows omitted)"] + [""] * (n_cols - 1)
            lines.append("| " + " | ".join(trunc_cells) + " |")
            break
        lines.append(row_line)
        cur_len += len(row_line) + 1

    return "\n".join(lines), headers


def _extract_raw_tables_pymupdf(page: fitz.Page) -> list[list[list[Any]]]:
    """Extract raw 2D cell matrices from one PyMuPDF page."""
    finder = page.find_tables()
    raw_tables: list[list[list[Any]]] = []
    for table in getattr(finder, "tables", []):
        extracted = table.extract()
        if extracted:
            raw_tables.append(extracted)
    return raw_tables


def _extract_raw_tables_pdfplumber(pdf_path: Path, page_numbers_1idx: list[int]) -> dict[int, list[list[list[Any]]]]:
    """Extract raw 2D cell matrices via pdfplumber strictly for the requested 1-indexed pages."""
    if not page_numbers_1idx:
        return {}
    import pdfplumber

    results: dict[int, list[list[list[Any]]]] = {}
    with pdfplumber.open(pdf_path) as pdf:
        total_pages = len(pdf.pages)
        for pno in page_numbers_1idx:
            if 1 <= pno <= total_pages:
                tables = pdf.pages[pno - 1].extract_tables() or []
                results[pno] = [t for t in tables if t]
    return results


def extract_tables_from_pages(
    pdf_path: str | Path,
    pages: Iterable[int],
    *,
    document_id: str | None = None,
    config: TableExtractionConfig | None = None,
) -> tuple[list[ExtractedTable], dict[str, Any]]:
    """Selectively extract clean Markdown tables ONLY from the specified 1-indexed pages.

    Parameters
    ----------
    pdf_path:
        Path to the source ESG/sustainability PDF.
    pages:
        1-indexed page numbers (typically `stage1_analysis["stage1_summary"]["positive_pages"]`).
    document_id:
        Optional document identifier used to prefix deterministic `table_id`s.
    config:
        Optional `TableExtractionConfig`.

    Returns
    -------
    (tables, stats)
        `tables` is sorted in reading order `(page, table_index_on_page)`.
    """
    pdf_file = Path(pdf_path)
    if not pdf_file.is_file():
        raise FileNotFoundError(f"PDF file not found: {pdf_file}")

    cfg = config or TableExtractionConfig()
    doc_id = document_id or _sanitize_doc_id(pdf_file)
    requested_pages = sorted({int(p) for p in pages if int(p) >= 1})

    t0 = time.perf_counter()
    if not requested_pages:
        return [], {
            "document_id": doc_id,
            "backend_configured": cfg.backend,
            "pages_requested": [],
            "n_pages_scanned": 0,
            "raw_tables_found": 0,
            "tables_kept": 0,
            "dropped_reasons": {},
            "backend_tables_kept": {},
            "total_table_words": 0,
            "elapsed_seconds": 0.0,
        }

    dropped_reasons: Counter[str] = Counter()
    backend_kept: Counter[str] = Counter()
    raw_tables_found = 0
    per_page_candidates: dict[int, list[tuple[list[list[str]], dict[str, Any], str]]] = {}

    doc = fitz.open(pdf_file)
    try:
        total_pdf_pages = len(doc)
        valid_pages = [p for p in requested_pages if 1 <= p <= total_pdf_pages]
        pages_for_pdfplumber: list[int] = []

        if cfg.backend in ("auto", "pymupdf"):
            for pno in valid_pages:
                raw_list = _extract_raw_tables_pymupdf(doc[pno - 1])
                raw_tables_found += len(raw_list)
                accepted_on_page: list[tuple[list[list[str]], dict[str, Any], str]] = []
                for raw_grid in raw_list:
                    matrix = clean_table_matrix(raw_grid, cfg)
                    ok, reason, meta = validate_table_matrix(matrix, cfg)
                    if not ok:
                        dropped_reasons[reason or "invalid"] += 1
                        continue
                    accepted_on_page.append((matrix, meta, "pymupdf"))

                if accepted_on_page:
                    per_page_candidates[pno] = accepted_on_page
                elif cfg.backend == "auto":
                    pages_for_pdfplumber.append(pno)
        else:
            pages_for_pdfplumber = list(valid_pages)
    finally:
        doc.close()

    if pages_for_pdfplumber:
        plumber_map = _extract_raw_tables_pdfplumber(pdf_file, pages_for_pdfplumber)
        for pno in pages_for_pdfplumber:
            raw_list = plumber_map.get(pno, [])
            raw_tables_found += len(raw_list)
            accepted_on_page = []
            for raw_grid in raw_list:
                matrix = clean_table_matrix(raw_grid, cfg)
                ok, reason, meta = validate_table_matrix(matrix, cfg)
                if not ok:
                    dropped_reasons[reason or "invalid"] += 1
                    continue
                accepted_on_page.append((matrix, meta, "pdfplumber"))
            if accepted_on_page:
                per_page_candidates[pno] = accepted_on_page

    # Format, deduplicate per page, and enforce per-page caps
    all_tables: list[ExtractedTable] = []
    for pno in sorted(per_page_candidates.keys()):
        seen_md: set[str] = set()
        page_tables: list[ExtractedTable] = []
        for matrix, meta, backend_name in per_page_candidates[pno]:
            md, headers = matrix_to_markdown(matrix, max_chars=cfg.max_chars_per_table)
            if not md or md in seen_md:
                dropped_reasons["duplicate_on_page"] += 1
                continue
            signal_hits = count_climate_signal_hits(matrix)
            if cfg.min_climate_signal_hits > 0 and signal_hits < cfg.min_climate_signal_hits:
                dropped_reasons["no_climate_signal"] += 1
                continue
            seen_md.add(md)
            idx_on_page = len(page_tables) + 1
            page_tables.append(
                ExtractedTable(
                    table_id=f"{doc_id}_P{pno:03d}_T{idx_on_page:02d}",
                    document_id=doc_id,
                    page=pno,
                    table_index_on_page=idx_on_page,
                    n_rows=int(meta["n_rows"]),
                    n_cols=int(meta["n_cols"]),
                    n_words=int(meta["n_words"]),
                    fill_ratio=float(meta["fill_ratio"]),
                    backend=backend_name,
                    climate_signal_hits=signal_hits,
                    headers=headers,
                    markdown=md,
                )
            )

        if len(page_tables) > cfg.max_tables_per_page:
            page_tables.sort(key=lambda t: (t.climate_signal_hits, t.n_rows * t.n_cols), reverse=True)
            dropped_reasons["exceeded_max_tables_per_page"] += len(page_tables) - cfg.max_tables_per_page
            page_tables = page_tables[: cfg.max_tables_per_page]
            page_tables.sort(key=lambda t: t.table_index_on_page)

        all_tables.extend(page_tables)

    # Enforce global document cap prioritizing tables with climate/emissions signals
    if len(all_tables) > cfg.max_tables_total:
        ranked = sorted(
            all_tables,
            key=lambda t: (t.climate_signal_hits > 0, t.climate_signal_hits, -t.page),
            reverse=True,
        )
        dropped_reasons["exceeded_max_tables_total"] += len(all_tables) - cfg.max_tables_total
        all_tables = ranked[: cfg.max_tables_total]

    # Restore deterministic reading order and compact table_id numbering per page
    all_tables.sort(key=lambda t: (t.page, t.table_index_on_page))
    final_tables: list[ExtractedTable] = []
    page_counter: Counter[int] = Counter()
    for tbl in all_tables:
        page_counter[tbl.page] += 1
        idx = page_counter[tbl.page]
        reindexed = ExtractedTable(
            table_id=f"{doc_id}_P{tbl.page:03d}_T{idx:02d}",
            document_id=tbl.document_id,
            page=tbl.page,
            table_index_on_page=idx,
            n_rows=tbl.n_rows,
            n_cols=tbl.n_cols,
            n_words=tbl.n_words,
            fill_ratio=tbl.fill_ratio,
            backend=tbl.backend,
            climate_signal_hits=tbl.climate_signal_hits,
            headers=tbl.headers,
            markdown=tbl.markdown,
        )
        final_tables.append(reindexed)
        backend_kept[reindexed.backend] += 1

    elapsed_s = round(time.perf_counter() - t0, 3)
    stats: dict[str, Any] = {
        "document_id": doc_id,
        "backend_configured": cfg.backend,
        "pages_requested": requested_pages,
        "n_pages_scanned": len(valid_pages),
        "raw_tables_found": raw_tables_found,
        "tables_kept": len(final_tables),
        "dropped_reasons": dict(dropped_reasons),
        "backend_tables_kept": dict(backend_kept),
        "total_table_words": sum(t.n_words for t in final_tables),
        "elapsed_seconds": elapsed_s,
    }
    logger.info(
        "Selective table extraction (%s): scanned %d positive pages -> kept %d/%d tables (%d words) in %.2fs",
        doc_id,
        len(valid_pages),
        len(final_tables),
        raw_tables_found,
        stats["total_table_words"],
        elapsed_s,
    )
    return final_tables, stats
