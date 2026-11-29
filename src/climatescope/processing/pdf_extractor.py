"""Layout-aware multi-column PDF text block extraction with header/footer removal,
span-level superscript footnote stripping, and bold/font-size heading separation.

Uses PyMuPDF ``page.get_text("dict")`` to preserve bounding boxes, line/span structure,
bold/superscript flags, and font sizes, then reconstructs natural reading order across
multi-column pages via full-width band slicing and recursive XY-cut column partitioning.
"""

from __future__ import annotations

import re
import statistics
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import fitz

PAGE_NUMBER_RE = re.compile(
    r"^(?:p\.?|pg\.?|page)?\s*(?:\d{1,4}|[ivxlcdm]{1,6})(?:\s*(?:/|of|\|)\s*\d{1,4})?$",
    re.IGNORECASE,
)
BOLD_FONT_RE = re.compile(r"(?:bold|heavy|black|semibold|demi|-bd\b|_bd\b)", re.IGNORECASE)
SUPERSCRIPT_MARKER_RE = re.compile(r"^[\d,\-\s\*\†\‡\§]{1,12}$")
CHEM_OR_UNIT_SUFFIX_RE = re.compile(
    r"(?:\b(?:CO|CH|NO|SO|SF|PM|H|O|N|tCO|MtCO|ktCO|kgCO|gCO|m|km|cm|mm|ft|Scope|Tier|Mode|Phase|Stage|SDG|Part|Step|Annex)\s*)$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ExtractedBlock:
    """A single ordered text block extracted from a PDF page."""

    page: int  # 1-indexed page number
    bbox: tuple[float, float, float, float]  # (x0, y0, x1, y1)
    text: str
    avg_font_size: float
    line_count: int
    is_bold: bool = False

    @property
    def x0(self) -> float:
        return self.bbox[0]

    @property
    def y0(self) -> float:
        return self.bbox[1]

    @property
    def x1(self) -> float:
        return self.bbox[2]

    @property
    def y1(self) -> float:
        return self.bbox[3]

    @property
    def width(self) -> float:
        return max(0.0, self.x1 - self.x0)

    @property
    def height(self) -> float:
        return max(0.0, self.y1 - self.y0)


@dataclass(frozen=True)
class _ExtractedLine:
    """Internal per-line representation retaining typography metadata for heading splits."""

    text: str
    bbox: tuple[float, float, float, float]
    avg_font_size: float
    is_bold: bool
    is_all_caps: bool


def normalize_margin_text(text: str) -> str:
    """Normalize header/footer text so varying page numbers match the same signature."""
    cleaned = re.sub(r"\d+", "#", text.lower())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def is_standalone_page_number(text: str) -> bool:
    """Return True if text is a bare page number (e.g., '42', 'p. 42', '42 / 120')."""
    compact = re.sub(r"\s+", " ", text).strip()
    if not compact or len(compact) > 20:
        return False
    return bool(PAGE_NUMBER_RE.match(compact))


def _span_is_bold(span: dict[str, Any]) -> bool:
    """Detect bold typography from PyMuPDF span flags (bit 4) or font name."""
    flags = int(span.get("flags", 0))
    if flags & 16:
        return True
    font_name = str(span.get("font", ""))
    return bool(BOLD_FONT_RE.search(font_name))


def _is_superscript_footnote_span(
    span: dict[str, Any],
    line_body_size: float,
    line_body_y1: float,
    preceding_text: str,
) -> bool:
    """Detect superscript footnote markers (e.g., '68', '2,3,4', '4') without harming CO2/m2."""
    raw = str(span.get("text", "")).strip()
    if not raw or not SUPERSCRIPT_MARKER_RE.match(raw):
        return False
    if not any(ch.isdigit() or ch in "*†‡§" for ch in raw):
        return False

    # Never strip chemical subscripts or unit exponents (CO2, CH4, m2, m3, Scope 1).
    if CHEM_OR_UNIT_SUFFIX_RE.search(preceding_text):
        return False

    flags = int(span.get("flags", 0))
    size = float(span.get("size", line_body_size))
    bbox = span.get("bbox")
    span_y1 = float(bbox[3]) if bbox else line_body_y1

    is_super_flag = bool(flags & 1)
    is_smaller = line_body_size > 0 and size <= (line_body_size * 0.78)
    is_raised = span_y1 <= (line_body_y1 - 1.0)

    # Require explicit superscript flag OR (smaller font AND raised above baseline).
    if is_super_flag and (is_smaller or is_raised):
        return True
    if is_smaller and is_raised:
        return True
    return False


def _extract_line_with_typography(line: dict[str, Any]) -> _ExtractedLine | None:
    """Extract a clean line while stripping superscript footnote spans and computing style."""
    spans = line.get("spans", [])
    if not spans:
        return None

    # Estimate body font size and baseline from alphabetic spans in this line.
    body_sizes: list[float] = []
    body_y1s: list[float] = []
    for sp in spans:
        sp_text = str(sp.get("text", "")).strip()
        if any(ch.isalpha() for ch in sp_text):
            body_sizes.append(float(sp.get("size", 10.0)))
            bbox = sp.get("bbox")
            if bbox:
                body_y1s.append(float(bbox[3]))

    line_body_size = statistics.median(body_sizes) if body_sizes else float(spans[0].get("size", 10.0))
    line_body_y1 = max(body_y1s) if body_y1s else float(line["bbox"][3])

    kept_parts: list[str] = []
    weighted_font_sum = 0.0
    total_chars = 0
    bold_chars = 0

    for sp in spans:
        sp_text = str(sp.get("text", ""))
        if not sp_text:
            continue

        preceding = "".join(kept_parts)
        if _is_superscript_footnote_span(sp, line_body_size, line_body_y1, preceding):
            continue

        kept_parts.append(sp_text)
        non_space = "".join(ch for ch in sp_text if not ch.isspace())
        char_len = len(non_space)
        if char_len > 0:
            weighted_font_sum += float(sp.get("size", 10.0)) * char_len
            total_chars += char_len
            if _span_is_bold(sp):
                bold_chars += char_len

    joined = "".join(kept_parts).strip()
    if not joined:
        return None

    avg_font = weighted_font_sum / total_chars if total_chars > 0 else line_body_size
    is_bold = (bold_chars / max(1, total_chars)) >= 0.85
    alpha_chars = [ch for ch in joined if ch.isalpha()]
    is_all_caps = bool(alpha_chars) and (
        sum(1 for ch in alpha_chars if ch.isupper()) / len(alpha_chars) >= 0.90
    )
    bbox = tuple(float(v) for v in line["bbox"])
    return _ExtractedLine(
        text=joined,
        bbox=(bbox[0], bbox[1], bbox[2], bbox[3]),
        avg_font_size=round(avg_font, 2),
        is_bold=is_bold,
        is_all_caps=is_all_caps,
    )


def _lines_to_block(lines: list[_ExtractedLine], page_num: int) -> ExtractedBlock:
    """Aggregate a sequence of _ExtractedLine instances into one ExtractedBlock."""
    x0 = min(ln.bbox[0] for ln in lines)
    y0 = min(ln.bbox[1] for ln in lines)
    x1 = max(ln.bbox[2] for ln in lines)
    y1 = max(ln.bbox[3] for ln in lines)
    avg_font = sum(ln.avg_font_size for ln in lines) / len(lines)
    bold_ratio = sum(1 for ln in lines if ln.is_bold) / len(lines)
    return ExtractedBlock(
        page=page_num,
        bbox=(x0, y0, x1, y1),
        text="\n".join(ln.text for ln in lines),
        avg_font_size=round(avg_font, 2),
        line_count=len(lines),
        is_bold=bold_ratio >= 0.85,
    )


def _split_block_headings(lines: list[_ExtractedLine], page_num: int) -> list[ExtractedBlock]:
    """Separate bold or larger-font leading heading/callout lines glued onto body paragraphs."""
    if not lines:
        return []
    if len(lines) == 1:
        return [_lines_to_block(lines, page_num)]

    # Determine dominant body style from non-first lines (typically the main paragraph body).
    tail = lines[1:]
    non_bold_tail = [ln for ln in tail if not ln.is_bold]
    if not non_bold_tail:
        return [_lines_to_block(lines, page_num)]

    body_font_size = statistics.median(ln.avg_font_size for ln in non_bold_tail)

    split_idx = 0
    heading_words = 0
    max_heading_lines = min(4, len(lines) - 1)

    for idx in range(max_heading_lines):
        ln = lines[idx]
        ln_words = len(ln.text.split())
        is_heading_style = ln.is_bold or (ln.avg_font_size >= body_font_size + 1.0)
        if not is_heading_style:
            break
        # Avoid splitting an inline prose sentence ending with a comma or semicolon.
        if ln.text.endswith((",", ";")):
            break
        if heading_words + ln_words > 20:
            break
        split_idx = idx + 1
        heading_words += ln_words

    if split_idx > 0 and split_idx < len(lines):
        heading_block = _lines_to_block(lines[:split_idx], page_num)
        body_block = _lines_to_block(lines[split_idx:], page_num)
        return [heading_block, body_block]

    return [_lines_to_block(lines, page_num)]


def _block_dict_to_extracted(block: dict[str, Any], page_num: int) -> list[ExtractedBlock]:
    """Convert a PyMuPDF text block dict into one or more heading-separated ExtractedBlocks."""
    if block.get("type") != 0:
        return []

    parsed_lines: list[_ExtractedLine] = []
    for line in block.get("lines", []):
        extracted_line = _extract_line_with_typography(line)
        if extracted_line is not None:
            parsed_lines.append(extracted_line)

    if not parsed_lines:
        return []

    return _split_block_headings(parsed_lines, page_num=page_num)


def _is_in_margin(block: ExtractedBlock, page_height: float, margin_ratio: float) -> bool:
    """Check whether a block lies inside the top or bottom page margin zone."""
    if page_height <= 0:
        return False
    top_limit = page_height * margin_ratio
    bottom_limit = page_height * (1.0 - margin_ratio)
    return block.y1 <= top_limit or block.y0 >= bottom_limit


def detect_repeating_headers_footers(
    raw_pages_blocks: list[list[ExtractedBlock]],
    page_heights: list[float],
    margin_ratio: float = 0.08,
    min_page_ratio: float = 0.30,
) -> set[str]:
    """Identify normalized text signatures repeating across top/bottom page margins."""
    n_pages = len(raw_pages_blocks)
    if n_pages < 3:
        return set()

    page_presence: Counter[str] = Counter()
    for blocks, page_height in zip(raw_pages_blocks, page_heights):
        seen_on_page: set[str] = set()
        for block in blocks:
            if not _is_in_margin(block, page_height, margin_ratio):
                continue
            sig = normalize_margin_text(block.text)
            if sig and len(sig) <= 200:
                seen_on_page.add(sig)
        for sig in seen_on_page:
            page_presence[sig] += 1

    min_pages = max(3, int(round(n_pages * min_page_ratio)))
    return {sig for sig, count in page_presence.items() if count >= min_pages}


def filter_headers_footers(
    blocks: list[ExtractedBlock],
    page_height: float,
    repeating_signatures: set[str],
    margin_ratio: float = 0.08,
) -> tuple[list[ExtractedBlock], int]:
    """Remove repeating headers/footers and standalone margin page numbers from a page."""
    kept: list[ExtractedBlock] = []
    removed = 0
    for block in blocks:
        if _is_in_margin(block, page_height, margin_ratio):
            sig = normalize_margin_text(block.text)
            if sig in repeating_signatures or is_standalone_page_number(block.text):
                removed += 1
                continue
        kept.append(block)
    return kept, removed


def _find_x_cut(blocks: list[ExtractedBlock], min_gutter: float = 4.0) -> float | None:
    """Find a vertical whitespace gutter separating blocks into left and right groups."""
    if len(blocks) < 2:
        return None

    intervals = sorted(
        (b.x0 + 1.0 if b.width > 4.0 else b.x0, b.x1 - 1.0 if b.width > 4.0 else b.x1)
        for b in blocks
    )
    max_x1 = intervals[0][1]
    best_cut: float | None = None
    best_gap = -1.0

    for x0, x1 in intervals[1:]:
        gap = x0 - max_x1
        if gap >= min_gutter and gap > best_gap:
            best_gap = gap
            best_cut = 0.5 * (max_x1 + x0)
        if x1 > max_x1:
            max_x1 = x1

    return best_cut


def _find_y_cut(blocks: list[ExtractedBlock], min_gap: float = 4.0) -> float | None:
    """Find a horizontal whitespace gap separating blocks into top and bottom groups."""
    if len(blocks) < 2:
        return None

    intervals = sorted((b.y0, b.y1) for b in blocks)
    max_y1 = intervals[0][1]
    for y0, y1 in intervals[1:]:
        if y0 - max_y1 >= min_gap:
            return 0.5 * (max_y1 + y0)
        if y1 > max_y1:
            max_y1 = y1
    return None


def _recursive_xy_order(blocks: list[ExtractedBlock]) -> list[ExtractedBlock]:
    """Order narrow blocks column-first (X-cut), then top-to-bottom (Y-cut)."""
    if len(blocks) <= 1:
        return list(blocks)

    x_cut = _find_x_cut(blocks)
    if x_cut is not None:
        left = [b for b in blocks if 0.5 * (b.x0 + b.x1) < x_cut]
        right = [b for b in blocks if 0.5 * (b.x0 + b.x1) >= x_cut]
        if left and right:
            return _recursive_xy_order(left) + _recursive_xy_order(right)

    y_cut = _find_y_cut(blocks)
    if y_cut is not None:
        top = [b for b in blocks if 0.5 * (b.y0 + b.y1) < y_cut]
        bottom = [b for b in blocks if 0.5 * (b.y0 + b.y1) >= y_cut]
        if top and bottom:
            return _recursive_xy_order(top) + _recursive_xy_order(bottom)

    return sorted(blocks, key=lambda b: (round(b.y0, 1), round(b.x0, 1)))


def sort_blocks_reading_order(
    blocks: list[ExtractedBlock],
    page_width: float,
    full_width_ratio: float = 0.62,
) -> list[ExtractedBlock]:
    """Reconstruct natural reading order across full-width banners and multi-column bands."""
    if len(blocks) <= 1:
        return list(blocks)

    full_width_thresh = page_width * full_width_ratio
    full_blocks = sorted(
        [b for b in blocks if b.width >= full_width_thresh],
        key=lambda b: (b.y0, b.x0),
    )
    narrow_blocks = [b for b in blocks if b.width < full_width_thresh]

    if not full_blocks:
        return _recursive_xy_order(narrow_blocks)

    ordered: list[ExtractedBlock] = []
    remaining = list(narrow_blocks)

    for fb in full_blocks:
        fb_mid_y = 0.5 * (fb.y0 + fb.y1)
        above = [b for b in remaining if 0.5 * (b.y0 + b.y1) < fb_mid_y]
        remaining = [b for b in remaining if 0.5 * (b.y0 + b.y1) >= fb_mid_y]

        if above:
            ordered.extend(_recursive_xy_order(above))
        ordered.append(fb)

    if remaining:
        ordered.extend(_recursive_xy_order(remaining))

    return ordered


def extract_pdf_blocks(
    pdf_path: Path,
    header_footer_margin_ratio: float = 0.08,
    min_header_footer_page_ratio: float = 0.30,
) -> tuple[list[list[ExtractedBlock]], dict[str, int]]:
    """Extract header/footer-cleaned, heading-separated, reading-order-sorted blocks per page."""
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    raw_pages_blocks: list[list[ExtractedBlock]] = []
    page_widths: list[float] = []
    page_heights: list[float] = []
    raw_block_count = 0

    with fitz.open(pdf_path) as doc:
        for page_idx, page in enumerate(doc, start=1):
            page_widths.append(float(page.rect.width))
            page_heights.append(float(page.rect.height))

            page_dict = page.get_text("dict")
            page_blocks: list[ExtractedBlock] = []
            for block in page_dict.get("blocks", []):
                extracted_list = _block_dict_to_extracted(block, page_num=page_idx)
                page_blocks.extend(extracted_list)
            raw_block_count += len(page_blocks)
            raw_pages_blocks.append(page_blocks)

    repeating_hf = detect_repeating_headers_footers(
        raw_pages_blocks=raw_pages_blocks,
        page_heights=page_heights,
        margin_ratio=header_footer_margin_ratio,
        min_page_ratio=min_header_footer_page_ratio,
    )

    ordered_pages: list[list[ExtractedBlock]] = []
    removed_hf_total = 0
    for blocks, page_width, page_height in zip(raw_pages_blocks, page_widths, page_heights):
        filtered, removed = filter_headers_footers(
            blocks=blocks,
            page_height=page_height,
            repeating_signatures=repeating_hf,
            margin_ratio=header_footer_margin_ratio,
        )
        removed_hf_total += removed
        ordered = sort_blocks_reading_order(filtered, page_width=page_width)
        ordered_pages.append(ordered)

    stats = {
        "raw_blocks": raw_block_count,
        "repeating_hf_signatures": len(repeating_hf),
        "removed_hf_blocks": removed_hf_total,
        "kept_blocks": raw_block_count - removed_hf_total,
    }
    return ordered_pages, stats
