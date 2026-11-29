"""Paragraph reconstruction, cross-column/cross-page merging, lexicon-backed dehyphenation,
safe footnote/glyph cleanup, and sentence-boundary splitting.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from climatescope.processing.pdf_extractor import ExtractedBlock

LIGATURE_MAP = str.maketrans(
    {
        "\ufb00": "ff",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb03": "ffi",
        "\ufb04": "ffl",
        "\u00a0": " ",
        "\u202f": " ",
        "\u2009": " ",
        "\u200b": "",
        "\ufeff": "",
        "\u00ad": "",
        "\u01e2": "• ",  # Google custom glyph bullet artifact
    }
)

# Prefixes that form true hyphenated compounds unless the joined word exists in vocabulary.
COMPOUND_HYPHEN_PREFIXES = {
    "anti",
    "bio",
    "carbon",
    "climate",
    "co",
    "cross",
    "eco",
    "end",
    "energy",
    "first",
    "full",
    "geo",
    "half",
    "high",
    "human",
    "long",
    "low",
    "mid",
    "multi",
    "nature",
    "net",
    "next",
    "non",
    "post",
    "pre",
    "science",
    "second",
    "self",
    "short",
    "sub",
    "supply",
    "third",
    "value",
    "water",
    "well",
    "zero",
}

# Suffixes strongly indicating a hyphenated English compound (e.g., risk-based, gas-fired).
COMPOUND_HYPHEN_SUFFIXES = {
    "adjusted",
    "aligned",
    "aware",
    "backed",
    "based",
    "built",
    "burning",
    "centric",
    "certified",
    "chain",
    "compliant",
    "conscious",
    "counter",
    "country",
    "dependent",
    "designed",
    "driven",
    "efficient",
    "emitting",
    "fired",
    "focused",
    "free",
    "friendly",
    "generation",
    "grade",
    "independent",
    "intensive",
    "led",
    "level",
    "linked",
    "made",
    "market",
    "negative",
    "neutral",
    "oriented",
    "owned",
    "owner",
    "party",
    "plant",
    "positive",
    "powered",
    "producing",
    "ready",
    "region",
    "related",
    "resistant",
    "run",
    "saving",
    "scale",
    "sector",
    "sensitive",
    "site",
    "specific",
    "term",
    "tolerant",
    "verified",
    "weighted",
    "wide",
    "year",
}

# Dangling trailing words indicating an incomplete sentence cut at a column/page boundary.
DANGLING_END_WORDS = {
    "a",
    "an",
    "and",
    "as",
    "at",
    "by",
    "for",
    "from",
    "in",
    "into",
    "of",
    "on",
    "or",
    "our",
    "that",
    "the",
    "their",
    "to",
    "which",
    "with",
}

# Protected lowercase stems that legitimately end with 1-2 digits (never strip as footnote markers).
PROTECTED_DIGIT_STEMS = {
    "annex",
    "chapter",
    "class",
    "covid",
    "esrs",
    "figure",
    "goal",
    "group",
    "iso",
    "item",
    "level",
    "mode",
    "part",
    "phase",
    "scope",
    "sdg",
    "section",
    "stage",
    "step",
    "table",
    "target",
    "tier",
    "web",
}

# Match single or chained line-break hyphens (e.g. "risk-\nbased" and "over-the-\ncounter").
LINE_HYPHEN_RE = re.compile(r"([A-Za-z]+(?:-[A-Za-z]+)*)-\s*\n\s*([a-z]{2,})")
PRIVATE_USE_RE = re.compile(r"[\ue000-\uf8ff]")
BAYER_SLASH_BULLET_RE = re.compile(r"(?:^|\s)//\s+")
VOCAB_TOKEN_RE = re.compile(r"\b[A-Za-z]{2,}(?:-[A-Za-z]{2,})*\b")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
SENTENCE_END_CHARS = (".", "!", "?", ":", ";")
BULLET_START_CHARS = {"•", "▪", "■", "–", "—", "-", "*", "○", "◦"}

# Safe text-level fallback patterns for non-superscript footnote markers.
POST_PUNCT_FOOTNOTE_RE = re.compile(
    r"(?<=[.!?])\s*(?:\d{1,2}(?:,\s*\d{1,2})*)(?=\s+[A-Z]|\s*$)"
)
WORD_ATTACHED_FOOTNOTE_RE = re.compile(r"\b([a-z]{4,})(\d{1,2})(?=[,.;:)\s]|$)")


@dataclass(frozen=True)
class CandidateParagraph:
    """A candidate paragraph prior to quality filtering and deduplication."""

    page: int
    text: str
    n_words: int


def build_corpus_vocabulary(all_docs_pages: list[list[list[ExtractedBlock]]]) -> Counter[str]:
    """Collect word and hyphenated-word frequencies from non-broken tokens across the corpus."""
    vocab: Counter[str] = Counter()
    for doc_pages in all_docs_pages:
        for page_blocks in doc_pages:
            for block in page_blocks:
                # Ignore line-ending hyphens when building the reference lexicon.
                no_line_hyphens = re.sub(r"-\s*\n\s*", "\n", block.text)
                for token in VOCAB_TOKEN_RE.findall(no_line_hyphens):
                    vocab[token.lower()] += 1
    return vocab


def fix_line_break_hyphenation(
    text: str,
    corpus_vocab: Counter[str] | None = None,
) -> str:
    """Join syllable-broken words across line breaks while preserving genuine compounds."""
    vocab = corpus_vocab or Counter()

    def _replace(match: re.Match[str]) -> str:
        prefix, suffix = match.group(1), match.group(2)
        p_low = prefix.lower()
        s_low = suffix.lower()
        joined_low = f"{p_low}{s_low}"
        hyphen_low = f"{p_low}-{s_low}"

        # 1. Multi-part hyphenated chains (over-the-counter, year-on-year, hard-to-abate).
        if "-" in prefix:
            return f"{prefix}-{suffix}"

        # 2. Hyphenated form directly observed in the corpus lexicon.
        if vocab.get(hyphen_low, 0) > 0:
            return f"{prefix}-{suffix}"

        # 3. Known compound adjective/noun suffixes (risk-based, gas-fired, diet-related).
        if s_low in COMPOUND_HYPHEN_SUFFIXES and vocab.get(joined_low, 0) == 0:
            return f"{prefix}-{suffix}"

        # 4. Known compound prefixes (net-zero, co-owner, next-generation) unless joined word exists.
        if p_low in COMPOUND_HYPHEN_PREFIXES and vocab.get(joined_low, 0) == 0:
            return f"{prefix}-{suffix}"

        # 5. Corpus-driven check: if joined word exists, definitely join.
        if vocab.get(joined_low, 0) > 0:
            return f"{prefix}{suffix}"

        # 6. Both halves are established standalone words in corpus, joined form never seen -> keep hyphen.
        if vocab.get(p_low, 0) >= 2 and vocab.get(s_low, 0) >= 2 and len(p_low) >= 3:
            return f"{prefix}-{suffix}"

        return f"{prefix}{suffix}"

    return LINE_HYPHEN_RE.sub(_replace, text)


def strip_embedded_footnote_markers(text: str) -> str:
    """Remove residual inline footnote numbers without touching units, years, or standards."""
    cleaned = POST_PUNCT_FOOTNOTE_RE.sub("", text)

    def _strip_word_footnote(match: re.Match[str]) -> str:
        stem, digits = match.group(1), match.group(2)
        if stem in PROTECTED_DIGIT_STEMS:
            return match.group(0)
        return stem

    cleaned = WORD_ATTACHED_FOOTNOTE_RE.sub(_strip_word_footnote, cleaned)
    return cleaned


def normalize_whitespace_and_unicode(
    text: str,
    fix_hyphenation: bool = True,
    corpus_vocab: Counter[str] | None = None,
) -> str:
    """Expand ligatures, strip icon artifacts, repair hyphens, clean footnotes, collapse spaces."""
    cleaned = text.translate(LIGATURE_MAP)
    cleaned = PRIVATE_USE_RE.sub("", cleaned)
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    if fix_hyphenation:
        cleaned = fix_line_break_hyphenation(cleaned, corpus_vocab=corpus_vocab)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    cleaned = BAYER_SLASH_BULLET_RE.sub(" • ", cleaned).strip()
    cleaned = strip_embedded_footnote_markers(cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _starts_with_bullet(text: str) -> bool:
    stripped = text.lstrip()
    if not stripped:
        return False
    if stripped[0] in BULLET_START_CHARS:
        return True
    if stripped.startswith("//"):
        return True
    return False


def _ends_mid_sentence_continuation(prev_text: str, curr_text: str) -> bool:
    """Check linguistic signals that curr_text continues an interrupted sentence in prev_text."""
    prev_stripped = prev_text.rstrip()
    curr_stripped = curr_text.lstrip()
    if not prev_stripped or not curr_stripped:
        return False
    if _starts_with_bullet(curr_stripped):
        return False
    if prev_stripped.endswith(SENTENCE_END_CHARS):
        return False

    # Strongest signal: line-ending hyphen or lowercase continuation.
    if prev_stripped.endswith("-") and curr_stripped[0].islower():
        return True
    if curr_stripped[0].islower():
        return True

    # Comma or dangling preposition/article at the end of prev (e.g., "...in\n2025, we...").
    if prev_stripped.endswith(","):
        return True
    last_word_match = re.search(r"([A-Za-z]+)$", prev_stripped)
    if last_word_match and last_word_match.group(1).lower() in DANGLING_END_WORDS:
        return True

    return False


def _combine_blocks(prev: ExtractedBlock, curr: ExtractedBlock) -> ExtractedBlock:
    """Merge two consecutive blocks, keeping prev's starting page and combined metadata."""
    combined_lines = prev.line_count + curr.line_count
    weighted_font = (
        prev.avg_font_size * prev.line_count + curr.avg_font_size * curr.line_count
    ) / max(1, combined_lines)
    combined_bbox = (
        min(prev.x0, curr.x0),
        min(prev.y0, curr.y0),
        max(prev.x1, curr.x1),
        max(prev.y1, curr.y1),
    )
    return ExtractedBlock(
        page=prev.page,
        bbox=combined_bbox,
        text=f"{prev.text}\n{curr.text}",
        avg_font_size=round(weighted_font, 2),
        line_count=combined_lines,
        is_bold=prev.is_bold and curr.is_bold,
    )


def _should_merge_same_page_blocks(prev: ExtractedBlock, curr: ExtractedBlock) -> bool:
    """Decide whether two consecutive ordered blocks on a page form one split paragraph."""
    if prev.page != curr.page:
        return False
    if prev.is_bold or curr.is_bold:
        return False
    if abs(prev.avg_font_size - curr.avg_font_size) > 1.3:
        return False
    if not _ends_mid_sentence_continuation(prev.text, curr.text):
        return False

    # Case A: Same column, close vertical gap.
    same_column = abs(prev.x0 - curr.x0) <= 28.0
    if same_column:
        vertical_gap = curr.y0 - prev.y1
        max_gap = max(16.0, prev.avg_font_size * 1.8)
        return -4.0 <= vertical_gap <= max_gap

    # Case B: Column break continuation (prev ends bottom of left column, curr starts right column).
    next_column_to_right = curr.x0 >= (prev.x1 - 8.0)
    if next_column_to_right:
        return True

    return False


def merge_broken_blocks(blocks: list[ExtractedBlock]) -> list[ExtractedBlock]:
    """Merge consecutive within-column and cross-column split blocks on a single page."""
    if not blocks:
        return []

    merged: list[ExtractedBlock] = [blocks[0]]
    for curr in blocks[1:]:
        prev = merged[-1]
        if _should_merge_same_page_blocks(prev, curr):
            merged[-1] = _combine_blocks(prev, curr)
        else:
            merged.append(curr)

    return merged


def merge_across_pages(pages_blocks: list[list[ExtractedBlock]]) -> list[ExtractedBlock]:
    """Merge paragraphs interrupted across consecutive page boundaries (page N -> page N+1)."""
    # First run within-page & cross-column merging on every page.
    per_page_merged = [merge_broken_blocks(pb) for pb in pages_blocks if pb]
    if not per_page_merged:
        return []

    flat: list[ExtractedBlock] = list(per_page_merged[0])
    for next_page_blocks in per_page_merged[1:]:
        if not flat or not next_page_blocks:
            flat.extend(next_page_blocks)
            continue

        prev = flat[-1]
        first_next = next_page_blocks[0]
        is_consecutive_page = first_next.page == prev.page + 1
        compatible_style = (
            not prev.is_bold
            and not first_next.is_bold
            and abs(prev.avg_font_size - first_next.avg_font_size) <= 1.5
        )
        if (
            is_consecutive_page
            and compatible_style
            and _ends_mid_sentence_continuation(prev.text, first_next.text)
        ):
            flat[-1] = _combine_blocks(prev, first_next)
            flat.extend(next_page_blocks[1:])
        else:
            flat.extend(next_page_blocks)

    return flat


def split_long_paragraph(text: str, max_words: int = 250) -> list[str]:
    """Split an overly long paragraph at sentence boundaries into <= max_words chunks."""
    words = text.split()
    if len(words) <= max_words:
        return [text]

    sentences = SENTENCE_SPLIT_RE.split(text)
    if len(sentences) <= 1:
        return [text]

    chunks: list[str] = []
    current_sentences: list[str] = []
    current_words = 0

    for sent in sentences:
        sent_words = len(sent.split())
        if current_sentences and current_words + sent_words > max_words:
            chunks.append(" ".join(current_sentences))
            current_sentences = [sent]
            current_words = sent_words
        else:
            current_sentences.append(sent)
            current_words += sent_words

    if current_sentences:
        chunks.append(" ".join(current_sentences))

    return chunks


def blocks_to_paragraphs(
    ordered_pages: list[list[ExtractedBlock]],
    fix_hyphenation: bool = True,
    max_words: int = 250,
    corpus_vocab: Counter[str] | None = None,
) -> list[CandidateParagraph]:
    """Convert ordered per-page blocks into merged, normalized candidate paragraphs."""
    merged_blocks = merge_across_pages(ordered_pages)
    candidates: list[CandidateParagraph] = []
    for block in merged_blocks:
        cleaned = normalize_whitespace_and_unicode(
            block.text,
            fix_hyphenation=fix_hyphenation,
            corpus_vocab=corpus_vocab,
        )
        if not cleaned:
            continue
        for chunk in split_long_paragraph(cleaned, max_words=max_words):
            n_words = len(chunk.split())
            if n_words > 0:
                candidates.append(
                    CandidateParagraph(page=block.page, text=chunk, n_words=n_words)
                )
    return candidates
