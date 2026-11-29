"""Paragraph quality filtering, exact deduplication, and MinHash near-deduplication."""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

from datasketch import MinHash, MinHashLSH

ENGLISH_STOPWORDS = {
    "a",
    "about",
    "across",
    "all",
    "also",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "been",
    "between",
    "by",
    "can",
    "for",
    "from",
    "had",
    "has",
    "have",
    "in",
    "including",
    "into",
    "is",
    "it",
    "its",
    "more",
    "not",
    "of",
    "on",
    "or",
    "our",
    "over",
    "such",
    "than",
    "that",
    "the",
    "their",
    "these",
    "they",
    "this",
    "through",
    "to",
    "was",
    "we",
    "were",
    "which",
    "will",
    "with",
    "within",
}

WORD_TOKEN_RE = re.compile(r"[A-Za-z]+")
DOT_LEADER_RE = re.compile(r"\.{4,}|(?:\.\s){4,}")
NUMERIC_TOKEN_RE = re.compile(r"^[+-]?(?:\$|€|£|¥)?\d[\d,./:%-]*$")
NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]+")

# Patterns for non-destructive paragraph type tagging (para_type).
SASB_CODE_RE = re.compile(r"\b(?:EM|FN|TC|RT|CG|IF|HC|RR|SV|TR)-[A-Z]{2}-\d{3}[a-z]?\.\d+\b")
GRI_LEADING_CODE_RE = re.compile(r"^(?:GRI\s+\d{1,3}(?:-\d+)?|\d{1,3}-\d+\s+[A-Z])")
INDEX_LABEL_RE = re.compile(r"\b(?:Quantitative|Discussion and Analysis|Accounting Metric)\b")
EMISSION_FACTOR_RE = re.compile(r"\bEmission Factors?\b", re.IGNORECASE)

BRACKET_FOOTNOTE_RE = re.compile(r"^\[\s*[A-Z\d]{1,2}\s*\]")
NUMBERED_FOOTNOTE_START_RE = re.compile(
    r"^\d{1,2}\.?\s+(?:Target is|Figures are|Excludes|Includes|Please note|In accordance with|"
    r"Based on|Refers to|See\s+|Source:|Note:|This\s+metric|Data\s+is|Reported\s+figures)",
    re.IGNORECASE,
)
MULTI_INLINE_FOOTNOTE_RE = re.compile(r"(?:^|\.\s+)1\s+[A-Z].*?\.\s+2\s+[A-Z]")
GLOSSARY_RE = re.compile(r"\bas defined in this glossary\b|\bin this glossary\b", re.IGNORECASE)

DISCLAIMER_PATTERNS = (
    "forward-looking",
    "cautionary note",
    "inherent limitations to the accuracy",
    "free from material misstatement",
    "limited assurance",
    "reasonable assurance",
    "preparing the ghg statement",
    "subject to ongoing review",
    "not a guarantee of future",
    "assumptions that are subject to change",
)

QUOTE_ATTRIBUTION_RE = re.compile(
    r"(?:^[\"\u201c\u201d].*?(?:\bsaid\b|\bexplains?\b|\bcommented\b|\bnoted\b|\badded\b))|"
    r"(?:^[\"\u201c].*[\"\u201d]\s*$)",
    re.IGNORECASE,
)
INTERVIEW_QA_RE = re.compile(
    r"^(?:What has been|How do you|Why did you|Tell us about|I love |I excel |I enjoy )",
    re.IGNORECASE,
)
FIRST_PERSON_SINGULAR_RE = re.compile(r"\bI(?:'ve|'m|'d|'ll)?\b")


def classify_para_type(text: str) -> str:
    """Tag a cleaned paragraph as 'body', 'index', 'footnote', 'disclaimer', or 'quote'.

    Preserves paragraphs rather than discarding edge cases so downstream sampling
    can filter cleanly (e.g., para_type == 'body') while keeping full traceability.
    """
    stripped = text.strip()
    lowered = stripped.lower()

    # 1. Framework index rows (SASB, GRI) and emission-factor reference lists.
    if (
        SASB_CODE_RE.search(stripped)
        or GRI_LEADING_CODE_RE.search(stripped)
        or INDEX_LABEL_RE.search(stripped)
        or len(EMISSION_FACTOR_RE.findall(stripped)) >= 3
    ):
        return "index"

    # 2. Footnotes, numbered table notes, and glossary entries.
    if (
        BRACKET_FOOTNOTE_RE.search(stripped)
        or NUMBERED_FOOTNOTE_START_RE.search(stripped)
        or MULTI_INLINE_FOOTNOTE_RE.search(stripped)
        or GLOSSARY_RE.search(stripped)
    ):
        return "footnote"

    # 3. Forward-looking disclaimers and assurance boilerplate.
    if any(phrase in lowered for phrase in DISCLAIMER_PATTERNS):
        return "disclaimer"

    # 4. Direct executive/employee quotes and interview Q&A blocks.
    if (
        QUOTE_ATTRIBUTION_RE.search(stripped)
        or INTERVIEW_QA_RE.search(stripped)
        or len(FIRST_PERSON_SINGULAR_RE.findall(stripped)) >= 3
    ):
        return "quote"

    return "body"


@dataclass(frozen=True)
class CleaningConfig:
    """Thresholds controlling paragraph quality filtering and deduplication."""

    min_words: int = 25
    max_words: int = 250
    max_digit_symbol_ratio: float = 0.35
    max_numeric_token_ratio: float = 0.30
    min_english_stopword_ratio: float = 0.05
    min_ascii_alpha_ratio: float = 0.85
    drop_all_caps_max_words: int = 15
    exact_dedup: bool = True
    near_duplicate_jaccard: float = 0.90
    minhash_num_perm: int = 128

    @classmethod
    def from_dict(cls, data_cfg: dict[str, Any]) -> "CleaningConfig":
        cleaning = data_cfg.get("cleaning", {})
        dedup = data_cfg.get("deduplication", {})
        return cls(
            min_words=int(cleaning.get("min_words", 25)),
            max_words=int(cleaning.get("max_words", 250)),
            max_digit_symbol_ratio=float(cleaning.get("max_digit_symbol_ratio", 0.35)),
            max_numeric_token_ratio=float(cleaning.get("max_numeric_token_ratio", 0.30)),
            min_english_stopword_ratio=float(cleaning.get("min_english_stopword_ratio", 0.05)),
            min_ascii_alpha_ratio=float(cleaning.get("min_ascii_alpha_ratio", 0.85)),
            drop_all_caps_max_words=int(cleaning.get("drop_all_caps_max_words", 15)),
            exact_dedup=bool(dedup.get("exact", True)),
            near_duplicate_jaccard=float(dedup.get("near_duplicate_jaccard", 0.90)),
            minhash_num_perm=int(dedup.get("minhash_num_perm", 128)),
        )


def classify_paragraph_quality(text: str, config: CleaningConfig) -> str | None:
    """Return None if paragraph passes all quality checks, else a drop reason label."""
    stripped = text.strip()
    if not stripped:
        return "too_short"

    tokens = stripped.split()
    n_words = len(tokens)
    if n_words < config.min_words:
        return "too_short"
    if n_words > config.max_words:
        return "too_long"

    # Drop Table-of-Contents lines with dot leaders or unpunctuated page-number lists.
    if DOT_LEADER_RE.search(stripped):
        return "toc_or_dot_leaders"
    page_like_ints = sum(1 for tok in tokens if tok.isdigit() and int(tok) < 1000)
    if page_like_ints >= 6 and not any(ch in stripped for ch in ".!?"):
        return "toc_or_dot_leaders"

    # Drop spaced-out letter banner artifacts (e.g., "T R I P L E F L A G ...").
    single_char_tokens = sum(1 for tok in tokens if len(tok) == 1 and tok.isalpha())
    if (single_char_tokens / n_words) >= 0.45:
        return "all_caps_heading"

    # Drop short ALL-CAPS headings (defensive even when min_words is lowered in tests).
    alpha_chars = [ch for ch in stripped if ch.isalpha()]
    if not alpha_chars:
        return "table_or_numeric_noise"
    upper_ratio = sum(1 for ch in alpha_chars if ch.isupper()) / len(alpha_chars)
    if n_words <= config.drop_all_caps_max_words and upper_ratio >= 0.85:
        return "all_caps_heading"

    # Drop table / KPI residue with high digit+symbol density or excessive numeric tokens.
    non_space = [ch for ch in stripped if not ch.isspace()]
    non_alpha_chars = sum(1 for ch in non_space if not ch.isalpha())
    digit_symbol_ratio = non_alpha_chars / max(1, len(non_space))
    if digit_symbol_ratio > config.max_digit_symbol_ratio:
        return "table_or_numeric_noise"

    numeric_tokens = sum(1 for tok in tokens if NUMERIC_TOKEN_RE.match(tok))
    if (numeric_tokens / n_words) > config.max_numeric_token_ratio:
        return "table_or_numeric_noise"

    # Lightweight English check: ASCII letter ratio + core English stopword ratio.
    ascii_alpha = sum(1 for ch in alpha_chars if "a" <= ch.lower() <= "z")
    if (ascii_alpha / len(alpha_chars)) < config.min_ascii_alpha_ratio:
        return "non_english"

    word_tokens = [w.lower() for w in WORD_TOKEN_RE.findall(stripped)]
    if not word_tokens:
        return "non_english"
    stopword_hits = sum(1 for w in word_tokens if w in ENGLISH_STOPWORDS)
    if (stopword_hits / len(word_tokens)) < config.min_english_stopword_ratio:
        return "non_english"

    return None


def normalize_for_dedup(text: str) -> str:
    """Normalize paragraph text for exact and near-duplicate comparison."""
    lowered = text.lower()
    alnum_only = NON_ALNUM_RE.sub(" ", lowered)
    return re.sub(r"\s+", " ", alnum_only).strip()


def exact_text_hash(text: str) -> str:
    """Compute SHA-256 hash of normalized paragraph text."""
    return hashlib.sha256(normalize_for_dedup(text).encode("utf-8")).hexdigest()


def build_shingles(text: str, k: int = 3) -> set[str]:
    """Build k-word shingles from normalized text (falls back to 1-grams if very short)."""
    tokens = normalize_for_dedup(text).split()
    if len(tokens) < k:
        return set(tokens)
    return {" ".join(tokens[i : i + k]) for i in range(len(tokens) - k + 1)}


def exact_jaccard(set_a: set[str], set_b: set[str]) -> float:
    """Compute exact Jaccard similarity between two shingle sets."""
    if not set_a and not set_b:
        return 1.0
    union = len(set_a | set_b)
    return len(set_a & set_b) / union if union > 0 else 0.0


def _build_minhash(shingles: set[str], num_perm: int) -> MinHash:
    mh = MinHash(num_perm=num_perm)
    for shingle in shingles:
        mh.update(shingle.encode("utf-8"))
    return mh


def deduplicate_records(
    records: list[dict[str, Any]],
    exact: bool = True,
    near_threshold: float = 0.90,
    num_perm: int = 128,
) -> tuple[list[dict[str, Any]], dict[str, Counter[str]]]:
    """Remove exact and MinHash near-duplicates (Jaccard >= threshold), keeping first occurrence.

    Returns:
        kept_records: Deduplicated list of paragraph dicts.
        stats: Counters by document_id for exact/near drops and cross-company repeat flags.
    """
    seen_hashes: dict[str, str] = {}  # hash -> first company
    kept_after_exact: list[dict[str, Any]] = []

    exact_dropped_by_doc: Counter[str] = Counter()
    near_dropped_by_doc: Counter[str] = Counter()
    summary_counts: Counter[str] = Counter()

    for rec in records:
        doc_id = str(rec["document_id"])
        company = str(rec["company"])
        if exact:
            digest = exact_text_hash(rec["text"])
            if digest in seen_hashes:
                exact_dropped_by_doc[doc_id] += 1
                if seen_hashes[digest] == company:
                    summary_counts["exact_within_company"] += 1
                else:
                    summary_counts["exact_cross_company"] += 1
                continue
            seen_hashes[digest] = company
        kept_after_exact.append(rec)

    if near_threshold <= 0.0 or near_threshold > 1.0:
        return kept_after_exact, {
            "exact_dropped_by_doc": exact_dropped_by_doc,
            "near_dropped_by_doc": near_dropped_by_doc,
            "summary": summary_counts,
        }

    # MinHash LSH candidate generation with a wider recall margin + exact Jaccard verification.
    lsh_threshold = max(0.50, near_threshold - 0.10)
    lsh = MinHashLSH(threshold=lsh_threshold, num_perm=num_perm)
    kept_final: list[dict[str, Any]] = []
    kept_shingles: dict[int, set[str]] = {}
    kept_companies: dict[int, str] = {}

    for idx, rec in enumerate(kept_after_exact):
        doc_id = str(rec["document_id"])
        company = str(rec["company"])
        shingles = build_shingles(rec["text"], k=3)
        mh = _build_minhash(shingles, num_perm=num_perm)

        candidates = lsh.query(mh)
        matched_company: str | None = None
        for cand_idx in candidates:
            if exact_jaccard(shingles, kept_shingles[cand_idx]) >= near_threshold:
                matched_company = kept_companies[cand_idx]
                break

        if matched_company is not None:
            near_dropped_by_doc[doc_id] += 1
            if matched_company == company:
                summary_counts["near_within_company"] += 1
            else:
                summary_counts["near_cross_company"] += 1
            continue

        lsh.insert(idx, mh)
        kept_shingles[idx] = shingles
        kept_companies[idx] = company
        kept_final.append(rec)

    return kept_final, {
        "exact_dropped_by_doc": exact_dropped_by_doc,
        "near_dropped_by_doc": near_dropped_by_doc,
        "summary": summary_counts,
    }
