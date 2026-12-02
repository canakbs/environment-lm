"""Phase 11 Stage 1 Inference Engine & CLI for ClimateScope.

Runs the full Stage 1 pipeline on any corporate sustainability / ESG PDF:
1. Layout-aware multi-column extraction, header/footer stripping, dehyphenation,
   quality filtering, `para_type == "body"` selection, and exact/near dedup
   (reusing Phase 3 `climatescope.processing` modules).
2. FP32 dynamic-padding batched classification using the winning fine-tuned
   Stage 1 model (`E3` ClimateBERT-F, `max_length=256`), loaded either from a
   local checkpoint directory or a Hugging Face Model Hub ID.
3. Structured Stage 1 output (`climate_analysis.json` + `climate_paragraphs.csv`),
   including Stage 1 -> Stage 2 token/word reduction statistics and the exact
   sorted list of `positive_pages` for Stage 2 selective Markdown table extraction.

Reusable by:
- CLI: `python -m climatescope.inference.predict --pdf report.pdf --out output/`
- Phase 12 Stage 2 LLM pipeline (`climatescope.extraction`)
- Phase 13 thin Streamlit demo UI on Hugging Face Spaces (`app.py`)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from climatescope.evaluation.benchmark import compute_token_reduction_stats
from climatescope.evaluation.zero_shot_climatebert import resolve_positive_label_index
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
from climatescope.processing.pdf_extractor import extract_pdf_blocks
from climatescope.training._transformer_utils import ensure_fp32_model
from climatescope.utils import get_logger, load_config, resolve_path

logger = get_logger(__name__)

DEFAULT_LOCAL_MODEL_REL = Path(
    "artifacts/E3_climatebert_f/lr_3e-5_maxlen_256/seed_42/best_model"
)
DEFAULT_MAX_LENGTH = 256
DEFAULT_THRESHOLD = 0.50
DEFAULT_BATCH_SIZE = 16


def _sanitize_doc_id(pdf_path: Path) -> str:
    stem = re.sub(r"[^a-zA-Z0-9]+", "_", pdf_path.stem.strip().lower()).strip("_")
    return stem or "document"


def resolve_default_model_ref(explicit_model: str | Path | None = None) -> str:
    """Resolve Stage 1 model path/ID: CLI arg -> CLIMATESCOPE_MODEL_ID env -> local winner."""
    if explicit_model is not None and str(explicit_model).strip():
        candidate = str(explicit_model).strip()
        local_path = Path(candidate)
        if local_path.exists():
            return str(local_path.resolve())
        resolved = resolve_path(candidate)
        if resolved.exists():
            return str(resolved)
        # Treat as Hugging Face Model Hub ID (e.g., "canakbs/climatescope-climatebert-f")
        return candidate

    env_model = os.environ.get("CLIMATESCOPE_MODEL_ID", "").strip()
    if env_model:
        return env_model

    local_default = resolve_path(DEFAULT_LOCAL_MODEL_REL)
    if local_default.is_dir():
        return str(local_default)

    raise FileNotFoundError(
        "No Stage 1 model specified and default local checkpoint not found at "
        f"{local_default}. Pass --model <local_dir_or_hf_repo_id> or set CLIMATESCOPE_MODEL_ID."
    )


def extract_clean_body_paragraphs(
    pdf_path: str | Path,
    data_config_path: str | Path = "configs/data.yaml",
    body_only: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Extract, split, clean, deduplicate, and tag paragraphs from a single PDF."""
    pdf_file = Path(pdf_path)
    if not pdf_file.is_file():
        raise FileNotFoundError(f"PDF file not found: {pdf_file}")

    cfg = load_config(data_config_path)
    ext_cfg = cfg.get("extraction", {})
    hf_margin = float(ext_cfg.get("header_footer_margin_ratio", 0.08))
    min_hf_ratio = float(ext_cfg.get("min_header_footer_page_ratio", 0.30))
    fix_hyphens = bool(ext_cfg.get("fix_hyphenation", True))
    cleaning_cfg = CleaningConfig.from_dict(cfg)

    ordered_pages, ext_stats = extract_pdf_blocks(
        pdf_path=pdf_file,
        header_footer_margin_ratio=hf_margin,
        min_header_footer_page_ratio=min_hf_ratio,
    )
    corpus_vocab = build_corpus_vocabulary([ordered_pages])
    candidates = blocks_to_paragraphs(
        ordered_pages=ordered_pages,
        fix_hyphenation=fix_hyphens,
        max_words=cleaning_cfg.max_words,
        corpus_vocab=corpus_vocab,
    )

    doc_id = _sanitize_doc_id(pdf_file)
    drop_reasons: Counter[str] = Counter()
    pre_dedup: list[dict[str, Any]] = []
    for cand in candidates:
        reason = classify_paragraph_quality(cand.text, cleaning_cfg)
        if reason is not None:
            drop_reasons[reason] += 1
            continue
        pre_dedup.append(
            {
                "document_id": doc_id,
                "company": doc_id,
                "page": int(cand.page),
                "para_type": classify_para_type(cand.text),
                "text": cand.text,
                "n_words": int(cand.n_words),
            }
        )

    deduped, dedup_stats = deduplicate_records(
        records=pre_dedup,
        exact=cleaning_cfg.exact_dedup,
        near_threshold=cleaning_cfg.near_duplicate_jaccard,
        num_perm=cleaning_cfg.minhash_num_perm,
    )

    type_counts: Counter[str] = Counter()
    paragraphs: list[dict[str, Any]] = []
    for idx, rec in enumerate(deduped, start=1):
        ptype = str(rec["para_type"])
        type_counts[ptype] += 1
        if body_only and ptype != "body":
            continue
        paragraphs.append(
            {
                "document_id": doc_id,
                "paragraph_id": f"{doc_id}_P_{idx:05d}",
                "page": int(rec["page"]),
                "para_type": ptype,
                "n_words": int(rec["n_words"]),
                "text": str(rec["text"]),
            }
        )

    stats: dict[str, Any] = {
        "document_id": doc_id,
        "filename": pdf_file.name,
        "n_pages": int(len(ordered_pages)),
        "raw_blocks": int(ext_stats.get("raw_blocks", 0)),
        "removed_hf_blocks": int(ext_stats.get("removed_hf_blocks", 0)),
        "candidate_paragraphs": int(len(candidates)),
        "dropped_quality": dict(drop_reasons),
        "exact_dups_removed": int(dedup_stats["exact_dropped_by_doc"][doc_id]),
        "near_dups_removed": int(dedup_stats["near_dropped_by_doc"][doc_id]),
        "clean_paragraphs_total": int(len(deduped)),
        "para_type_counts": dict(type_counts),
        "body_paragraphs_scored": int(len(paragraphs)),
        "non_body_skipped": int(len(deduped) - len(paragraphs)),
    }
    return paragraphs, stats


class Stage1Classifier:
    """Reusable FP32 Stage 1 Transformer classifier (local checkpoint or HF Hub ID)."""

    def __init__(
        self,
        model_ref: str | Path,
        max_length: int = DEFAULT_MAX_LENGTH,
        device: str | None = None,
    ) -> None:
        self.model_ref = str(model_ref)
        self.max_length = int(max_length)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        logger.info("Loading Stage 1 classifier from %s on %s...", self.model_ref, self.device)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_ref)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_ref)
        ensure_fp32_model(self.model)
        self.model.to(self.device)
        self.model.eval()

        id2label = getattr(self.model.config, "id2label", {0: "no", 1: "yes"})
        self.id2label = {str(k): str(v) for k, v in id2label.items()}
        self.positive_index = resolve_positive_label_index(id2label)

    def predict_proba(
        self,
        texts: list[str],
        batch_size: int = DEFAULT_BATCH_SIZE,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Score paragraphs and return `(climate_probabilities, timing_info)`."""
        n_total = len(texts)
        if n_total == 0:
            return np.asarray([], dtype=float), {
                "device": self.device,
                "max_length": self.max_length,
                "batch_size": batch_size,
                "elapsed_seconds": 0.0,
                "throughput_para_per_sec": 0.0,
            }

        all_probs: list[float] = []
        is_cuda = self.device.startswith("cuda") and torch.cuda.is_available()
        if is_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        with torch.no_grad():
            for start in range(0, n_total, batch_size):
                batch_texts = texts[start : start + batch_size]
                enc = self.tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                enc = {k: v.to(self.device) for k, v in enc.items()}
                logits = self.model(**enc).logits
                probs = torch.softmax(logits, dim=-1)[:, self.positive_index]
                all_probs.extend(probs.detach().cpu().tolist())
                if on_progress is not None:
                    on_progress(min(start + len(batch_texts), n_total), n_total)

        if is_cuda:
            torch.cuda.synchronize()
        elapsed_s = max(1e-6, time.perf_counter() - t0)

        info = {
            "device": self.device,
            "max_length": self.max_length,
            "batch_size": batch_size,
            "elapsed_seconds": round(elapsed_s, 3),
            "throughput_para_per_sec": round(n_total / elapsed_s, 2),
        }
        return np.asarray(all_probs, dtype=float), info


def analyze_pdf_stage1(
    pdf_path: str | Path,
    *,
    classifier: Stage1Classifier | None = None,
    model_path: str | Path | None = None,
    threshold: float = DEFAULT_THRESHOLD,
    max_length: int = DEFAULT_MAX_LENGTH,
    batch_size: int = DEFAULT_BATCH_SIZE,
    device: str | None = None,
    data_config_path: str | Path = "configs/data.yaml",
    on_progress: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Run full Stage 1 PDF extraction + climate classification and return structured payload."""
    paragraphs, ext_stats = extract_clean_body_paragraphs(
        pdf_path=pdf_path,
        data_config_path=data_config_path,
        body_only=True,
    )

    if classifier is None:
        resolved_ref = resolve_default_model_ref(model_path)
        classifier = Stage1Classifier(
            model_ref=resolved_ref,
            max_length=max_length,
            device=device,
        )

    texts = [p["text"] for p in paragraphs]
    probs, infer_info = classifier.predict_proba(
        texts=texts,
        batch_size=batch_size,
        on_progress=on_progress,
    )
    preds = (probs >= threshold).astype(int) if len(probs) else np.asarray([], dtype=int)

    scored_paragraphs: list[dict[str, Any]] = []
    climate_paragraphs: list[dict[str, Any]] = []
    positive_pages_set: set[int] = set()

    for para, prob, pred in zip(paragraphs, probs.tolist(), preds.tolist()):
        enriched = {
            **para,
            "prob_climate": round(float(prob), 4),
            "label": int(pred),
        }
        scored_paragraphs.append(enriched)
        if int(pred) == 1:
            climate_paragraphs.append(enriched)
            positive_pages_set.add(int(para["page"]))

    climate_paragraphs.sort(key=lambda r: (int(r["page"]), str(r["paragraph_id"])))
    token_reduction = compute_token_reduction_stats(texts, preds)
    n_scored = len(scored_paragraphs)
    n_pos = len(climate_paragraphs)

    analysis: dict[str, Any] = {
        "document": {
            "document_id": ext_stats["document_id"],
            "filename": ext_stats["filename"],
            "n_pages": ext_stats["n_pages"],
            "analyzed_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
        "model": {
            "model_ref": classifier.model_ref,
            "device": classifier.device,
            "max_length": classifier.max_length,
            "threshold": float(threshold),
            "positive_index": classifier.positive_index,
        },
        "extraction_stats": ext_stats,
        "stage1_summary": {
            "n_scored_paragraphs": n_scored,
            "n_climate_paragraphs": n_pos,
            "n_non_climate_paragraphs": n_scored - n_pos,
            "climate_ratio_pct": round(100.0 * n_pos / max(1, n_scored), 2),
            "positive_pages": sorted(positive_pages_set),
            "n_positive_pages": len(positive_pages_set),
            **token_reduction,
            "elapsed_seconds": infer_info["elapsed_seconds"],
            "throughput_para_per_sec": infer_info["throughput_para_per_sec"],
        },
        "climate_paragraphs": climate_paragraphs,
        "all_paragraphs": scored_paragraphs,
    }
    return analysis


def save_stage1_outputs(
    analysis: dict[str, Any],
    output_dir: str | Path,
    include_all_in_json: bool = False,
) -> tuple[Path, Path]:
    """Persist `climate_analysis.json` and `climate_paragraphs.csv` to `output_dir`."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    json_payload = dict(analysis)
    if not include_all_in_json:
        json_payload.pop("all_paragraphs", None)

    json_path = out_root / "climate_analysis.json"
    json_path.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")

    csv_cols = ["document_id", "paragraph_id", "page", "n_words", "prob_climate", "label", "text"]
    csv_path = out_root / "climate_paragraphs.csv"
    climate_rows = analysis.get("climate_paragraphs", [])
    df = pd.DataFrame(climate_rows, columns=csv_cols) if climate_rows else pd.DataFrame(columns=csv_cols)
    df.to_csv(csv_path, index=False, encoding="utf-8")

    logger.info(
        "Stage 1 outputs saved -> %s (%d climate paragraphs, %.1f%% word reduction) & %s",
        json_path,
        len(climate_rows),
        analysis["stage1_summary"]["word_reduction_pct"],
        csv_path,
    )
    return json_path, csv_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ClimateScope Stage 1 CLI: classify climate paragraphs from a corporate ESG PDF."
    )
    parser.add_argument("--pdf", type=str, required=True, help="Path to input ESG/sustainability PDF.")
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Local checkpoint directory or Hugging Face Model Hub ID (defaults to local winning E3@256).",
    )
    parser.add_argument("--out", type=str, default="output", help="Output directory for JSON and CSV.")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--device", type=str, default=None, choices=["cpu", "cuda"])
    parser.add_argument("--data-config", type=str, default="configs/data.yaml")
    parser.add_argument(
        "--include-all-paragraphs",
        action="store_true",
        help="Include non-climate paragraphs in climate_analysis.json as well.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    analysis = analyze_pdf_stage1(
        pdf_path=args.pdf,
        model_path=args.model,
        threshold=args.threshold,
        max_length=args.max_length,
        batch_size=args.batch_size,
        device=args.device,
        data_config_path=args.data_config,
    )
    save_stage1_outputs(
        analysis=analysis,
        output_dir=args.out,
        include_all_in_json=args.include_all_paragraphs,
    )


if __name__ == "__main__":
    main()
