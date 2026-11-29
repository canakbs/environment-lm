"""Annotation agreement & QA module (Phase 5).

Supports two core Quality Assurance workflows:
  1. Inter-annotator / Human-vs-LLM agreement (`compare`):
     Computes Cohen's kappa, exact agreement, Precision, Recall, Macro F1,
     confusion matrix, and exports disagreements (gitignored CSV) plus a
     commit-safe JSON summary.
  2. Intra-annotator 10% blind re-annotation (`sample-relabel`):
     Samples a deterministic 10% subset of human Gold labels into a clean blind
     pool CSV (stripped of prior labels) so the annotator can re-label it with
     `labeler_cli.py` after a cooling-off period, then measure self-consistency
     with `compare`.

Usage:
    python -m climatescope.annotation.agreement sample-relabel --gold data/annotations/gold_labels.csv --out data/annotations/relabel_pool.csv
    python -m climatescope.annotation.agreement compare --ref data/annotations/gold_labels.csv --pred data/annotations/groq_gold_eval_labels.csv --summary-out reports/diagnostics/human_vs_groq_agreement.json
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Any

from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from climatescope.utils import get_logger, resolve_path

logger = get_logger(__name__)

RELABEL_POOL_COLUMNS: list[str] = [
    "paragraph_id",
    "document_id",
    "company",
    "sector",
    "report_year",
    "page",
    "n_words",
    "sampling_source",
    "sampling_stratum",
    "text",
]

DISAGREEMENT_COLUMNS: list[str] = [
    "paragraph_id",
    "company",
    "sector",
    "page",
    "ref_label",
    "pred_label",
    "pred_confidence",
    "pred_rationale",
    "ref_note",
    "text",
]


def _load_binary_labels(csv_path: Path) -> dict[str, dict[str, str]]:
    """Load rows with valid binary labels (`0` or `1`), keyed by `paragraph_id`."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Labels CSV not found: {csv_path}")
    records: dict[str, dict[str, str]] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            pid = row.get("paragraph_id", "").strip()
            lbl = str(row.get("label", "")).strip()
            if pid and lbl in ("0", "1"):
                records[pid] = dict(row)
    return records


def compute_agreement(
    ref_csv: Path,
    pred_csv: Path,
    summary_json: Path | None = None,
    disagreements_csv: Path | None = None,
) -> dict[str, Any]:
    """Compute Cohen's kappa and binary classification agreement on overlapping IDs."""
    ref_by_id = _load_binary_labels(ref_csv)
    pred_by_id = _load_binary_labels(pred_csv)

    shared_ids = sorted(set(ref_by_id) & set(pred_by_id))
    if not shared_ids:
        raise ValueError(
            f"No overlapping binary-labeled paragraph_ids between {ref_csv} and {pred_csv}."
        )

    y_ref = [int(ref_by_id[pid]["label"]) for pid in shared_ids]
    y_pred = [int(pred_by_id[pid]["label"]) for pid in shared_ids]

    kappa = float(cohen_kappa_score(y_ref, y_pred))
    acc = float(accuracy_score(y_ref, y_pred))
    prec = float(precision_score(y_ref, y_pred, zero_division=0))
    rec = float(recall_score(y_ref, y_pred, zero_division=0))
    macro_f1 = float(f1_score(y_ref, y_pred, average="macro", zero_division=0))
    pos_f1 = float(f1_score(y_ref, y_pred, pos_label=1, zero_division=0))
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y_ref, y_pred, labels=[0, 1]).ravel())

    disagreement_rows: list[dict[str, str]] = []
    for pid, r_lbl, p_lbl in zip(shared_ids, y_ref, y_pred):
        if r_lbl != p_lbl:
            r_row = ref_by_id[pid]
            p_row = pred_by_id[pid]
            disagreement_rows.append(
                {
                    "paragraph_id": pid,
                    "company": r_row.get("company", p_row.get("company", "")),
                    "sector": r_row.get("sector", p_row.get("sector", "")),
                    "page": r_row.get("page", p_row.get("page", "")),
                    "ref_label": str(r_lbl),
                    "pred_label": str(p_lbl),
                    "pred_confidence": p_row.get("confidence", ""),
                    "pred_rationale": p_row.get("rationale", ""),
                    "ref_note": r_row.get("note", ""),
                    "text": r_row.get("text", p_row.get("text", "")),
                }
            )

    if disagreements_csv is not None:
        disagreements_csv.parent.mkdir(parents=True, exist_ok=True)
        with disagreements_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=DISAGREEMENT_COLUMNS)
            writer.writeheader()
            writer.writerows(disagreement_rows)

    summary: dict[str, Any] = {
        "ref_file": ref_csv.name,
        "pred_file": pred_csv.name,
        "n_shared": len(shared_ids),
        "n_disagreements": len(disagreement_rows),
        "cohen_kappa": round(kappa, 4),
        "accuracy": round(acc, 4),
        "precision_pos": round(prec, 4),
        "recall_pos": round(rec, 4),
        "f1_pos": round(pos_f1, 4),
        "macro_f1": round(macro_f1, 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "ref_positives": sum(y_ref),
        "pred_positives": sum(y_pred),
    }

    if summary_json is not None:
        summary_json.parent.mkdir(parents=True, exist_ok=True)
        summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        logger.info("Agreement summary written -> %s", summary_json)

    logger.info(
        "Agreement (n=%d) -> kappa=%.4f | macro_f1=%.4f | acc=%.4f | "
        "P=%.4f | R=%.4f | TP=%d FP=%d FN=%d TN=%d | disagreements=%d",
        len(shared_ids),
        kappa,
        macro_f1,
        acc,
        prec,
        rec,
        tp,
        fp,
        fn,
        tn,
        len(disagreement_rows),
    )
    return summary


def sample_relabel_subset(
    gold_csv: Path,
    out_pool_csv: Path,
    fraction: float = 0.10,
    seed: int = 42,
) -> Path:
    """Create a blind re-annotation pool from a random fraction of binary-labeled Gold items."""
    if not (0.0 < fraction <= 1.0):
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")

    gold_by_id = _load_binary_labels(gold_csv)
    if not gold_by_id:
        raise ValueError(f"No valid binary labels found in {gold_csv}")

    all_ids = sorted(gold_by_id)
    n_sample = max(1, int(round(len(all_ids) * fraction)))
    rng = random.Random(seed)
    chosen_ids = rng.sample(all_ids, min(n_sample, len(all_ids)))
    rng.shuffle(chosen_ids)

    out_pool_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_pool_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RELABEL_POOL_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for pid in chosen_ids:
            row = gold_by_id[pid]
            writer.writerow({col: row.get(col, "") for col in RELABEL_POOL_COLUMNS})

    logger.info(
        "Blind re-annotation pool written -> %s (%d/%d paragraphs, %.0f%%)",
        out_pool_csv,
        len(chosen_ids),
        len(all_ids),
        fraction * 100.0,
    )
    return out_pool_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ClimateScope annotation agreement & QA CLI.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    cmp_p = subparsers.add_parser("compare", help="Compare two label CSVs via Cohen's kappa.")
    cmp_p.add_argument("--ref", type=str, required=True, help="Reference (Gold) labels CSV.")
    cmp_p.add_argument("--pred", type=str, required=True, help="Comparison (relabel or LLM) CSV.")
    cmp_p.add_argument("--summary-out", type=str, default=None, help="Optional JSON summary path.")
    cmp_p.add_argument(
        "--disagreements-out",
        type=str,
        default=None,
        help="Optional gitignored CSV path for disagreement rows.",
    )

    rel_p = subparsers.add_parser(
        "sample-relabel",
        help="Sample a blind 10%% subset from Gold labels for intra-annotator QA.",
    )
    rel_p.add_argument("--gold", type=str, required=True, help="Human Gold labels CSV.")
    rel_p.add_argument("--out", type=str, required=True, help="Output blind relabel pool CSV.")
    rel_p.add_argument("--fraction", type=float, default=0.10, help="Subset fraction (default: 0.10).")
    rel_p.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "compare":
        compute_agreement(
            ref_csv=resolve_path(args.ref),
            pred_csv=resolve_path(args.pred),
            summary_json=resolve_path(args.summary_out) if args.summary_out else None,
            disagreements_csv=(
                resolve_path(args.disagreements_out) if args.disagreements_out else None
            ),
        )
    elif args.command == "sample-relabel":
        sample_relabel_subset(
            gold_csv=resolve_path(args.gold),
            out_pool_csv=resolve_path(args.out),
            fraction=args.fraction,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
