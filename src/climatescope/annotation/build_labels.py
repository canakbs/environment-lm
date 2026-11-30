"""Build unified 750-paragraph `data/annotations/labels.csv` with full provenance (Phase 5).

Combines:
  - Train (8 companies, 452 paragraphs): `openai/gpt-oss-120b` silver labels.
  - Val + Test (4 companies, 298 paragraphs): dual-LLM cross-family consensus
    (`openai/gpt-oss-120b` + `qwen/qwen3.8-27b`) with documented guideline
    adjudication on the small disagreement set (`configs/val_test_adjudications.json`).

Writes:
  - `data/annotations/labels.csv` (gitignored, 750 rows, full text + provenance)
  - `reports/diagnostics/annotation_summary.json` (committed, zero raw text)
  - `reports/diagnostics/annotation_summary.md` (committed, zero raw text)

Usage:
    python -m climatescope.annotation.build_labels
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import pandas as pd

from climatescope.utils import get_logger, load_config, resolve_path

logger = get_logger(__name__)

UNIFIED_LABEL_COLUMNS: list[str] = [
    "paragraph_id",
    "document_id",
    "company",
    "sector",
    "report_year",
    "page",
    "n_words",
    "sampling_source",
    "sampling_stratum",
    "planned_split",
    "label",
    "label_provenance",
    "primary_model_id",
    "primary_label",
    "primary_confidence",
    "secondary_model_id",
    "secondary_label",
    "secondary_confidence",
    "adjudication_rule",
    "rationale",
    "text",
]


def build_unified_labels(
    train_csv: Path,
    val_test_primary_csv: Path,
    val_test_secondary_csv: Path,
    adjudications_json: Path,
    out_labels_csv: Path,
    val_companies: list[str],
    test_companies: list[str],
    summary_json: Path | None = None,
    summary_md: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Merge train silver labels and dual-LLM val/test consensus into one verified CSV."""
    train_df = pd.read_csv(train_csv)
    vt_primary = pd.read_csv(val_test_primary_csv)
    vt_secondary = pd.read_csv(val_test_secondary_csv)

    adj_payload = json.loads(adjudications_json.read_text(encoding="utf-8"))
    adjudications: dict[str, dict[str, Any]] = adj_payload.get("adjudications", {})

    # Validate strict disjointness between train and val/test.
    train_ids = set(train_df["paragraph_id"])
    vt_ids = set(vt_primary["paragraph_id"])
    sec_ids = set(vt_secondary["paragraph_id"])
    if train_ids & vt_ids:
        raise ValueError("Overlap detected between train and val/test paragraph_ids!")
    if vt_ids != sec_ids:
        raise ValueError(
            f"Primary ({len(vt_ids)}) and secondary ({len(sec_ids)}) val/test IDs do not match!"
        )
    if set(train_df["company"]) & set(vt_primary["company"]):
        raise ValueError("Company overlap detected between train and val/test!")

    val_set = set(val_companies)
    test_set = set(test_companies)
    sec_by_id = vt_secondary.set_index("paragraph_id").to_dict(orient="index")

    unified_rows: list[dict[str, Any]] = []

    # 1. Train rows (single flagship teacher: openai/gpt-oss-120b).
    for _, r in train_df.iterrows():
        unified_rows.append(
            {
                "paragraph_id": str(r["paragraph_id"]),
                "document_id": str(r["document_id"]),
                "company": str(r["company"]),
                "sector": str(r["sector"]),
                "report_year": int(r["report_year"]),
                "page": int(r["page"]),
                "n_words": int(r["n_words"]),
                "sampling_source": str(r["sampling_source"]),
                "sampling_stratum": str(r["sampling_stratum"]),
                "planned_split": "train",
                "label": int(r["label"]),
                "label_provenance": "llm_silver_train",
                "primary_model_id": str(r["model_id"]),
                "primary_label": int(r["label"]),
                "primary_confidence": str(r["confidence"]),
                "secondary_model_id": "",
                "secondary_label": "",
                "secondary_confidence": "",
                "adjudication_rule": "",
                "rationale": str(r.get("rationale", "")),
                "text": str(r["text"]),
            }
        )

    # 2. Val + Test rows (dual-LLM cross-family consensus + guideline adjudication).
    n_unanimous = 0
    n_adjudicated = 0
    for _, r in vt_primary.iterrows():
        pid = str(r["paragraph_id"])
        sec = sec_by_id[pid]
        p_lbl = int(r["label"])
        s_lbl = int(sec["label"])
        company = str(r["company"])
        if company in test_set:
            split_name = "test"
        elif company in val_set:
            split_name = "val"
        else:
            raise ValueError(f"Company {company!r} in val/test pool not in val_companies or test_companies.")

        if p_lbl == s_lbl:
            final_label = p_lbl
            provenance = "dual_llm_unanimous"
            adj_rule = ""
            n_unanimous += 1
        else:
            if pid not in adjudications:
                raise ValueError(
                    f"Disagreement on {pid} ({p_lbl} vs {s_lbl}) has no entry in {adjudications_json}"
                )
            final_label = int(adjudications[pid]["label"])
            provenance = "dual_llm_adjudicated"
            adj_rule = str(adjudications[pid]["rule"])
            n_adjudicated += 1

        unified_rows.append(
            {
                "paragraph_id": pid,
                "document_id": str(r["document_id"]),
                "company": company,
                "sector": str(r["sector"]),
                "report_year": int(r["report_year"]),
                "page": int(r["page"]),
                "n_words": int(r["n_words"]),
                "sampling_source": str(r["sampling_source"]),
                "sampling_stratum": str(r["sampling_stratum"]),
                "planned_split": split_name,
                "label": final_label,
                "label_provenance": provenance,
                "primary_model_id": str(r["model_id"]),
                "primary_label": p_lbl,
                "primary_confidence": str(r["confidence"]),
                "secondary_model_id": str(sec["model_id"]),
                "secondary_label": s_lbl,
                "secondary_confidence": str(sec["confidence"]),
                "adjudication_rule": adj_rule,
                "rationale": str(r.get("rationale", "")),
                "text": str(r["text"]),
            }
        )

    out_df = (
        pd.DataFrame(unified_rows, columns=UNIFIED_LABEL_COLUMNS)
        .sort_values(["planned_split", "company", "paragraph_id"])
        .reset_index(drop=True)
    )

    assert len(out_df) == len(train_df) + len(vt_primary)
    assert out_df["paragraph_id"].is_unique
    assert set(out_df["label"].unique()).issubset({0, 1})
    assert out_df["text"].isna().sum() == 0

    out_labels_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_labels_csv, index=False, encoding="utf-8", quoting=csv.QUOTE_MINIMAL)

    # Compute commit-safe summary (zero raw text).
    split_stats: dict[str, dict[str, Any]] = {}
    for split_name in ("train", "val", "test"):
        sub = out_df[out_df["planned_split"] == split_name]
        pos = int(sub["label"].sum())
        tot = int(len(sub))
        split_stats[split_name] = {
            "companies": sorted(sub["company"].unique().tolist()),
            "n_companies": int(sub["company"].nunique()),
            "n_sectors": int(sub["sector"].nunique()),
            "total": tot,
            "positives": pos,
            "negatives": tot - pos,
            "positive_rate": round(pos / tot, 4) if tot else 0.0,
        }

    company_rows: list[dict[str, Any]] = []
    for (split_name, company, sector, stratum), grp in out_df.groupby(
        ["planned_split", "company", "sector", "sampling_stratum"], sort=True
    ):
        tot = int(len(grp))
        pos = int(grp["label"].sum())
        company_rows.append(
            {
                "split": str(split_name),
                "company": str(company),
                "sector": str(sector),
                "stratum": str(stratum),
                "total": tot,
                "positives": pos,
                "positive_rate": round(pos / tot, 4) if tot else 0.0,
            }
        )

    total_n = int(len(out_df))
    total_pos = int(out_df["label"].sum())
    summary: dict[str, Any] = {
        "total_paragraphs": total_n,
        "total_positives": total_pos,
        "total_negatives": total_n - total_pos,
        "overall_positive_rate": round(total_pos / total_n, 4) if total_n else 0.0,
        "provenance_counts": {
            k: int(v) for k, v in out_df["label_provenance"].value_counts().to_dict().items()
        },
        "val_test_dual_llm": {
            "total": n_unanimous + n_adjudicated,
            "unanimous": n_unanimous,
            "adjudicated": n_adjudicated,
            "unanimous_rate": (
                round(n_unanimous / (n_unanimous + n_adjudicated), 4)
                if (n_unanimous + n_adjudicated)
                else 0.0
            ),
        },
        "splits": split_stats,
        "per_company": company_rows,
    }

    if summary_json is not None:
        summary_json.parent.mkdir(parents=True, exist_ok=True)
        summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if summary_md is not None:
        lines = [
            "# Phase 5 Unified Annotation Summary",
            "",
            f"- **Total Labeled Paragraphs:** `{total_n}` (`12` companies across `7` sectors, 100% `para_type == body`)",
            f"- **Overall Class Balance:** `{total_pos}` Climate (`{total_pos / total_n:.1%}`) | `{total_n - total_pos}` Not Climate (`{(total_n - total_pos) / total_n:.1%}`)",
            f"- **Labeling Architecture:** Flagship Groq LLM distillation (`openai/gpt-oss-120b`) on Train (`452`) + Dual-LLM cross-family consensus (`openai/gpt-oss-120b` + `qwen/qwen3.8-27b`) on Val/Test (`{n_unanimous}/{n_unanimous + n_adjudicated}` unanimous = `{n_unanimous / (n_unanimous + n_adjudicated):.1%}`, `{n_adjudicated}` guideline-adjudicated).",
            "",
            "## Split Overview",
            "",
            "| Split | Companies | Sectors | Total | Positives (1) | Negatives (0) | Positive Rate |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for sname in ("train", "val", "test"):
            st = split_stats[sname]
            lines.append(
                f"| `{sname}` | {st['n_companies']} | {st['n_sectors']} | **{st['total']}** | "
                f"**{st['positives']}** | {st['negatives']} | {st['positive_rate']:.1%} |"
            )
        lines.extend(
            [
                "",
                "## Per-Company Breakdown",
                "",
                "| Split | Company | Sector | Stratum | Total | Positives (1) | Positive Rate |",
                "|---|---|---|---|---:|---:|---:|",
            ]
        )
        for cr in sorted(company_rows, key=lambda x: ({"train": 0, "val": 1, "test": 2}[x["split"]], -x["positives"], x["company"])):
            lines.append(
                f"| `{cr['split']}` | {cr['company']} | {cr['sector']} | `{cr['stratum']}` | "
                f"{cr['total']} | {cr['positives']} | {cr['positive_rate']:.1%} |"
            )
        lines.append("")
        summary_md.parent.mkdir(parents=True, exist_ok=True)
        summary_md.write_text("\n".join(lines), encoding="utf-8")

    logger.info(
        "Unified labels written -> %s (%d rows | 1=%d [%.1f%%], 0=%d | val_pos=%d, test_pos=%d)",
        out_labels_csv,
        total_n,
        total_pos,
        summary["overall_positive_rate"] * 100.0,
        total_n - total_pos,
        split_stats["val"]["positives"],
        split_stats["test"]["positives"],
    )
    return out_df, summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build unified 750-paragraph labels.csv from Train silver + Dual-LLM Val/Test consensus."
    )
    parser.add_argument("--config", type=str, default="configs/data.yaml")
    parser.add_argument("--train-csv", type=str, default="data/annotations/silver_train_labels.csv")
    parser.add_argument(
        "--val-test-primary",
        type=str,
        default="data/annotations/val_test_gpt120b_labels.csv",
    )
    parser.add_argument(
        "--val-test-secondary",
        type=str,
        default="data/annotations/val_test_qwen27b_labels.csv",
    )
    parser.add_argument(
        "--adjudications",
        type=str,
        default="configs/val_test_adjudications.json",
    )
    parser.add_argument("--out", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    ann_cfg = cfg.get("annotation", {})
    diag_dir = resolve_path(cfg["paths"]["diagnostics_dir"])
    out_csv = resolve_path(args.out or cfg["paths"]["annotations_csv"])

    build_unified_labels(
        train_csv=resolve_path(args.train_csv),
        val_test_primary_csv=resolve_path(args.val_test_primary),
        val_test_secondary_csv=resolve_path(args.val_test_secondary),
        adjudications_json=resolve_path(args.adjudications),
        out_labels_csv=out_csv,
        val_companies=list(ann_cfg.get("gold_val_companies", [])),
        test_companies=list(ann_cfg.get("gold_test_companies", [])),
        summary_json=diag_dir / "annotation_summary.json",
        summary_md=diag_dir / "annotation_summary.md",
    )


if __name__ == "__main__":
    main()
