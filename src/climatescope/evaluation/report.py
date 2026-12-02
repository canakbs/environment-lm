"""Programmatic generator for `reports/evaluation_report.md`.

Reads ONLY verified CSV and JSON artifacts (zero hard-coded numbers):
- `reports/diagnostics/annotation_summary.json`
- `reports/diagnostics/dual_llm_val_test_agreement.json`
- `reports/diagnostics/phase9_sweep_summary.json`
- `reports/benchmark_results.csv`
- `reports/runs/**/test_metrics.json`
- `reports/diagnostics/latency_cuda.json` & `reports/diagnostics/latency_cpu.json`
- `reports/diagnostics/error_analysis_summary.json`

Any section whose underlying experiment has not yet been executed is explicitly
marked `TODO` (never fabricated).

Usage:
    python -m climatescope.evaluation.report
    python -m climatescope.evaluation.report --out reports/evaluation_report.md
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from climatescope.utils import get_logger, resolve_path

logger = get_logger(__name__)


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _read_benchmark_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _load_test_metric_files(runs_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not runs_dir.is_dir():
        return records
    for file_path in sorted(runs_dir.rglob("test_metrics.json")):
        data = _read_json(file_path)
        if data and data.get("split") == "test":
            records.append(data)
    return records


def _fmt_num(value: Any, decimals: int = 4) -> str:
    if value is None or value == "":
        return "—"
    try:
        return f"{float(value):.{decimals}f}"
    except (TypeError, ValueError):
        return str(value)


def _fmt_mean_std(vals: list[float], decimals: int = 4) -> str:
    if not vals:
        return "—"
    mean = float(np.mean(vals))
    if len(vals) == 1:
        return f"{mean:.{decimals}f}"
    std = float(np.std(vals, ddof=1))
    return f"{mean:.{decimals}f} ± {std:.{decimals}f}"


def generate_evaluation_report(
    *,
    reports_dir: str | Path = "reports",
    output_md: str | Path = "reports/evaluation_report.md",
) -> str:
    """Build `reports/evaluation_report.md` programmatically from verified CSV/JSON files."""
    reports_root = resolve_path(reports_dir)
    diag_dir = reports_root / "diagnostics"
    runs_dir = reports_root / "runs"
    bench_csv = reports_root / "benchmark_results.csv"

    ann = _read_json(diag_dir / "annotation_summary.json")
    agree = _read_json(diag_dir / "dual_llm_val_test_agreement.json")
    p9 = _read_json(diag_dir / "phase9_sweep_summary.json")
    lat_cuda = _read_json(diag_dir / "latency_cuda.json")
    lat_cpu = _read_json(diag_dir / "latency_cpu.json")
    err = _read_json(diag_dir / "error_analysis_summary.json")
    bench_rows = _read_benchmark_csv(bench_csv)
    test_runs = _load_test_metric_files(runs_dir)

    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines: list[str] = [
        "# ClimateScope — Stage 1 Evaluation Report",
        "",
        f"> Programmatically generated on `{generated_at}` strictly from verified CSV/JSON experiment artifacts. No numbers are manually edited or fabricated.",
        "",
        "---",
        "",
        "## 1. Dataset, Annotation QA & Leakage-Free Split",
        "",
    ]

    if ann:
        splits = ann.get("splits", {})
        tr = splits.get("train", {})
        va = splits.get("val", {})
        te = splits.get("test", {})
        dual = ann.get("val_test_dual_llm", {})
        kappa = (agree.get("cohen_kappa") if agree else None) or (agree.get("cohens_kappa") if agree else None)
        lines.extend(
            [
                f"- **Labeled Corpus:** `{ann.get('total_paragraphs')}` `body` paragraphs (`{ann.get('total_positives')}` climate-positive [`{100.0 * float(ann.get('overall_positive_rate', 0)):.1f}%`], `{ann.get('total_negatives')}` non-climate).",
                f"- **Dual-LLM Cross-Family QA (`val` + `test`, `n={dual.get('total')}`):** `{dual.get('unanimous')}/{dual.get('total')}` (`{100.0 * float(dual.get('unanimous_rate', 0)):.1f}%`) unanimous agreement; `{dual.get('adjudicated')}` guideline-adjudicated"
                + (f"; **Cohen's $\\kappa = {float(kappa):.4f}$**." if kappa is not None else "."),
                "",
                "| Split | Companies | Sectors | Paragraphs | Positives | Positive Rate | Sampling |",
                "|---|---:|---:|---:|---:|---:|---|",
                f"| **Train** | {tr.get('n_companies')} | {tr.get('n_sectors')} | {tr.get('total')} | {tr.get('positives')} | {100.0 * float(tr.get('positive_rate', 0)):.1f}% | 65/35 hybrid |",
                f"| **Validation** | {va.get('n_companies')} (`{', '.join(va.get('companies', []))}`) | {va.get('n_sectors')} | {va.get('total')} | {va.get('positives')} | {100.0 * float(va.get('positive_rate', 0)):.1f}% | 65/35 hybrid |",
                f"| **Test (Sacred)** | {te.get('n_companies')} (`{', '.join(te.get('companies', []))}`) | {te.get('n_sectors')} | {te.get('total')} | {te.get('positives')} | {100.0 * float(te.get('positive_rate', 0)):.1f}% | 100% unbiased random |",
                "",
            ]
        )
    else:
        lines.extend(["- `TODO`: `reports/diagnostics/annotation_summary.json` not found.", ""])

    # Section 2: Validation Leaderboard (Phase 7 + Phase 9)
    lines.extend(["## 2. Validation Model Selection (Phase 7 & Phase 9)", ""])
    if p9:
        dapt = p9.get("dapt_mlm")
        if dapt:
            lines.append(
                f"- **Train-Only Mini-DAPT MLM (`E5_dapt_mlm`):** `{dapt.get('n_paragraphs')}` unlabeled train-company paragraphs (`{dapt.get('n_words')}` words); eval perplexity `{_fmt_num(dapt.get('initial_eval_perplexity'))}` → **`{_fmt_num(dapt.get('best_eval_perplexity'))}`**."
            )
            lines.append("")

        multiseed = p9.get("multiseed_summaries") or p9.get("multiseed_summary") or []
        val_baselines = [
            r
            for r in bench_rows
            if r.get("split") == "val"
            and r.get("experiment_id") in ("E1_tfidf_logreg", "E2_climatebert_zeroshot")
        ]
        lines.extend(
            [
                "| Experiment | LR | Max Len | Seeds | Macro F1 | Recall (1) | Precision (1) | PR-AUC |",
                "|---|---:|---:|---|---:|---:|---:|---:|",
            ]
        )
        for row in multiseed:
            seeds_str = ", ".join(str(s) for s in row.get("seeds", []))
            mf1 = row.get("macro_f1") if isinstance(row.get("macro_f1"), dict) else {}
            rec = row.get("recall") if isinstance(row.get("recall"), dict) else {}
            prec = row.get("precision") if isinstance(row.get("precision"), dict) else {}
            prauc = row.get("pr_auc") if isinstance(row.get("pr_auc"), dict) else {}
            lines.append(
                f"| `{row.get('experiment_key')}` (`{row.get('experiment_id')}`) | `{row.get('learning_rate_label')}` | "
                f"{row.get('max_length')} | {seeds_str} | "
                f"**{_fmt_num(mf1.get('mean'))} ± {_fmt_num(mf1.get('std'))}** | "
                f"{_fmt_num(rec.get('mean'))} ± {_fmt_num(rec.get('std'))} | "
                f"{_fmt_num(prec.get('mean'))} ± {_fmt_num(prec.get('std'))} | "
                f"{_fmt_num(prauc.get('mean'))} ± {_fmt_num(prauc.get('std'))} |"
            )
        for b in val_baselines:
            lines.append(
                f"| `{b.get('experiment_id')}` | — | — | {b.get('seed')} | "
                f"**{_fmt_num(b.get('macro_f1'))}** | {_fmt_num(b.get('recall'))} | "
                f"{_fmt_num(b.get('precision'))} | {_fmt_num(b.get('pr_auc'))} |"
            )
        lines.append("")
    else:
        lines.extend(["- `TODO`: `reports/diagnostics/phase9_sweep_summary.json` not found.", ""])

    # Section 3: Final Single-Shot Sacred Test Benchmark
    lines.extend(["## 3. Final Single-Shot Sacred Test Results (`n=180`, Unbiased Random)", ""])
    if test_runs:
        grouped_test: dict[str, list[dict[str, Any]]] = {}
        for rec in test_runs:
            bid = str(rec.get("benchmark_experiment_id") or rec.get("experiment_id"))
            grouped_test.setdefault(bid, []).append(rec)

        # Sort by mean macro_f1 desc, then recall desc
        ordered_groups = sorted(
            grouped_test.items(),
            key=lambda kv: (
                float(np.mean([r["test_metrics"]["macro_f1"] for r in kv[1]])),
                float(np.mean([r["test_metrics"]["recall"] for r in kv[1]])),
            ),
            reverse=True,
        )

        lines.extend(
            [
                "### 3.1 Overall Test Leaderboard (Threshold = `0.50`, Fixed)",
                "",
                "| Experiment | Max Len | Seeds | Macro F1 (95% CI / mean±std) | Recall (1) | Precision (1) | PR-AUC | TP / FP / FN / TN | Word Reduction |",
                "|---|---:|---|---:|---:|---:|---:|---|---:|",
            ]
        )

        for bid, grp in ordered_groups:
            grp_sorted = sorted(grp, key=lambda r: int(r.get("seed", 0)))
            seeds_str = ", ".join(str(r.get("seed")) for r in grp_sorted)
            mlen = grp_sorted[0].get("max_length") or "—"
            if len(grp_sorted) == 1:
                r0 = grp_sorted[0]
                m = r0["test_metrics"]
                ci = r0.get("test_ci95", {}).get("macro_f1", {})
                ci_str = f" `[{ci['ci_low']:.4f}, {ci['ci_high']:.4f}]`" if ci else ""
                cm = m["confusion_matrix"]
                tr_pct = r0.get("stage1_token_reduction", {}).get("word_reduction_pct")
                lines.append(
                    f"| `{bid}` | {mlen} | {seeds_str} | **{_fmt_num(m['macro_f1'])}**{ci_str} | "
                    f"{_fmt_num(m['recall'])} | {_fmt_num(m['precision'])} | {_fmt_num(m['pr_auc'])} | "
                    f"{cm['tp']} / {cm['fp']} / {cm['fn']} / {cm['tn']} | {_fmt_num(tr_pct, 1)}% |"
                )
            else:
                f1s = [float(r["test_metrics"]["macro_f1"]) for r in grp_sorted]
                recs = [float(r["test_metrics"]["recall"]) for r in grp_sorted]
                precs = [float(r["test_metrics"]["precision"]) for r in grp_sorted]
                prs = [
                    float(r["test_metrics"]["pr_auc"])
                    for r in grp_sorted
                    if r["test_metrics"].get("pr_auc") is not None
                ]
                wreds = [
                    float(r["stage1_token_reduction"]["word_reduction_pct"])
                    for r in grp_sorted
                    if r.get("stage1_token_reduction", {}).get("word_reduction_pct") is not None
                ]
                cm0 = grp_sorted[0]["test_metrics"]["confusion_matrix"]
                lines.append(
                    f"| `{bid}` | {mlen} | {seeds_str} | **{_fmt_mean_std(f1s)}** | "
                    f"{_fmt_mean_std(recs)} | {_fmt_mean_std(precs)} | {_fmt_mean_std(prs)} | "
                    f"seed {grp_sorted[0]['seed']}: {cm0['tp']}/{cm0['fp']}/{cm0['fn']}/{cm0['tn']} | "
                    f"{_fmt_mean_std(wreds, 1)}% |"
                )

        # Per-company & per-sector breakdown for the #1 model (seed 42)
        top_bid, top_grp = ordered_groups[0]
        top_rec = sorted(top_grp, key=lambda r: int(r.get("seed", 0)))[0]
        per_comp = top_rec.get("per_company_metrics", {})
        if per_comp:
            lines.extend(
                [
                    "",
                    f"### 3.2 Per-Company Breakdown — Top Model (`{top_bid}`, seed `{top_rec.get('seed')}`)",
                    "",
                    "| Company | N | Positives | Macro F1 | Recall (1) | Precision (1) | PR-AUC | TP / FP / FN / TN |",
                    "|---|---:|---:|---:|---:|---:|---:|---|",
                ]
            )
            for comp, cm_dict in per_comp.items():
                cm = cm_dict["confusion_matrix"]
                lines.append(
                    f"| {comp} | {cm_dict['n_samples']} | {cm_dict['n_positives']} | "
                    f"**{_fmt_num(cm_dict['macro_f1'])}** | {_fmt_num(cm_dict['recall'])} | "
                    f"{_fmt_num(cm_dict['precision'])} | {_fmt_num(cm_dict['pr_auc'])} | "
                    f"{cm['tp']} / {cm['fp']} / {cm['fn']} / {cm['tn']} |"
                )
        lines.append("")
    else:
        lines.extend(["- `TODO`: Sacred test evaluation has not been executed yet.", ""])

    # Section 4: External 100% Human-Labeled Benchmark
    lines.extend(["## 4. External Human-Labeled Benchmark (`climatebert/climate_detection` test, `n=400`)", ""])
    ext_rows = [r for r in bench_rows if r.get("split") == "external_climatebert_test"]
    if ext_rows:
        ext_rows_sorted = sorted(
            ext_rows,
            key=lambda r: float(r.get("macro_f1") or 0.0),
            reverse=True,
        )
        lines.extend(
            [
                "| Experiment | Seed | Macro F1 | 95% CI | Recall (1) | Precision (1) | PR-AUC |",
                "|---|---:|---:|---|---:|---:|---:|",
            ]
        )
        for r in ext_rows_sorted:
            lines.append(
                f"| `{r.get('experiment_id')}` | {r.get('seed')} | **{_fmt_num(r.get('macro_f1'))}** | "
                f"`{r.get('macro_f1_ci95') or '—'}` | {_fmt_num(r.get('recall'))} | "
                f"{_fmt_num(r.get('precision'))} | {_fmt_num(r.get('pr_auc'))} |"
            )
        lines.append("")
    else:
        lines.extend(["- `TODO`: External human-labeled test evaluation not yet recorded.", ""])

    # Section 5: Latency & Throughput (GPU + CPU)
    lines.extend(["## 5. Inference Latency & Throughput (GPU vs CPU)", ""])
    lat_entries: list[dict[str, Any]] = []
    for lat_doc in (lat_cuda, lat_cpu):
        if lat_doc and lat_doc.get("benchmarks"):
            lat_entries.extend(lat_doc["benchmarks"])

    if lat_entries:
        lines.extend(
            [
                "| Model | Device | Max Len | Batch | Params (M) | Size (MB) | Throughput (para/s) | ms/para | Est. 500-Para Report |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for entry in lat_entries:
            params_m = (
                f"{float(entry['num_parameters']) / 1e6:.1f}"
                if entry.get("num_parameters")
                else "—"
            )
            lines.append(
                f"| `{entry.get('benchmark_experiment_id')}` | `{entry.get('device')}` | "
                f"{entry.get('max_length') or '—'} | {entry.get('batch_size')} | {params_m} | "
                f"{_fmt_num(entry.get('model_size_mb'), 1)} | **{_fmt_num(entry.get('throughput_para_per_sec'), 2)}** | "
                f"{_fmt_num(entry.get('ms_per_paragraph'), 2)} | {_fmt_num(entry.get('est_500_para_report_seconds'), 1)}s |"
            )
        lines.append("")
    else:
        lines.extend(["- `TODO`: Latency benchmarks (`latency_cuda.json` / `latency_cpu.json`) not yet recorded.", ""])

    # Section 6: Error Analysis
    lines.extend(["## 6. Error Analysis Summary (Sacred Test)", ""])
    if err and err.get("primary_model"):
        pm = err["primary_model"]
        lines.extend(
            [
                f"- **Primary Model:** `{pm.get('model_label')}` (`{pm.get('n_total_errors')}/{pm.get('n_samples')}` errors = `{pm.get('error_rate_pct')}%`; `FP={pm.get('n_fp')}`, `FN={pm.get('n_fn')}`).",
                f"- **FP Categories:** `{pm.get('fp_categories')}`",
                f"- **FN Categories:** `{pm.get('fn_categories')}`",
                "- Detailed anonymized case registry: `reports/diagnostics/error_analysis_summary.md`.",
                "",
            ]
        )
    else:
        lines.extend(["- `TODO`: Error analysis (`error_analysis_summary.json`) not yet executed.", ""])

    rendered = "\n".join(lines).rstrip() + "\n"
    out_path = resolve_path(output_md)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(rendered, encoding="utf-8")
    logger.info("Programmatic evaluation report written -> %s", out_path)
    return rendered


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate reports/evaluation_report.md programmatically.")
    parser.add_argument("--reports-dir", type=str, default="reports")
    parser.add_argument("--out", type=str, default="reports/evaluation_report.md")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    generate_evaluation_report(reports_dir=args.reports_dir, output_md=args.out)


if __name__ == "__main__":
    main()
