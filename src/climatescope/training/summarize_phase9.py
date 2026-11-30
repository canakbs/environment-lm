"""Aggregate Phase 9 validation-only LR sweep, multi-seed, and ablation runs.

Scans `reports/runs/` strictly for validation runs (`test_split_accessed == False`)
and writes commit-safe summaries to:
  - reports/diagnostics/phase9_sweep_summary.json
  - reports/diagnostics/phase9_sweep_summary.md

Usage:
    python -m climatescope.training.summarize_phase9
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from climatescope.utils import get_logger, resolve_path

logger = get_logger(__name__)


def _mean_std(values: list[float]) -> dict[str, float]:
    mean_val = statistics.fmean(values)
    std_val = statistics.stdev(values) if len(values) > 1 else 0.0
    return {"mean": round(mean_val, 4), "std": round(std_val, 4)}


def _format_lr(lr: float) -> str:
    return f"{lr:.0e}".replace("e-0", "e-")


def load_phase9_val_runs(runs_dir: str | Path = "reports/runs") -> list[dict[str, Any]]:
    """Load all Transformer Phase 9 `val_metrics.json` records (excluding baselines/test)."""
    root = resolve_path(runs_dir)
    if not root.is_dir():
        return []
    records: list[dict[str, Any]] = []
    for path in sorted(root.rglob("val_metrics.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if "experiment_key" not in payload or "training_config" not in payload:
            # Skip non-Transformer Phase 7 baselines (E1/E2) here; they are kept separately.
            continue
        if payload.get("split") != "val":
            raise ValueError(f"Non-validation record encountered in Phase 9 summary: {path}")
        if payload.get("test_split_accessed", True):
            raise ValueError(f"Test split leakage flag set in Phase 9 record: {path}")

        tcfg = payload.get("training_config", {})
        val_metrics = payload.get("val_metrics", {})
        lr = float(tcfg.get("learning_rate", 0.0))
        max_len = int(tcfg.get("max_length", 512))
        epochs = int(tcfg.get("num_train_epochs", 0))
        records.append(
            {
                "path": str(path.relative_to(root)),
                "experiment_key": str(payload["experiment_key"]),
                "experiment_id": str(payload["experiment_id"]),
                "benchmark_experiment_id": str(
                    payload.get("benchmark_experiment_id", payload["experiment_id"])
                ),
                "base_model_name": str(payload.get("base_model_name", "")),
                "run_tag": str(payload.get("run_tag", "")),
                "seed": int(payload["seed"]),
                "learning_rate": lr,
                "learning_rate_label": _format_lr(lr) if lr > 0 else "unknown",
                "max_length": max_len,
                "num_train_epochs": epochs,
                "best_epoch": int(payload.get("best_epoch", 0)),
                "macro_f1": float(val_metrics["macro_f1"]),
                "recall": float(val_metrics["recall"]),
                "precision": float(val_metrics["precision"]),
                "f1_pos": float(val_metrics["f1_pos"]),
                "accuracy": float(val_metrics["accuracy"]),
                "pr_auc": float(val_metrics["pr_auc"]),
                "val_loss": float(val_metrics.get("loss", 0.0)),
                "val_threshold_analysis": payload.get("val_threshold_analysis", {}),
                "git_commit": str(payload.get("git_commit", "unknown")),
            }
        )
    return records


def build_phase9_summary(runs_dir: str | Path = "reports/runs") -> dict[str, Any]:
    """Compute LR sweep, multi-seed mean±std, and max_length ablation summaries."""
    root = resolve_path(runs_dir)
    records = load_phase9_val_runs(root)

    mlm_path = root / "E5_dapt_mlm" / "seed_42" / "mlm_metrics.json"
    dapt_summary = None
    if mlm_path.is_file():
        mlm = json.loads(mlm_path.read_text(encoding="utf-8"))
        dapt_summary = {
            "experiment_id": mlm.get("experiment_id", "E5_dapt_mlm"),
            "n_paragraphs": mlm.get("n_paragraphs"),
            "n_words": mlm.get("n_words"),
            "initial_eval_perplexity": mlm.get("initial_eval_perplexity"),
            "best_eval_perplexity": mlm.get("best_eval_perplexity"),
            "final_eval_perplexity": mlm.get("final_eval_perplexity"),
            "global_step": mlm.get("global_step"),
        }

    # Deduplicate identical (experiment_key, lr, max_length, num_train_epochs, seed)
    # preferring runs with a non-empty run_tag or newer git_commit.
    deduped: dict[tuple[str, float, int, int, int], dict[str, Any]] = {}
    for rec in records:
        key = (
            rec["experiment_key"],
            rec["learning_rate"],
            rec["max_length"],
            rec["num_train_epochs"],
            rec["seed"],
        )
        prev = deduped.get(key)
        if prev is None or (prev["git_commit"] == "unknown" and rec["git_commit"] != "unknown"):
            deduped[key] = rec
    clean_records = sorted(
        deduped.values(),
        key=lambda r: (
            r["experiment_key"],
            r["max_length"],
            r["learning_rate"],
            r["num_train_epochs"],
            r["seed"],
        ),
    )

    # 1. LR sweep summary (max_length=512, seed=42)
    lr_sweep_by_exp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in clean_records:
        if rec["max_length"] == 512 and rec["seed"] == 42:
            lr_sweep_by_exp[rec["experiment_key"]].append(rec)

    best_lr_per_experiment: dict[str, dict[str, Any]] = {}
    for exp_key, items in sorted(lr_sweep_by_exp.items()):
        winner = max(
            items,
            key=lambda r: (r["macro_f1"], r["recall"], r["pr_auc"]),
        )
        best_lr_per_experiment[exp_key] = {
            "experiment_id": winner["experiment_id"],
            "best_learning_rate": winner["learning_rate"],
            "best_learning_rate_label": winner["learning_rate_label"],
            "num_train_epochs": winner["num_train_epochs"],
            "best_epoch": winner["best_epoch"],
            "macro_f1": winner["macro_f1"],
            "recall": winner["recall"],
            "precision": winner["precision"],
            "pr_auc": winner["pr_auc"],
            "n_lrs_tested": len({r["learning_rate"] for r in items}),
        }

    # 2. Multi-seed groups (any config with >=2 distinct seeds)
    grouped: dict[tuple[str, str, float, int, int], list[dict[str, Any]]] = defaultdict(list)
    for rec in clean_records:
        gkey = (
            rec["experiment_key"],
            rec["experiment_id"],
            rec["learning_rate"],
            rec["max_length"],
            rec["num_train_epochs"],
        )
        grouped[gkey].append(rec)

    multiseed_summaries: list[dict[str, Any]] = []
    for (exp_key, exp_id, lr, max_len, epochs), group in sorted(grouped.items()):
        seeds = sorted({r["seed"] for r in group})
        if len(seeds) < 2:
            continue
        multiseed_summaries.append(
            {
                "experiment_key": exp_key,
                "experiment_id": exp_id,
                "learning_rate": lr,
                "learning_rate_label": _format_lr(lr),
                "max_length": max_len,
                "num_train_epochs": epochs,
                "seeds": seeds,
                "n_seeds": len(seeds),
                "macro_f1": _mean_std([r["macro_f1"] for r in group]),
                "recall": _mean_std([r["recall"] for r in group]),
                "precision": _mean_std([r["precision"] for r in group]),
                "f1_pos": _mean_std([r["f1_pos"] for r in group]),
                "pr_auc": _mean_std([r["pr_auc"] for r in group]),
            }
        )
    multiseed_summaries.sort(
        key=lambda row: (row["macro_f1"]["mean"], row["recall"]["mean"]),
        reverse=True,
    )

    # 3. Max-length ablation (experiments having both 256 and 512 at same LR/epochs)
    by_exp_lr: dict[tuple[str, float, int], dict[int, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for rec in clean_records:
        by_exp_lr[(rec["experiment_key"], rec["learning_rate"], rec["num_train_epochs"])][
            rec["max_length"]
        ].append(rec)

    max_length_ablations: list[dict[str, Any]] = []
    for (exp_key, lr, epochs), len_map in sorted(by_exp_lr.items()):
        if len(len_map) >= 2:
            entry: dict[str, Any] = {
                "experiment_key": exp_key,
                "learning_rate": lr,
                "learning_rate_label": _format_lr(lr),
                "num_train_epochs": epochs,
                "lengths": {},
            }
            for length, items in sorted(len_map.items()):
                entry["lengths"][str(length)] = {
                    "seeds": sorted(r["seed"] for r in items),
                    "macro_f1": _mean_std([r["macro_f1"] for r in items]),
                    "recall": _mean_std([r["recall"] for r in items]),
                    "precision": _mean_std([r["precision"] for r in items]),
                    "pr_auc": _mean_std([r["pr_auc"] for r in items]),
                }
            max_length_ablations.append(entry)

    overall_best_val = None
    if multiseed_summaries:
        overall_best_val = {
            "source": "multiseed_val_mean",
            **multiseed_summaries[0],
        }
    elif best_lr_per_experiment:
        top_key = max(
            best_lr_per_experiment,
            key=lambda k: (
                best_lr_per_experiment[k]["macro_f1"],
                best_lr_per_experiment[k]["recall"],
            ),
        )
        overall_best_val = {
            "source": "single_seed_val",
            "experiment_key": top_key,
            **best_lr_per_experiment[top_key],
        }

    return {
        "split": "val",
        "test_split_accessed": False,
        "n_val_runs_loaded": len(clean_records),
        "dapt_mlm": dapt_summary,
        "best_lr_per_experiment": best_lr_per_experiment,
        "lr_sweep_runs": {k: v for k, v in sorted(lr_sweep_by_exp.items())},
        "multiseed_summaries": multiseed_summaries,
        "max_length_ablations": max_length_ablations,
        "overall_best_val": overall_best_val,
    }


def render_markdown_summary(summary: dict[str, Any]) -> str:
    """Format the Phase 9 validation summary into a readable Markdown report."""
    lines = [
        "# ClimateScope — Phase 9 Validation Sweep & Multi-Seed Summary",
        "",
        "> Strictly validation-only (`n=118`, `Phillips 66` + `Triple Flag Precious Metals`). "
        "Sacred test split was **not** accessed (`test_split_accessed: false`).",
        "",
    ]

    dapt = summary.get("dapt_mlm")
    if dapt:
        lines.extend(
            [
                "## 1. Train-Only Mini-DAPT (MLM)",
                f"- Corpus: `{dapt['n_paragraphs']}` paragraphs (`{dapt['n_words']}` words, 8 train companies only)",
                f"- Eval Perplexity: `{dapt['initial_eval_perplexity']:.4f}` → **`{dapt['best_eval_perplexity']:.4f}`**",
                "",
            ]
        )

    lines.append("## 2. Validation Learning-Rate Sweep (`seed=42`, `max_length=512`)")
    lines.append("")
    lr_runs = summary.get("lr_sweep_runs", {})
    if lr_runs:
        lines.append(
            "| Experiment | LR | Epochs | Best Ep | Macro F1 | Recall (1) | Precision (1) | PR-AUC | Val Loss |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for exp_key, items in sorted(lr_runs.items()):
            for rec in items:
                lines.append(
                    f"| `{exp_key}` ({rec['experiment_id']}) | `{rec['learning_rate_label']}` | "
                    f"{rec['num_train_epochs']} | {rec['best_epoch']} | **{rec['macro_f1']:.4f}** | "
                    f"{rec['recall']:.4f} | {rec['precision']:.4f} | {rec['pr_auc']:.4f} | {rec['val_loss']:.4f} |"
                )
        lines.append("")
    else:
        lines.append("_No LR sweep validation runs found yet._\n")

    best_lrs = summary.get("best_lr_per_experiment", {})
    if best_lrs:
        lines.append("### Best Validation LR per Model")
        lines.append("")
        for exp_key, info in sorted(best_lrs.items()):
            lines.append(
                f"- **`{exp_key}`** (`{info['experiment_id']}`): best LR = **`{info['best_learning_rate_label']}`** "
                f"(`macro_f1={info['macro_f1']:.4f}`, `recall={info['recall']:.4f}`, `precision={info['precision']:.4f}`, "
                f"`pr_auc={info['pr_auc']:.4f}`, tested `{info['n_lrs_tested']}` LR values)"
            )
        lines.append("")

    lines.append("## 3. Multi-Seed Validation Confirmation (`mean ± std`)")
    lines.append("")
    ms_rows = summary.get("multiseed_summaries", [])
    if ms_rows:
        lines.append(
            "| Experiment | LR | Max Len | Seeds | Macro F1 | Recall (1) | Precision (1) | PR-AUC |"
        )
        lines.append("|---|---:|---:|---|---:|---:|---:|---:|")
        for row in ms_rows:
            seed_str = ", ".join(str(s) for s in row["seeds"])
            lines.append(
                f"| `{row['experiment_key']}` | `{row['learning_rate_label']}` | {row['max_length']} | "
                f"{seed_str} | **{row['macro_f1']['mean']:.4f} ± {row['macro_f1']['std']:.4f}** | "
                f"{row['recall']['mean']:.4f} ± {row['recall']['std']:.4f} | "
                f"{row['precision']['mean']:.4f} ± {row['precision']['std']:.4f} | "
                f"{row['pr_auc']['mean']:.4f} ± {row['pr_auc']['std']:.4f} |"
            )
        lines.append("")
    else:
        lines.append("_No multi-seed runs (>=2 seeds) recorded yet._\n")

    ablations = summary.get("max_length_ablations", [])
    if ablations:
        lines.append("## 4. Context Length Ablation (`max_length`: 256 vs 512)")
        lines.append("")
        lines.append("| Experiment | LR | Max Len | Seeds | Macro F1 | Recall (1) | Precision (1) | PR-AUC |")
        lines.append("|---|---:|---:|---|---:|---:|---:|---:|")
        for item in ablations:
            for length, stats in item["lengths"].items():
                seed_str = ", ".join(str(s) for s in stats["seeds"])
                lines.append(
                    f"| `{item['experiment_key']}` | `{item['learning_rate_label']}` | {length} | "
                    f"{seed_str} | {stats['macro_f1']['mean']:.4f} ± {stats['macro_f1']['std']:.4f} | "
                    f"{stats['recall']['mean']:.4f} ± {stats['recall']['std']:.4f} | "
                    f"{stats['precision']['mean']:.4f} ± {stats['precision']['std']:.4f} | "
                    f"{stats['pr_auc']['mean']:.4f} ± {stats['pr_auc']['std']:.4f} |"
                )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def write_phase9_summary(
    runs_dir: str | Path = "reports/runs",
    out_json: str | Path = "reports/diagnostics/phase9_sweep_summary.json",
    out_md: str | Path = "reports/diagnostics/phase9_sweep_summary.md",
) -> dict[str, Any]:
    summary = build_phase9_summary(runs_dir)
    json_path = resolve_path(out_json)
    md_path = resolve_path(out_md)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md_text = render_markdown_summary(summary)
    md_path.write_text(md_text, encoding="utf-8")
    logger.info("Phase 9 validation summary written to %s and %s", json_path, md_path)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", default="reports/runs")
    parser.add_argument("--out-json", default="reports/diagnostics/phase9_sweep_summary.json")
    parser.add_argument("--out-md", default="reports/diagnostics/phase9_sweep_summary.md")
    args = parser.parse_args()
    summary = write_phase9_summary(
        runs_dir=args.runs_dir,
        out_json=args.out_json,
        out_md=args.out_md,
    )
    print(render_markdown_summary(summary))


if __name__ == "__main__":
    main()
