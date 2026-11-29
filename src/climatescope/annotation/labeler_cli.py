"""Blind terminal annotation CLI for ClimateScope (Phase 4 & Phase 5).

Key design guarantees:
  - Strictly blind: NEVER displays model predictions, sampling_source, or
    matched_keywords. Company/sector/page metadata is also hidden by default
    (opt-in via `--show-meta`) to prevent company-level bias.
  - Crash-safe immediate persistence: atomically writes `labels.csv` after
    every single judgment so progress is never lost on Ctrl+C or exit.
  - Full resume support, single-step undo (`b`), skip/ambiguous queue (`s`),
    optional notes (`n`), and inline guideline cheat sheet (`g`).
  - Reusable for Phase 5 10% re-annotation agreement checks by passing custom
    `--pool` and `--out` CSV paths.

Usage:
    python -m climatescope.annotation.labeler_cli
    python -m climatescope.annotation.labeler_cli --review-skipped
    python -m climatescope.annotation.labeler_cli --pool data/annotations/relabel_pool.csv --out data/annotations/relabel_labels.csv
"""

from __future__ import annotations

import argparse
import csv
import os
import tempfile
import textwrap
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from climatescope.utils import get_logger, load_config, resolve_path

logger = get_logger(__name__)

VALID_LABELS = frozenset({"0", "1", "skip"})

LABEL_COLUMNS: list[str] = [
    "paragraph_id",
    "document_id",
    "company",
    "sector",
    "report_year",
    "page",
    "n_words",
    "sampling_source",
    "sampling_stratum",
    "label",
    "note",
    "labeled_at_utc",
    "text",
]

GUIDELINE_CHEAT_SHEET = """\
--- ClimateScope Quick Guideline Reference (see docs/annotation_guideline.md) ---
[1] CLIMATE-RELATED:
  * GHG emissions (CO2, CO2e, CH4/methane, Scope 1/2/3, carbon footprint/intensity)
  * Net-zero / decarbonization targets, SBTi, Paris Agreement, CCS/CCUS, carbon credits/pricing
  * Renewable / clean energy transition (solar, wind, green H2, electrification, coal phase-out)
  * Physical/transition climate risks, climate adaptation/resilience, TCFD / ISSB S2 / CDP Climate
[0] NOT CLIMATE-RELATED:
  * Water, waste, plastic packaging, recycling, tailings, biodiversity WITHOUT explicit GHG/climate link
  * Local air pollutants (NOx, SOx, PM, VOCs), spills, generic HSE compliance
  * Generic ESG/sustainability boilerplate with no climate substance
  * Routine oil/gas/coal/mining operations, financial, social, DEI, safety, governance text
[s] SKIP: only for garbled extraction or truly unresolvable fragments (<2%).
--------------------------------------------------------------------------------"""


def load_pool_rows(pool_csv: Path) -> list[dict[str, str]]:
    """Read the annotation pool CSV and validate required columns."""
    if not pool_csv.is_file():
        raise FileNotFoundError(
            f"Annotation pool not found at {pool_csv}. Run `python -m climatescope.annotation.sampler` first."
        )
    with pool_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"Annotation pool CSV is empty: {pool_csv}")
        missing = {"paragraph_id", "text"} - set(reader.fieldnames)
        if missing:
            raise ValueError(f"Annotation pool CSV missing columns: {sorted(missing)}")
        rows = list(reader)
    return rows


def load_existing_labels(labels_csv: Path) -> dict[str, dict[str, str]]:
    """Load already-saved labels keyed by `paragraph_id` for resume support."""
    if not labels_csv.is_file():
        return {}
    labels_by_id: dict[str, dict[str, str]] = {}
    with labels_csv.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            pid = row.get("paragraph_id", "").strip()
            if pid:
                labels_by_id[pid] = dict(row)
    return labels_by_id


def save_labels_atomic(
    labels_csv: Path,
    pool_order: list[str],
    labels_by_id: dict[str, dict[str, str]],
) -> None:
    """Atomically write labels in deterministic pool order via temp file + os.replace."""
    labels_csv.parent.mkdir(parents=True, exist_ok=True)
    ordered_ids = [pid for pid in pool_order if pid in labels_by_id]
    # Preserve any extra labeled IDs not in the current pool order (e.g., if pool changed).
    seen = set(ordered_ids)
    extra_ids = [pid for pid in labels_by_id if pid not in seen]

    fd, tmp_name = tempfile.mkstemp(
        prefix=".labels_tmp_",
        suffix=".csv",
        dir=str(labels_csv.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=LABEL_COLUMNS, extrasaction="ignore")
            writer.writeheader()
            for pid in ordered_ids + extra_ids:
                row = labels_by_id[pid]
                writer.writerow({col: row.get(col, "") for col in LABEL_COLUMNS})
        os.replace(tmp_path, labels_csv)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def build_label_record(
    pool_row: dict[str, str],
    label: str,
    note: str = "",
) -> dict[str, str]:
    """Construct a complete persisted label record from a pool row and human label."""
    if label not in VALID_LABELS:
        raise ValueError(f"Invalid label {label!r}; expected one of {sorted(VALID_LABELS)}")
    return {
        "paragraph_id": pool_row.get("paragraph_id", ""),
        "document_id": pool_row.get("document_id", ""),
        "company": pool_row.get("company", ""),
        "sector": pool_row.get("sector", ""),
        "report_year": pool_row.get("report_year", ""),
        "page": pool_row.get("page", ""),
        "n_words": pool_row.get("n_words", ""),
        "sampling_source": pool_row.get("sampling_source", ""),
        "sampling_stratum": pool_row.get("sampling_stratum", ""),
        "label": label,
        "note": note.strip(),
        "labeled_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "text": pool_row.get("text", ""),
    }


def compute_progress_stats(
    pool_rows: list[dict[str, str]],
    labels_by_id: dict[str, dict[str, str]],
) -> dict[str, int]:
    """Return counts of total, labeled (0/1), skipped, and remaining paragraphs."""
    pool_ids = {r["paragraph_id"] for r in pool_rows}
    n_one = 0
    n_zero = 0
    n_skip = 0
    for pid in pool_ids:
        rec = labels_by_id.get(pid)
        if rec is None:
            continue
        lbl = rec.get("label", "")
        if lbl == "1":
            n_one += 1
        elif lbl == "0":
            n_zero += 1
        elif lbl == "skip":
            n_skip += 1
    n_done = n_one + n_zero + n_skip
    return {
        "total": len(pool_rows),
        "labeled_1": n_one,
        "labeled_0": n_zero,
        "skipped": n_skip,
        "done": n_done,
        "remaining": len(pool_rows) - n_done,
    }


def format_paragraph_card(
    row: dict[str, str],
    queue_pos: int,
    queue_len: int,
    stats: dict[str, int],
    current_note: str = "",
    previous_label: str | None = None,
    show_meta: bool = False,
    wrap_width: int = 88,
) -> str:
    """Render a blind paragraph prompt card (never displays predictions or sampling info)."""
    bar = "=" * wrap_width
    thin = "-" * wrap_width
    header = (
        f"Item {queue_pos}/{queue_len} | "
        f"Overall: {stats['done']}/{stats['total']} "
        f"(1={stats['labeled_1']}, 0={stats['labeled_0']}, skip={stats['skipped']}, "
        f"left={stats['remaining']})"
    )

    lines = ["", bar, header]
    if show_meta:
        lines.append(
            f"Meta: {row.get('company', '?')} | {row.get('sector', '?')} | "
            f"p.{row.get('page', '?')} | {row.get('n_words', '?')} words"
        )
    else:
        lines.append(f"Words: {row.get('n_words', '?')} | Mode: BLIND (metadata hidden)")

    if previous_label is not None:
        lines.append(f"Current saved label: [{previous_label}] (revising)")
    if current_note:
        lines.append(f"Note: {current_note}")

    lines.append(thin)
    wrapped = textwrap.fill(row.get("text", "").strip(), width=wrap_width)
    lines.append(wrapped)
    lines.append(thin)
    lines.append("[1] Climate  [0] Not climate  [s] Skip  [b] Back  [n] Note  [g] Guide  [q] Quit")
    return "\n".join(lines)


def run_labeler(
    pool_csv: Path,
    labels_csv: Path,
    review_skipped: bool = False,
    show_meta: bool = False,
    wrap_width: int = 88,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], Any] = print,
) -> dict[str, int]:
    """Run an interactive blind annotation session with immediate atomic saving."""
    pool_rows = load_pool_rows(pool_csv)
    pool_order = [r["paragraph_id"] for r in pool_rows]
    labels_by_id = load_existing_labels(labels_csv)

    if review_skipped:
        queue = [
            r for r in pool_rows
            if labels_by_id.get(r["paragraph_id"], {}).get("label") == "skip"
        ]
    else:
        queue = [r for r in pool_rows if r["paragraph_id"] not in labels_by_id]

    if not queue:
        stats = compute_progress_stats(pool_rows, labels_by_id)
        mode_msg = "skipped paragraphs to review" if review_skipped else "unlabeled paragraphs remaining"
        output_fn(
            f"No {mode_msg}. Summary -> total={stats['total']}, "
            f"1={stats['labeled_1']}, 0={stats['labeled_0']}, skip={stats['skipped']}."
        )
        return stats

    output_fn(
        f"ClimateScope Blind Labeler | Queue: {len(queue)} items | "
        f"Saving immediately to: {labels_csv}"
    )

    idx = 0
    pending_notes: dict[str, str] = {}

    while 0 <= idx < len(queue):
        row = queue[idx]
        pid = row["paragraph_id"]
        existing = labels_by_id.get(pid)
        current_note = pending_notes.get(pid, existing.get("note", "") if existing else "")
        prev_label = existing.get("label") if existing else None
        stats = compute_progress_stats(pool_rows, labels_by_id)

        output_fn(
            format_paragraph_card(
                row=row,
                queue_pos=idx + 1,
                queue_len=len(queue),
                stats=stats,
                current_note=current_note,
                previous_label=prev_label,
                show_meta=show_meta,
                wrap_width=wrap_width,
            )
        )

        try:
            raw_cmd = input_fn("Label [1/0/s/b/n/g/q]: ")
        except (EOFError, KeyboardInterrupt):
            output_fn("\nSession interrupted. All prior labels are safely saved.")
            break

        cmd = raw_cmd.strip()
        cmd_lower = cmd.lower()

        if cmd_lower in ("1", "0", "s"):
            label_val = "skip" if cmd_lower == "s" else cmd_lower
            labels_by_id[pid] = build_label_record(pool_row=row, label=label_val, note=current_note)
            save_labels_atomic(labels_csv=labels_csv, pool_order=pool_order, labels_by_id=labels_by_id)
            idx += 1
        elif cmd_lower == "b":
            if idx == 0:
                output_fn("Already at the first item in this session.")
            else:
                idx -= 1
        elif cmd_lower == "n" or cmd_lower.startswith("n "):
            inline_note = cmd[2:].strip() if len(cmd) > 2 else ""
            if inline_note:
                pending_notes[pid] = inline_note
                output_fn(f"Note saved for this item: {inline_note}")
            else:
                try:
                    note_text = input_fn("Enter note (empty to clear): ").strip()
                except (EOFError, KeyboardInterrupt):
                    output_fn("\nNote cancelled.")
                    continue
                pending_notes[pid] = note_text
                output_fn("Note updated." if note_text else "Note cleared.")
        elif cmd_lower in ("g", "?", "h", "help"):
            output_fn(GUIDELINE_CHEAT_SHEET)
        elif cmd_lower == "q":
            output_fn("Exiting labeling session. All labels have been saved.")
            break
        else:
            output_fn(
                f"Unrecognized input {cmd!r}. Use 1, 0, s (skip), b (back), n (note), g (guide), or q (quit)."
            )

    final_stats = compute_progress_stats(pool_rows, labels_by_id)
    output_fn(
        f"\nSession Summary -> total={final_stats['total']} | "
        f"climate(1)={final_stats['labeled_1']} | not_climate(0)={final_stats['labeled_0']} | "
        f"skipped={final_stats['skipped']} | remaining={final_stats['remaining']}"
    )
    return final_stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Blind terminal labeling CLI for ClimateScope paragraphs."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/data.yaml",
        help="Path to data YAML config (default: configs/data.yaml).",
    )
    parser.add_argument(
        "--pool",
        type=str,
        default=None,
        help="Override path to annotation pool CSV (default: from config).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Override path to output labels CSV (default: from config).",
    )
    parser.add_argument(
        "--review-skipped",
        action="store_true",
        help="Revisit paragraphs previously marked as `skip`.",
    )
    parser.add_argument(
        "--show-meta",
        action="store_true",
        help="Show company/sector/page metadata (hidden by default for blind annotation).",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=88,
        help="Line wrap width for paragraph display (default: 88).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    paths = cfg["paths"]
    pool_csv = resolve_path(
        args.pool
        or paths.get("gold_pool_csv")
        or paths.get("annotation_pool_csv", "data/annotations/annotation_pool.csv")
    )
    labels_csv = resolve_path(
        args.out
        or paths.get("gold_labels_csv")
        or paths.get("annotations_csv", "data/annotations/labels.csv")
    )
    run_labeler(
        pool_csv=pool_csv,
        labels_csv=labels_csv,
        review_skipped=args.review_skipped,
        show_meta=args.show_meta,
        wrap_width=args.width,
    )


if __name__ == "__main__":
    main()
