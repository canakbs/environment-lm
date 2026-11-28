"""Register raw PDF sustainability reports and generate data/metadata/reports.csv.

Usage:
    python -m climatescope.ingestion.register_reports
    python -m climatescope.ingestion.register_reports --config configs/data.yaml \
        --metadata-config configs/report_metadata.yaml
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
from pathlib import Path
from typing import Any

import fitz

from climatescope.utils import get_logger, load_config, resolve_path

logger = get_logger(__name__)

VALID_REPORT_TYPES = {"sustainability", "esg", "responsibility", "annual"}
CSV_COLUMNS = [
    "document_id",
    "filename",
    "company",
    "sector",
    "report_year",
    "report_type",
    "source_url",
    "sha256",
    "pages",
    "file_size_mb",
]


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute the SHA-256 hex digest of a file in streaming chunks."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def get_pdf_page_count(pdf_path: Path) -> int:
    """Return the page count of a PDF using PyMuPDF."""
    with fitz.open(pdf_path) as doc:
        return len(doc)


def _infer_year_from_filename(filename: str) -> int:
    """Extract a 4-digit year from a filename, returning 0 if none is found."""
    match = re.search(r"(20\d{2})", filename)
    return int(match.group(1)) if match else 0


def build_report_records(
    raw_dir: Path,
    metadata_overrides: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Scan PDFs in raw_dir, compute hashes and page counts, and merge metadata."""
    overrides = metadata_overrides or {}
    pdf_files = sorted(raw_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {raw_dir}")

    records: list[dict[str, Any]] = []
    for pdf_path in pdf_files:
        meta = overrides.get(pdf_path.name, {})
        if not meta:
            logger.warning("No metadata override entry for %s; using filename fallbacks.", pdf_path.name)

        stem_clean = re.sub(r"[^a-z0-9]+", "_", pdf_path.stem.lower()).strip("_")
        file_size_mb = round(pdf_path.stat().st_size / (1024 * 1024), 2)

        record = {
            "document_id": str(meta.get("document_id", stem_clean)).strip(),
            "filename": pdf_path.name,
            "company": str(meta.get("company", pdf_path.stem)).strip(),
            "sector": str(meta.get("sector", "unassigned")).strip(),
            "report_year": int(meta.get("report_year", _infer_year_from_filename(pdf_path.name))),
            "report_type": str(meta.get("report_type", "sustainability")).strip().lower(),
            "source_url": str(meta.get("source_url", "not_recorded")).strip(),
            "sha256": compute_sha256(pdf_path),
            "pages": get_pdf_page_count(pdf_path),
            "file_size_mb": file_size_mb,
        }
        records.append(record)

    return records


def validate_records(records: list[dict[str, Any]]) -> None:
    """Validate completeness, allowed report_type values, and hash/ID uniqueness."""
    if not records:
        raise ValueError("Report records list is empty.")

    seen_hashes: set[str] = set()
    seen_ids: set[str] = set()

    for idx, rec in enumerate(records, start=1):
        for col in CSV_COLUMNS:
            value = rec.get(col)
            if value is None or (isinstance(value, str) and not value.strip()):
                raise ValueError(f"Row {idx} ({rec.get('filename')}): empty field '{col}'.")

        if rec["report_type"] not in VALID_REPORT_TYPES:
            raise ValueError(
                f"Row {idx} ({rec['filename']}): invalid report_type '{rec['report_type']}'. "
                f"Expected one of {sorted(VALID_REPORT_TYPES)}."
            )

        if int(rec["pages"]) <= 0:
            raise ValueError(f"Row {idx} ({rec['filename']}): pages must be > 0.")

        if rec["sha256"] in seen_hashes:
            raise ValueError(f"Duplicate SHA-256 detected for {rec['filename']}: {rec['sha256']}")
        seen_hashes.add(rec["sha256"])

        if rec["document_id"] in seen_ids:
            raise ValueError(f"Duplicate document_id detected: {rec['document_id']}")
        seen_ids.add(rec["document_id"])


def write_reports_csv(records: list[dict[str, Any]], output_csv: Path) -> Path:
    """Write validated report records to CSV."""
    validate_records(records)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    with output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(records)

    return output_csv


def register_reports(
    data_config_path: str | Path = "configs/data.yaml",
    metadata_config_path: str | Path = "configs/report_metadata.yaml",
) -> Path:
    """End-to-end report registration entrypoint."""
    data_cfg = load_config(data_config_path)
    raw_dir = resolve_path(data_cfg["paths"]["raw_pdfs_dir"])
    output_csv = resolve_path(data_cfg["paths"]["metadata_csv"])

    metadata_overrides: dict[str, dict[str, Any]] = {}
    meta_path = resolve_path(metadata_config_path)
    if meta_path.is_file():
        meta_cfg = load_config(meta_path)
        metadata_overrides = meta_cfg.get("reports", {})
    else:
        logger.warning("Metadata config not found at %s; using fallbacks.", meta_path)

    logger.info("Scanning raw PDFs in %s", raw_dir)
    records = build_report_records(raw_dir=raw_dir, metadata_overrides=metadata_overrides)
    written_path = write_reports_csv(records, output_csv)
    logger.info("Registered %d unique reports -> %s", len(records), written_path)
    return written_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Register raw ESG PDFs and generate metadata CSV.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/data.yaml",
        help="Path to data YAML config (default: configs/data.yaml).",
    )
    parser.add_argument(
        "--metadata-config",
        type=str,
        default="configs/report_metadata.yaml",
        help="Path to declarative report metadata YAML (default: configs/report_metadata.yaml).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    register_reports(data_config_path=args.config, metadata_config_path=args.metadata_config)


if __name__ == "__main__":
    main()
