"""Stage 2 LLM API structured climate extraction, selective table extraction, and verification."""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "ClimateRisk": ("climatescope.extraction.structured_extraction", "ClimateRisk"),
    "ClimateTarget": ("climatescope.extraction.structured_extraction", "ClimateTarget"),
    "EmissionMetric": ("climatescope.extraction.structured_extraction", "EmissionMetric"),
    "EvidenceRef": ("climatescope.extraction.structured_extraction", "EvidenceRef"),
    "ExecutiveSummary": ("climatescope.extraction.structured_extraction", "ExecutiveSummary"),
    "GovernanceItem": ("climatescope.extraction.structured_extraction", "GovernanceItem"),
    "MitigationAction": ("climatescope.extraction.structured_extraction", "MitigationAction"),
    "Stage2Config": ("climatescope.extraction.structured_extraction", "Stage2Config"),
    "Stage2LLMConfig": ("climatescope.extraction.structured_extraction", "Stage2LLMConfig"),
    "StructuredClimateExtraction": ("climatescope.extraction.structured_extraction", "StructuredClimateExtraction"),
    "SummaryClaim": ("climatescope.extraction.structured_extraction", "SummaryClaim"),
    "analyze_pdf_end_to_end": ("climatescope.extraction.structured_extraction", "analyze_pdf_end_to_end"),
    "compute_stage2_token_savings": ("climatescope.extraction.structured_extraction", "compute_stage2_token_savings"),
    "parse_structured_extraction": ("climatescope.extraction.structured_extraction", "parse_structured_extraction"),
    "render_executive_summary_markdown": ("climatescope.extraction.structured_extraction", "render_executive_summary_markdown"),
    "run_stage2_extraction": ("climatescope.extraction.structured_extraction", "run_stage2_extraction"),
    "save_stage2_outputs": ("climatescope.extraction.structured_extraction", "save_stage2_outputs"),
    "verify_extraction_evidence": ("climatescope.extraction.structured_extraction", "verify_extraction_evidence"),
    "verify_single_evidence": ("climatescope.extraction.structured_extraction", "verify_single_evidence"),
    "ExtractedTable": ("climatescope.extraction.table_extractor", "ExtractedTable"),
    "TableExtractionConfig": ("climatescope.extraction.table_extractor", "TableExtractionConfig"),
    "clean_table_matrix": ("climatescope.extraction.table_extractor", "clean_table_matrix"),
    "extract_tables_from_pages": ("climatescope.extraction.table_extractor", "extract_tables_from_pages"),
    "matrix_to_markdown": ("climatescope.extraction.table_extractor", "matrix_to_markdown"),
    "validate_table_matrix": ("climatescope.extraction.table_extractor", "validate_table_matrix"),
}

__all__ = sorted(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_name, attr_name = _EXPORTS[name]
        module = importlib.import_module(module_name)
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
