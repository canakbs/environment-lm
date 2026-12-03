"""Phase 12 Stage 2 Hybrid LLM Structured Climate Extraction & Evidence Verification.

Consumes Stage 1 climate-positive narrative paragraphs PLUS selectively extracted
Markdown tables from Stage-1 climate-positive pages (Option 2 Hybrid Architecture)
and calls an OpenAI-compatible LLM API (Groq default: `openai/gpt-oss-120b`) to produce:

1. Pydantic-validated structured climate JSON:
   - Scope 1/2/3 & intensity emissions metrics
   - Net-zero & interim climate targets
   - Physical & transition climate risks
   - Climate governance & reporting frameworks (TCFD / ISSB S2 / SBTi / CDP)
   - Climate mitigation & decarbonization actions
2. Evidence-grounded Executive Summary (overview + cited key takeaways + gaps)
3. Deterministic Evidence Verification Layer validating every `(source_type, source_id, page, quote)`
   against actual Stage 1 paragraphs and extracted positive-page Markdown tables
4. Measured Stage 1 -> Stage 2 word/token & page-scan reduction statistics

Reusable by:
- CLI: `python -m climatescope.extraction.structured_extraction --pdf <path> --out output/`
- Phase 13 thin Streamlit demo app (`app.py`) via `run_stage2_extraction` / `analyze_pdf_end_to_end`
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal

from dotenv import load_dotenv
from openai import APIConnectionError, APITimeoutError, InternalServerError, OpenAI, RateLimitError
from pydantic import BaseModel, Field, ValidationError, field_validator

from climatescope.annotation.llm_labeler import parse_duration_seconds
from climatescope.extraction.table_extractor import (
    ExtractedTable,
    TableExtractionConfig,
    extract_tables_from_pages,
)
from climatescope.inference.predict import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_MAX_LENGTH,
    DEFAULT_THRESHOLD,
    Stage1Classifier,
    analyze_pdf_stage1,
    save_stage1_outputs,
)
from climatescope.utils import get_logger, load_config, resolve_path

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Pydantic Schemas (Structured Extraction + Evidence-Grounded Summary)
# ---------------------------------------------------------------------------


class EvidenceRef(BaseModel):
    """Exact citation linking an extracted claim to a Stage 1 paragraph or table."""

    source_type: Literal["paragraph", "table"]
    source_id: str = Field(..., min_length=1)
    page: int = Field(..., ge=1)
    quote: str = Field(..., min_length=1, max_length=360)


def _coerce_literal(value: Any, allowed: tuple[str, ...], default: str = "other") -> str:
    """Normalize LLM category strings to known Literal values, falling back cleanly to 'other'."""
    if not isinstance(value, str):
        return default
    norm = re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")
    return norm if norm in allowed else default


_EMISSION_SCOPES = (
    "scope_1",
    "scope_2",
    "scope_1_2",
    "scope_3",
    "total_ghg",
    "intensity",
    "methane",
    "renewable_energy",
    "other",
)
_TARGET_TYPES = (
    "net_zero",
    "carbon_neutral",
    "interim_emissions",
    "renewable_electricity",
    "methane",
    "scope_3",
    "other",
)
_RISK_CATEGORIES = (
    "physical_acute",
    "physical_chronic",
    "transition_policy",
    "transition_market",
    "transition_technology",
    "transition_reputation",
    "other",
)
_GOV_CATEGORIES = (
    "board_oversight",
    "management_role",
    "executive_remuneration",
    "tcfd",
    "issb_ifrs_s2",
    "cdp",
    "sbti",
    "scenario_analysis",
    "internal_carbon_price",
    "other",
)
_ACTION_TYPES = (
    "renewable_energy",
    "electrification",
    "energy_efficiency",
    "ccs_ccus",
    "methane_abatement",
    "low_carbon_products",
    "supply_chain_engagement",
    "carbon_offsets",
    "other",
)


class EmissionMetric(BaseModel):
    """Quantified GHG emissions, carbon intensity, methane, or clean-energy metric."""

    scope: Literal[
        "scope_1",
        "scope_2",
        "scope_1_2",
        "scope_3",
        "total_ghg",
        "intensity",
        "methane",
        "renewable_energy",
        "other",
    ]
    metric_name: str = Field(..., min_length=1, max_length=200)
    value: str = Field(..., min_length=1, max_length=120)
    unit: str | None = Field(default=None, max_length=80)
    reporting_year: str | None = Field(default=None, max_length=40)
    methodology_or_note: str | None = Field(default=None, max_length=240)
    evidence: list[EvidenceRef] = Field(..., min_length=1)

    @field_validator("scope", mode="before")
    @classmethod
    def _norm_scope(cls, v: Any) -> str:
        return _coerce_literal(v, _EMISSION_SCOPES)


class ClimateTarget(BaseModel):
    """Net-zero, carbon neutrality, interim GHG, or renewable energy target."""

    target_type: Literal[
        "net_zero",
        "carbon_neutral",
        "interim_emissions",
        "renewable_electricity",
        "methane",
        "scope_3",
        "other",
    ]
    description: str = Field(..., min_length=1, max_length=320)
    target_year: str | None = Field(default=None, max_length=40)
    baseline_year: str | None = Field(default=None, max_length=40)
    reduction_pct_or_value: str | None = Field(default=None, max_length=120)
    scope_covered: str | None = Field(default=None, max_length=120)
    status_or_progress: str | None = Field(default=None, max_length=240)
    external_validation: str | None = Field(default=None, max_length=120)
    evidence: list[EvidenceRef] = Field(..., min_length=1)

    @field_validator("target_type", mode="before")
    @classmethod
    def _norm_target_type(cls, v: Any) -> str:
        return _coerce_literal(v, _TARGET_TYPES)


class ClimateRisk(BaseModel):
    """Physical or transition climate risk disclosed in the report."""

    risk_category: Literal[
        "physical_acute",
        "physical_chronic",
        "transition_policy",
        "transition_market",
        "transition_technology",
        "transition_reputation",
        "other",
    ]
    title: str = Field(..., min_length=1, max_length=180)
    description: str = Field(..., min_length=1, max_length=400)
    time_horizon: str | None = Field(default=None, max_length=80)
    financial_or_operational_impact: str | None = Field(default=None, max_length=240)
    evidence: list[EvidenceRef] = Field(..., min_length=1)

    @field_validator("risk_category", mode="before")
    @classmethod
    def _norm_risk_category(cls, v: Any) -> str:
        return _coerce_literal(v, _RISK_CATEGORIES)


class GovernanceItem(BaseModel):
    """Climate governance, board oversight, remuneration, or TCFD/ISSB/CDP framework."""

    category: Literal[
        "board_oversight",
        "management_role",
        "executive_remuneration",
        "tcfd",
        "issb_ifrs_s2",
        "cdp",
        "sbti",
        "scenario_analysis",
        "internal_carbon_price",
        "other",
    ]
    title: str = Field(..., min_length=1, max_length=180)
    description: str = Field(..., min_length=1, max_length=400)
    evidence: list[EvidenceRef] = Field(..., min_length=1)

    @field_validator("category", mode="before")
    @classmethod
    def _norm_category(cls, v: Any) -> str:
        return _coerce_literal(v, _GOV_CATEGORIES)


class MitigationAction(BaseModel):
    """Concrete decarbonization, clean-energy, efficiency, CCS, or abatement action."""

    action_type: Literal[
        "renewable_energy",
        "electrification",
        "energy_efficiency",
        "ccs_ccus",
        "methane_abatement",
        "low_carbon_products",
        "supply_chain_engagement",
        "carbon_offsets",
        "other",
    ]
    title: str = Field(..., min_length=1, max_length=180)
    description: str = Field(..., min_length=1, max_length=400)
    quantified_impact: str | None = Field(default=None, max_length=200)
    evidence: list[EvidenceRef] = Field(..., min_length=1)

    @field_validator("action_type", mode="before")
    @classmethod
    def _norm_action_type(cls, v: Any) -> str:
        return _coerce_literal(v, _ACTION_TYPES)


class SummaryClaim(BaseModel):
    """Single bullet takeaway inside the Executive Summary, backed by exact evidence."""

    statement: str = Field(..., min_length=1, max_length=360)
    evidence: list[EvidenceRef] = Field(..., min_length=1)


class ExecutiveSummary(BaseModel):
    """Evidence-grounded executive summary of the company's climate disclosures."""

    overview: str = Field(..., min_length=1, max_length=1600)
    key_takeaways: list[SummaryClaim] = Field(default_factory=list)
    notable_gaps_or_limitations: list[str] = Field(default_factory=list)


class StructuredClimateExtraction(BaseModel):
    """Complete Stage 2 Pydantic-validated structured climate extraction payload."""

    company_name: str | None = Field(default=None, max_length=160)
    reporting_period: str | None = Field(default=None, max_length=80)
    emissions_metrics: list[EmissionMetric] = Field(default_factory=list)
    climate_targets: list[ClimateTarget] = Field(default_factory=list)
    climate_risks: list[ClimateRisk] = Field(default_factory=list)
    governance_and_frameworks: list[GovernanceItem] = Field(default_factory=list)
    mitigation_actions: list[MitigationAction] = Field(default_factory=list)
    executive_summary: ExecutiveSummary


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Stage2LLMConfig:
    """OpenAI-compatible LLM configuration for Stage 2 structured extraction."""

    provider: str = "groq"
    base_url: str = "https://api.groq.com/openai/v1"
    api_key_env: str = "GROQ_API_KEY"
    model: str = "openai/gpt-oss-120b"
    reasoning_effort: str | None = "low"
    temperature: float = 0.0
    max_tokens: int = 3600
    max_retries: int = 5
    min_remaining_tokens_buffer: int = 4500
    max_context_words_per_chunk: int = 1800
    tokens_per_word_estimate: float = 1.33

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> Stage2LLMConfig:
        lcfg = cfg.get("llm", cfg)
        effort = lcfg.get("reasoning_effort", "low")
        return cls(
            provider=str(lcfg.get("provider", "groq")),
            base_url=str(lcfg.get("base_url", "https://api.groq.com/openai/v1")),
            api_key_env=str(lcfg.get("api_key_env", "GROQ_API_KEY")),
            model=str(lcfg.get("model", "openai/gpt-oss-120b")),
            reasoning_effort=str(effort) if effort else None,
            temperature=float(lcfg.get("temperature", 0.0)),
            max_tokens=int(lcfg.get("max_tokens", 3600)),
            max_retries=int(lcfg.get("max_retries", 5)),
            min_remaining_tokens_buffer=int(lcfg.get("min_remaining_tokens_buffer", 4500)),
            max_context_words_per_chunk=int(lcfg.get("max_context_words_per_chunk", 1800)),
            tokens_per_word_estimate=float(lcfg.get("tokens_per_word_estimate", 1.33)),
        )


@dataclass(frozen=True)
class Stage2Config:
    """Combined Stage 2 configuration (selective table extraction + LLM extraction)."""

    table_extraction: TableExtractionConfig = TableExtractionConfig()
    llm: Stage2LLMConfig = Stage2LLMConfig()

    @classmethod
    def from_yaml(cls, config_path: str | Path = "configs/extraction.yaml") -> Stage2Config:
        cfg = load_config(config_path)
        return cls(
            table_extraction=TableExtractionConfig.from_dict(cfg),
            llm=Stage2LLMConfig.from_dict(cfg),
        )


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

EXTRACTION_SYSTEM_PROMPT = """\
You are ClimateScope Stage 2, a rigorous corporate climate disclosure analyst.
You receive ONLY verified climate-related narrative paragraphs (each with an exact `paragraph_id` and `page`) and selectively extracted Markdown tables from those climate-positive pages (each with an exact `table_id` and `page`).

STRICT GROUNDING RULES:
1. Extract ONLY facts explicitly stated in the provided paragraphs and Markdown tables. NEVER invent numbers, years, targets, frameworks, or risks not present in the evidence.
2. Ignore non-climate rows inside mixed ESG tables (such as safety TRIFR/LTIFR, diversity, or community volunteer metrics). Extract strictly climate/GHG/emissions/decarbonization/energy-transition/climate-risk/climate-governance disclosures.
3. EVERY extracted item (emissions_metrics, climate_targets, climate_risks, governance_and_frameworks, mitigation_actions, AND every executive_summary.key_takeaways item) MUST include at least one `evidence` entry with:
   - `source_type`: `"paragraph"` or `"table"`
   - `source_id`: EXACT `paragraph_id` or `table_id` copied verbatim from the input
   - `page`: EXACT integer page number from that source
   - `quote`: SHORT verbatim excerpt (8 to 35 words) copied directly from that paragraph or table cell/row supporting the claim (preserving exact numbers and units)
4. Keep lists high-signal and deduplicated (combine identical metrics/targets across repeated mentions by listing multiple `evidence` entries on one item). For multi-year tables, emit ONE concise `emissions_metrics` entry per KPI using the latest actual reporting year (put baseline/prior-year values in `methodology_or_note` and future goals in `climate_targets`). Keep every section concise (at most 8 items per section) and ALWAYS populate `executive_summary` with `overview` and 3-6 `key_takeaways`.
5. In `executive_summary.overview`, write a concise 2-4 sentence synthesis citing key `source_id`s and page numbers in brackets, e.g., `[doc_P_00012, p.11]`.
6. In `executive_summary.notable_gaps_or_limitations`, list factual disclosure absences in the provided excerpts (e.g., if Scope 3 emissions or internal carbon pricing are not disclosed in the provided evidence).
7. Return ONLY a valid JSON object strictly matching the required schema below. Do not wrap in markdown code fences.

REQUIRED JSON SCHEMA:
{
  "company_name": "string or null",
  "reporting_period": "string or null",
  "emissions_metrics": [
    {
      "scope": "scope_1|scope_2|scope_1_2|scope_3|total_ghg|intensity|methane|renewable_energy|other",
      "metric_name": "string",
      "value": "string",
      "unit": "string or null",
      "reporting_year": "string or null",
      "methodology_or_note": "string or null",
      "evidence": [{"source_type": "paragraph|table", "source_id": "exact_id", "page": 1, "quote": "verbatim snippet"}]
    }
  ],
  "climate_targets": [
    {
      "target_type": "net_zero|carbon_neutral|interim_emissions|renewable_electricity|methane|scope_3|other",
      "description": "string",
      "target_year": "string or null",
      "baseline_year": "string or null",
      "reduction_pct_or_value": "string or null",
      "scope_covered": "string or null",
      "status_or_progress": "string or null",
      "external_validation": "string or null",
      "evidence": [{"source_type": "paragraph|table", "source_id": "exact_id", "page": 1, "quote": "verbatim snippet"}]
    }
  ],
  "climate_risks": [
    {
      "risk_category": "physical_acute|physical_chronic|transition_policy|transition_market|transition_technology|transition_reputation|other",
      "title": "string",
      "description": "string",
      "time_horizon": "string or null",
      "financial_or_operational_impact": "string or null",
      "evidence": [{"source_type": "paragraph|table", "source_id": "exact_id", "page": 1, "quote": "verbatim snippet"}]
    }
  ],
  "governance_and_frameworks": [
    {
      "category": "board_oversight|management_role|executive_remuneration|tcfd|issb_ifrs_s2|cdp|sbti|scenario_analysis|internal_carbon_price|other",
      "title": "string",
      "description": "string",
      "evidence": [{"source_type": "paragraph|table", "source_id": "exact_id", "page": 1, "quote": "verbatim snippet"}]
    }
  ],
  "mitigation_actions": [
    {
      "action_type": "renewable_energy|electrification|energy_efficiency|ccs_ccus|methane_abatement|low_carbon_products|supply_chain_engagement|carbon_offsets|other",
      "title": "string",
      "description": "string",
      "quantified_impact": "string or null",
      "evidence": [{"source_type": "paragraph|table", "source_id": "exact_id", "page": 1, "quote": "verbatim snippet"}]
    }
  ],
  "executive_summary": {
    "overview": "2-4 sentence evidence-grounded synthesis with [source_id, p.X] citations",
    "key_takeaways": [
      {
        "statement": "concise evidence-backed bullet",
        "evidence": [{"source_type": "paragraph|table", "source_id": "exact_id", "page": 1, "quote": "verbatim snippet"}]
      }
    ],
    "notable_gaps_or_limitations": ["factual disclosure gap based only on provided excerpts"]
  }
}"""

SYNTHESIS_SYSTEM_PROMPT = """\
You are ClimateScope Stage 2 Executive Summary Synthesizer.
Given merged, already-extracted structured climate findings from multiple chunks of the same corporate report, produce a unified, non-redundant `executive_summary` strictly grounded in the provided findings and their existing `evidence` entries.

RULES:
1. Do NOT invent any new facts, numbers, or source_ids.
2. Every `key_takeaways` item MUST copy verbatim `evidence` entries (`source_type`, `source_id`, `page`, `quote`) from the provided findings.
3. Write 2-4 sentences in `overview` citing exact `[source_id, p.X]` references, 5-8 high-signal `key_takeaways`, and concise `notable_gaps_or_limitations`.
4. Return ONLY valid JSON matching:
{"overview": "...", "key_takeaways": [{"statement": "...", "evidence": [{"source_type": "paragraph|table", "source_id": "...", "page": 1, "quote": "..."}]}], "notable_gaps_or_limitations": ["..."]}"""


# ---------------------------------------------------------------------------
# Evidence Chunking & Prompt Formatting
# ---------------------------------------------------------------------------


def _format_evidence_chunk_prompt(
    document_meta: dict[str, Any],
    paragraphs: list[dict[str, Any]],
    tables: list[ExtractedTable],
    chunk_index: int = 1,
    total_chunks: int = 1,
) -> str:
    """Format Stage 1 climate paragraphs and positive-page Markdown tables into an LLM prompt."""
    lines: list[str] = [
        f"DOCUMENT: {document_meta.get('filename', document_meta.get('document_id', 'unknown'))} "
        f"(document_id={document_meta.get('document_id', 'unknown')}, "
        f"total_pages={document_meta.get('n_pages', '?')}, "
        f"chunk={chunk_index}/{total_chunks})",
        "",
        "=== STAGE 1 CLIMATE-POSITIVE PARAGRAPHS ===",
    ]
    if not paragraphs:
        lines.append("(None in this chunk)")
    for para in paragraphs:
        pid = para["paragraph_id"]
        page = para["page"]
        prob = para.get("prob_climate", "")
        prob_str = f" | stage1_prob={prob}" if prob != "" else ""
        lines.append(f"[PARAGRAPH source_id={pid} | page={page}{prob_str}]")
        lines.append(str(para["text"]).strip())
        lines.append("")

    lines.append("=== SELECTIVE MARKDOWN TABLES (FROM STAGE 1 CLIMATE-POSITIVE PAGES ONLY) ===")
    if not tables:
        lines.append("(No structured tables extracted on these pages)")
    for tbl in tables:
        lines.append(
            f"[TABLE source_id={tbl.table_id} | page={tbl.page} | "
            f"shape={tbl.n_rows}x{tbl.n_cols} | backend={tbl.backend}]"
        )
        lines.append(tbl.markdown)
        lines.append("")

    lines.append(
        "Extract all climate-related metrics, targets, risks, governance/frameworks, "
        "mitigation actions, and an evidence-grounded executive summary strictly from the "
        "sources above. Return valid JSON matching the required schema."
    )
    return "\n".join(lines)


def partition_evidence_into_chunks(
    paragraphs: list[dict[str, Any]],
    tables: list[ExtractedTable],
    max_words_per_chunk: int,
) -> list[tuple[list[dict[str, Any]], list[ExtractedTable]]]:
    """Group paragraphs and tables by page into word-budgeted chunks for long reports."""
    if not paragraphs and not tables:
        return []

    pages = sorted({int(p["page"]) for p in paragraphs} | {int(t.page) for t in tables})
    paras_by_page: dict[int, list[dict[str, Any]]] = {}
    for p in paragraphs:
        paras_by_page.setdefault(int(p["page"]), []).append(p)
    tables_by_page: dict[int, list[ExtractedTable]] = {}
    for t in tables:
        tables_by_page.setdefault(int(t.page), []).append(t)

    chunks: list[tuple[list[dict[str, Any]], list[ExtractedTable]]] = []
    cur_paras: list[dict[str, Any]] = []
    cur_tables: list[ExtractedTable] = []
    cur_words = 0

    for page in pages:
        p_list = paras_by_page.get(page, [])
        t_list = tables_by_page.get(page, [])
        page_words = sum(int(p.get("n_words", len(str(p["text"]).split()))) for p in p_list) + sum(
            int(t.n_words) for t in t_list
        )

        if cur_words > 0 and cur_words + page_words > max_words_per_chunk:
            chunks.append((cur_paras, cur_tables))
            cur_paras = []
            cur_tables = []
            cur_words = 0

        cur_paras.extend(p_list)
        cur_tables.extend(t_list)
        cur_words += page_words

    if cur_paras or cur_tables:
        chunks.append((cur_paras, cur_tables))

    return chunks


# ---------------------------------------------------------------------------
# OpenAI-Compatible API Invocation (Groq Default)
# ---------------------------------------------------------------------------


def _strip_json_fences(raw_content: str) -> str:
    content = (raw_content or "").strip()
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?\s*", "", content)
        content = re.sub(r"\s*```$", "", content)
    return content.strip()


def _pace_from_headers(
    headers: dict[str, str],
    min_remaining_tokens_buffer: int,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> float:
    """Proactively pause if Groq per-minute token headroom drops below safety buffer."""
    rem_raw = headers.get("x-ratelimit-remaining-tokens")
    reset_raw = headers.get("x-ratelimit-reset-tokens")
    if rem_raw is None:
        return 0.0
    try:
        rem_tokens = int(float(rem_raw))
    except ValueError:
        return 0.0
    if rem_tokens < min_remaining_tokens_buffer:
        reset_s = parse_duration_seconds(reset_raw)
        wait_s = max(2.0, min(65.0, reset_s + 0.75))
        logger.info(
            "Stage 2 TPM pacing: remaining=%d (< %d buffer); waiting %.1fs...",
            rem_tokens,
            min_remaining_tokens_buffer,
            wait_s,
        )
        sleep_fn(wait_s)
        return wait_s
    return 0.0


def _call_stage2_completion(
    client: OpenAI,
    config: Stage2LLMConfig,
    system_prompt: str,
    user_prompt: str,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[str, dict[str, str], dict[str, int]]:
    """Invoke OpenAI-compatible chat completion with header inspection and retry/backoff."""
    kwargs: dict[str, Any] = {
        "model": config.model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": config.temperature,
        "max_tokens": config.max_tokens,
        "response_format": {"type": "json_object"},
    }
    if config.reasoning_effort:
        kwargs["reasoning_effort"] = config.reasoning_effort

    last_error: Exception | None = None
    for attempt in range(1, config.max_retries + 1):
        try:
            raw_resp = client.chat.completions.with_raw_response.create(**kwargs)
            headers = {k.lower(): v for k, v in raw_resp.headers.items()}
            parsed = raw_resp.parse()
            content = parsed.choices[0].message.content or ""
            usage_obj = parsed.usage
            usage = {
                "prompt_tokens": int(getattr(usage_obj, "prompt_tokens", 0) or 0),
                "completion_tokens": int(getattr(usage_obj, "completion_tokens", 0) or 0),
                "total_tokens": int(getattr(usage_obj, "total_tokens", 0) or 0),
            }
            return content, headers, usage
        except RateLimitError as exc:
            last_error = exc
            retry_after = 0.0
            if getattr(exc, "response", None) is not None:
                retry_after = parse_duration_seconds(exc.response.headers.get("retry-after"))
                if retry_after <= 0.0:
                    retry_after = parse_duration_seconds(
                        exc.response.headers.get("x-ratelimit-reset-tokens")
                    )
            wait_s = max(retry_after + 1.0, min(65.0, 2.0 ** attempt))
            logger.warning(
                "Stage 2 rate limit (attempt %d/%d). Sleeping %.1fs...",
                attempt,
                config.max_retries,
                wait_s,
            )
            sleep_fn(wait_s)
        except (APITimeoutError, APIConnectionError, InternalServerError) as exc:
            last_error = exc
            wait_s = min(30.0, 2.0 ** attempt)
            logger.warning(
                "Stage 2 transient error (%s, attempt %d/%d). Sleeping %.1fs...",
                type(exc).__name__,
                attempt,
                config.max_retries,
                wait_s,
            )
            sleep_fn(wait_s)

    raise RuntimeError(
        f"Stage 2 LLM request failed after {config.max_retries} attempts: {last_error}"
    ) from last_error


def parse_structured_extraction(raw_content: str) -> StructuredClimateExtraction:
    """Parse and Pydantic-validate raw LLM JSON into `StructuredClimateExtraction`."""
    cleaned = _strip_json_fences(raw_content)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(f"LLM returned malformed JSON: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError("LLM JSON payload must be a top-level object.")

    # Defensive defaults if the LLM omits an empty section
    data.setdefault("emissions_metrics", [])
    data.setdefault("climate_targets", [])
    data.setdefault("climate_risks", [])
    data.setdefault("governance_and_frameworks", [])
    data.setdefault("mitigation_actions", [])
    if "executive_summary" not in data or not isinstance(data["executive_summary"], dict):
        data["executive_summary"] = {
            "overview": "Climate disclosures were extracted from the provided report excerpts.",
            "key_takeaways": [],
            "notable_gaps_or_limitations": [],
        }

    try:
        return StructuredClimateExtraction.model_validate(data)
    except ValidationError:
        # Salvage individually valid items across sections if one entry has a minor schema issue.
        salvaged: dict[str, Any] = {
            "company_name": data.get("company_name") if isinstance(data.get("company_name"), str) else None,
            "reporting_period": data.get("reporting_period") if isinstance(data.get("reporting_period"), str) else None,
            "emissions_metrics": _salvage_list(data.get("emissions_metrics"), EmissionMetric),
            "climate_targets": _salvage_list(data.get("climate_targets"), ClimateTarget),
            "climate_risks": _salvage_list(data.get("climate_risks"), ClimateRisk),
            "governance_and_frameworks": _salvage_list(data.get("governance_and_frameworks"), GovernanceItem),
            "mitigation_actions": _salvage_list(data.get("mitigation_actions"), MitigationAction),
            "executive_summary": _salvage_summary(data.get("executive_summary")),
        }
        return StructuredClimateExtraction.model_validate(salvaged)


def _salvage_list(raw_items: Any, model_cls: type[BaseModel]) -> list[dict[str, Any]]:
    if not isinstance(raw_items, list):
        return []
    kept: list[dict[str, Any]] = []
    for item in raw_items:
        try:
            validated = model_cls.model_validate(item)
            kept.append(validated.model_dump())
        except ValidationError as exc:
            logger.warning("Dropping malformed %s entry during salvage: %s", model_cls.__name__, exc.error_count())
    return kept


def _salvage_summary(raw_summary: Any) -> dict[str, Any]:
    if not isinstance(raw_summary, dict):
        return {
            "overview": "Climate disclosures were extracted from the provided report excerpts.",
            "key_takeaways": [],
            "notable_gaps_or_limitations": [],
        }
    overview = str(raw_summary.get("overview") or "Climate disclosures extracted.").strip()[:1600]
    takeaways = _salvage_list(raw_summary.get("key_takeaways"), SummaryClaim)
    gaps_raw = raw_summary.get("notable_gaps_or_limitations", [])
    gaps = [str(g).strip() for g in gaps_raw if str(g).strip()] if isinstance(gaps_raw, list) else []
    return {
        "overview": overview,
        "key_takeaways": takeaways,
        "notable_gaps_or_limitations": gaps,
    }


def _merge_chunk_extractions(
    extractions: list[StructuredClimateExtraction],
) -> StructuredClimateExtraction:
    """Deterministically merge structured findings from multiple page chunks."""
    if len(extractions) == 1:
        return extractions[0]

    company_name = next((e.company_name for e in extractions if e.company_name), None)
    reporting_period = next((e.reporting_period for e in extractions if e.reporting_period), None)

    def _dedup_merge(items: list[Any], key_fn: Callable[[Any], str]) -> list[Any]:
        merged_map: dict[str, Any] = {}
        for item in items:
            key = key_fn(item)
            if key not in merged_map:
                merged_map[key] = item.model_copy(deep=True)
            else:
                existing = merged_map[key]
                seen_ev = {(ev.source_type, ev.source_id, ev.page) for ev in existing.evidence}
                for ev in item.evidence:
                    sig = (ev.source_type, ev.source_id, ev.page)
                    if sig not in seen_ev:
                        existing.evidence.append(ev)
                        seen_ev.add(sig)
        return list(merged_map.values())

    metrics = _dedup_merge(
        [m for e in extractions for m in e.emissions_metrics],
        lambda m: f"{m.scope}|{_normalize_for_match(m.metric_name)}|{_normalize_for_match(m.value)}|{m.reporting_year or ''}",
    )
    targets = _dedup_merge(
        [t for e in extractions for t in e.climate_targets],
        lambda t: f"{t.target_type}|{t.target_year or ''}|{_normalize_for_match(t.reduction_pct_or_value or t.description[:60])}",
    )
    risks = _dedup_merge(
        [r for e in extractions for r in e.climate_risks],
        lambda r: f"{r.risk_category}|{_normalize_for_match(r.title)}",
    )
    gov = _dedup_merge(
        [g for e in extractions for g in e.governance_and_frameworks],
        lambda g: f"{g.category}|{_normalize_for_match(g.title)}",
    )
    actions = _dedup_merge(
        [a for e in extractions for a in e.mitigation_actions],
        lambda a: f"{a.action_type}|{_normalize_for_match(a.title)}",
    )
    takeaways = _dedup_merge(
        [k for e in extractions for k in e.executive_summary.key_takeaways],
        lambda k: _normalize_for_match(k.statement[:80]),
    )
    gaps: list[str] = []
    seen_gaps: set[str] = set()
    for e in extractions:
        for gap in e.executive_summary.notable_gaps_or_limitations:
            norm_g = _normalize_for_match(gap)
            if norm_g and norm_g not in seen_gaps:
                seen_gaps.add(norm_g)
                gaps.append(gap)

    combined_overview = " ".join(
        e.executive_summary.overview.strip() for e in extractions if e.executive_summary.overview.strip()
    )[:1600]

    return StructuredClimateExtraction(
        company_name=company_name,
        reporting_period=reporting_period,
        emissions_metrics=metrics,
        climate_targets=targets,
        climate_risks=risks,
        governance_and_frameworks=gov,
        mitigation_actions=actions,
        executive_summary=ExecutiveSummary(
            overview=combined_overview or "Merged climate disclosures across report chunks.",
            key_takeaways=takeaways[:10],
            notable_gaps_or_limitations=gaps[:8],
        ),
    )


# ---------------------------------------------------------------------------
# Deterministic Evidence Verification Layer
# ---------------------------------------------------------------------------

_NON_ALNUM_RE = re.compile(r"[^a-z0-9%]+")
_NUMBER_TOKEN_RE = re.compile(r"\d+(?:[.,]\d+)?")


def _normalize_for_match(text: str) -> str:
    """Normalize text for deterministic substring/token grounding comparison."""
    lowered = text.lower()
    lowered = lowered.replace("\u2013", "-").replace("\u2014", "-").replace("\u00a0", " ")
    lowered = lowered.replace("co₂", "co2").replace("ch₄", "ch4")
    # Remove markdown table formatting tokens before comparing
    lowered = lowered.replace("|", " ").replace("\\", " ")
    return _NON_ALNUM_RE.sub(" ", lowered).strip()


def _extract_numeric_signatures(text: str) -> set[str]:
    """Extract normalized numeric tokens (e.g. '147,909' -> '147909', '23%' -> '23')."""
    sigs: set[str] = set()
    for match in _NUMBER_TOKEN_RE.findall(text):
        # Strip thousands commas while keeping decimal points intact
        compact = match.replace(",", "")
        sigs.add(compact)
    return sigs


def verify_single_evidence(
    ref: EvidenceRef,
    paragraph_lookup: dict[str, dict[str, Any]],
    table_lookup: dict[str, ExtractedTable],
) -> dict[str, Any]:
    """Deterministically verify one `EvidenceRef` against actual Stage 1 / table sources."""
    source_text = ""
    actual_page: int | None = None
    id_exists = False
    source_type_mismatch = False

    if ref.source_type == "paragraph":
        if ref.source_id in paragraph_lookup:
            id_exists = True
            rec = paragraph_lookup[ref.source_id]
            actual_page = int(rec["page"])
            source_text = str(rec["text"])
        elif ref.source_id in table_lookup:
            source_type_mismatch = True
            tbl = table_lookup[ref.source_id]
            actual_page = int(tbl.page)
            source_text = tbl.markdown
    else:
        if ref.source_id in table_lookup:
            id_exists = True
            tbl = table_lookup[ref.source_id]
            actual_page = int(tbl.page)
            source_text = tbl.markdown
        elif ref.source_id in paragraph_lookup:
            source_type_mismatch = True
            rec = paragraph_lookup[ref.source_id]
            actual_page = int(rec["page"])
            source_text = str(rec["text"])

    if not id_exists:
        reason = "source_type_mismatch" if source_type_mismatch else "missing_source_id"
        return {
            "source_type": ref.source_type,
            "source_id": ref.source_id,
            "cited_page": ref.page,
            "actual_page": actual_page,
            "id_exists": False,
            "page_matches": False,
            "quote_grounded": False,
            "token_overlap_ratio": 0.0,
            "status": "unverified",
            "reason": reason,
        }

    page_matches = actual_page == int(ref.page)
    norm_quote = _normalize_for_match(ref.quote)
    norm_source = _normalize_for_match(source_text)

    if not norm_quote:
        quote_grounded = False
        overlap_ratio = 0.0
    elif norm_quote in norm_source:
        quote_grounded = True
        overlap_ratio = 1.0
    else:
        quote_tokens = [tok for tok in norm_quote.split() if len(tok) >= 2 or tok.isdigit()]
        source_tokens = set(norm_source.split())
        if not quote_tokens:
            overlap_ratio = 0.0
            quote_grounded = False
        else:
            matched = sum(1 for tok in quote_tokens if tok in source_tokens)
            overlap_ratio = round(matched / len(quote_tokens), 4)
            # Every number cited in the quote must appear in the source text
            quote_nums = _extract_numeric_signatures(ref.quote)
            source_nums = _extract_numeric_signatures(source_text)
            numbers_ok = quote_nums.issubset(source_nums)
            quote_grounded = overlap_ratio >= 0.72 and numbers_ok

    if page_matches and quote_grounded:
        status = "verified"
        reason = "ok"
    elif page_matches and not quote_grounded:
        status = "id_page_only"
        reason = "quote_mismatch_or_paraphrase"
    else:
        status = "unverified"
        reason = f"page_mismatch(cited={ref.page}, actual={actual_page})"

    return {
        "source_type": ref.source_type,
        "source_id": ref.source_id,
        "cited_page": ref.page,
        "actual_page": actual_page,
        "id_exists": True,
        "page_matches": page_matches,
        "quote_grounded": quote_grounded,
        "token_overlap_ratio": overlap_ratio,
        "status": status,
        "reason": reason,
    }


def verify_extraction_evidence(
    extraction: StructuredClimateExtraction,
    climate_paragraphs: list[dict[str, Any]],
    extracted_tables: list[ExtractedTable],
) -> dict[str, Any]:
    """Deterministically audit every citation across all Stage 2 sections and summary claims."""
    paragraph_lookup = {str(p["paragraph_id"]): p for p in climate_paragraphs}
    table_lookup = {str(t.table_id): t for t in extracted_tables}

    sections: list[tuple[str, list[Any]]] = [
        ("emissions_metrics", extraction.emissions_metrics),
        ("climate_targets", extraction.climate_targets),
        ("climate_risks", extraction.climate_risks),
        ("governance_and_frameworks", extraction.governance_and_frameworks),
        ("mitigation_actions", extraction.mitigation_actions),
        ("executive_summary.key_takeaways", extraction.executive_summary.key_takeaways),
    ]

    total_claims = 0
    verified_claims = 0
    partial_claims = 0
    unverified_claims = 0

    total_citations = 0
    verified_citations = 0
    id_page_exact_citations = 0
    paragraph_citations_used: set[str] = set()
    table_citations_used: set[str] = set()

    flagged_items: list[dict[str, Any]] = []
    section_breakdown: dict[str, dict[str, int]] = {}

    for section_name, items in sections:
        sec_stats = {"total": 0, "verified": 0, "partial": 0, "unverified": 0}
        for idx, item in enumerate(items):
            total_claims += 1
            sec_stats["total"] += 1

            ev_checks = [
                verify_single_evidence(ev, paragraph_lookup, table_lookup)
                for ev in item.evidence
            ]
            for chk in ev_checks:
                total_citations += 1
                if chk["id_exists"] and chk["page_matches"]:
                    id_page_exact_citations += 1
                    if chk["source_type"] == "paragraph":
                        paragraph_citations_used.add(chk["source_id"])
                    else:
                        table_citations_used.add(chk["source_id"])
                if chk["status"] == "verified":
                    verified_citations += 1

            statuses = [c["status"] for c in ev_checks]
            if all(s == "verified" for s in statuses):
                claim_status = "verified"
                verified_claims += 1
                sec_stats["verified"] += 1
            elif any(s in ("verified", "id_page_only") for s in statuses) and not all(
                s == "unverified" for s in statuses
            ):
                claim_status = "partial"
                partial_claims += 1
                sec_stats["partial"] += 1
            else:
                claim_status = "unverified"
                unverified_claims += 1
                sec_stats["unverified"] += 1

            if claim_status != "verified":
                label = getattr(item, "title", None) or getattr(item, "metric_name", None) or getattr(item, "description", None) or getattr(item, "statement", "")
                flagged_items.append(
                    {
                        "section": section_name,
                        "index": idx,
                        "label": str(label)[:140],
                        "claim_status": claim_status,
                        "citation_checks": ev_checks,
                    }
                )

        section_breakdown[section_name] = sec_stats

    # Verify any inline [source_id] references inside executive_summary.overview
    all_valid_ids = set(paragraph_lookup.keys()) | set(table_lookup.keys())
    doc_prefix_matches = re.findall(
        r"\b([a-zA-Z0-9_]+(?:_P_\d{5}|_P\d{3}_T\d{2}))\b",
        extraction.executive_summary.overview,
    )
    overview_valid_ids = [cid for cid in doc_prefix_matches if cid in all_valid_ids]
    overview_invalid_ids = [cid for cid in doc_prefix_matches if cid not in all_valid_ids]

    return {
        "total_claims": total_claims,
        "verified_claims": verified_claims,
        "partial_claims": partial_claims,
        "unverified_claims": unverified_claims,
        "claim_verification_rate_pct": round(100.0 * verified_claims / max(1, total_claims), 2) if total_claims else 100.0,
        "claim_id_page_grounded_rate_pct": round(
            100.0 * (verified_claims + partial_claims) / max(1, total_claims), 2
        ) if total_claims else 100.0,
        "total_citations": total_citations,
        "verified_citations": verified_citations,
        "id_page_exact_citations": id_page_exact_citations,
        "citation_verification_rate_pct": round(100.0 * verified_citations / max(1, total_citations), 2) if total_citations else 100.0,
        "id_page_exact_rate_pct": round(100.0 * id_page_exact_citations / max(1, total_citations), 2) if total_citations else 100.0,
        "unique_paragraphs_cited": len(paragraph_citations_used),
        "unique_tables_cited": len(table_citations_used),
        "overview_inline_ids_valid": overview_valid_ids,
        "overview_inline_ids_invalid": overview_invalid_ids,
        "section_breakdown": section_breakdown,
        "flagged_items": flagged_items,
    }


# ---------------------------------------------------------------------------
# Token & Word Savings Computation
# ---------------------------------------------------------------------------


def compute_stage2_token_savings(
    stage1_analysis: dict[str, Any],
    table_stats: dict[str, Any],
    api_usage: dict[str, int],
    tokens_per_word_estimate: float = 1.33,
) -> dict[str, Any]:
    """Compute transparent Stage 1 -> Stage 2 word, token, and page-scan reduction metrics."""
    s1 = stage1_analysis["stage1_summary"]
    doc = stage1_analysis["document"]

    total_body_words = int(s1.get("total_words", 0))
    if "passed_words" in s1:
        climate_para_words = int(s1["passed_words"])
    elif "kept_words" in s1:
        climate_para_words = int(s1["kept_words"])
    else:
        climate_para_words = sum(
            int(p.get("n_words", len(str(p.get("text", "")).split())))
            for p in stage1_analysis.get("climate_paragraphs", [])
        )
    table_words = int(table_stats.get("total_table_words", 0))
    hybrid_input_words = climate_para_words + table_words

    est_full_doc_tokens = int(round(total_body_words * tokens_per_word_estimate))
    est_climate_para_tokens = int(round(climate_para_words * tokens_per_word_estimate))
    est_table_tokens = int(round(table_words * tokens_per_word_estimate))
    est_hybrid_tokens = int(round(hybrid_input_words * tokens_per_word_estimate))

    net_word_reduction_pct = (
        round(100.0 * (1.0 - hybrid_input_words / total_body_words), 2)
        if total_body_words > 0
        else 0.0
    )

    total_pages = int(doc.get("n_pages", 0))
    positive_pages = int(s1.get("n_positive_pages", 0))
    page_scan_reduction_pct = (
        round(100.0 * (1.0 - positive_pages / total_pages), 2)
        if total_pages > 0
        else 0.0
    )

    return {
        "full_doc_body_paragraphs": int(s1.get("n_scored_paragraphs", 0)),
        "stage1_climate_paragraphs": int(s1.get("n_climate_paragraphs", 0)),
        "stage1_paragraph_reduction_pct": float(s1.get("paragraph_reduction_pct", 0.0)),
        "full_doc_body_words": total_body_words,
        "stage1_climate_words": climate_para_words,
        "stage1_narrative_word_reduction_pct": float(s1.get("word_reduction_pct", 0.0)),
        "stage2_tables_extracted": int(table_stats.get("tables_kept", 0)),
        "stage2_table_words": table_words,
        "stage2_hybrid_input_words": hybrid_input_words,
        "net_hybrid_word_reduction_pct_vs_full_doc": net_word_reduction_pct,
        "total_pdf_pages": total_pages,
        "positive_pages_scanned_for_tables": positive_pages,
        "table_page_scan_reduction_pct": page_scan_reduction_pct,
        "tokens_per_word_estimate": tokens_per_word_estimate,
        "estimated_full_doc_tokens": est_full_doc_tokens,
        "estimated_stage1_climate_tokens": est_climate_para_tokens,
        "estimated_stage2_table_tokens": est_table_tokens,
        "estimated_stage2_hybrid_tokens": est_hybrid_tokens,
        "estimated_tokens_saved_narrative_only": max(0, est_full_doc_tokens - est_climate_para_tokens),
        "estimated_tokens_saved_hybrid": max(0, est_full_doc_tokens - est_hybrid_tokens),
        "actual_llm_prompt_tokens": int(api_usage.get("prompt_tokens", 0)),
        "actual_llm_completion_tokens": int(api_usage.get("completion_tokens", 0)),
        "actual_llm_total_tokens": int(api_usage.get("total_tokens", 0)),
    }


# ---------------------------------------------------------------------------
# Main Reusable Python API (CLI + Streamlit)
# ---------------------------------------------------------------------------


def _build_openai_client(llm_cfg: Stage2LLMConfig) -> OpenAI:
    load_dotenv(resolve_path(".env"))
    api_key = os.getenv(llm_cfg.api_key_env, "").strip()
    if not api_key:
        raise EnvironmentError(
            f"Environment variable `{llm_cfg.api_key_env}` is not set. "
            "Set it in `.env` (local) or Hugging Face Spaces Secrets before running Stage 2."
        )
    return OpenAI(base_url=llm_cfg.base_url, api_key=api_key)


def run_stage2_extraction(
    pdf_path: str | Path,
    stage1_analysis: dict[str, Any],
    *,
    config: Stage2Config | None = None,
    client: OpenAI | None = None,
    include_tables: bool = True,
    sleep_fn: Callable[[float], None] = time.sleep,
    on_progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run Stage 2 hybrid table extraction + LLM extraction + deterministic verification."""
    cfg = config or Stage2Config()
    t0 = time.perf_counter()

    doc_meta = stage1_analysis["document"]
    doc_id = str(doc_meta["document_id"])
    climate_paragraphs: list[dict[str, Any]] = list(stage1_analysis.get("climate_paragraphs", []))
    positive_pages: list[int] = list(stage1_analysis["stage1_summary"].get("positive_pages", []))

    # Step 1: Selective Markdown table extraction ONLY on Stage 1 positive pages
    if include_tables and positive_pages:
        if on_progress:
            on_progress(f"Extracting Markdown tables from {len(positive_pages)} climate-positive pages...")
        extracted_tables, table_stats = extract_tables_from_pages(
            pdf_path=pdf_path,
            pages=positive_pages,
            document_id=doc_id,
            config=cfg.table_extraction,
        )
    else:
        extracted_tables = []
        table_stats = {
            "document_id": doc_id,
            "backend_configured": cfg.table_extraction.backend,
            "pages_requested": positive_pages if include_tables else [],
            "n_pages_scanned": 0,
            "raw_tables_found": 0,
            "tables_kept": 0,
            "dropped_reasons": {},
            "backend_tables_kept": {},
            "total_table_words": 0,
            "elapsed_seconds": 0.0,
        }

    total_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    n_api_requests = 0

    # Handle empty Stage 1 climate output gracefully (zero LLM calls)
    if not climate_paragraphs:
        extraction = StructuredClimateExtraction(
            company_name=None,
            reporting_period=None,
            executive_summary=ExecutiveSummary(
                overview=(
                    "No climate-related narrative paragraphs were detected by Stage 1 in this document; "
                    "Stage 2 LLM extraction was skipped to avoid unnecessary API calls."
                ),
                key_takeaways=[],
                notable_gaps_or_limitations=[
                    "No climate disclosures detected above the Stage 1 classification threshold."
                ],
            ),
        )
        verification = verify_extraction_evidence(extraction, climate_paragraphs, extracted_tables)
        token_savings = compute_stage2_token_savings(
            stage1_analysis=stage1_analysis,
            table_stats=table_stats,
            api_usage=total_usage,
            tokens_per_word_estimate=cfg.llm.tokens_per_word_estimate,
        )
        return {
            "document": doc_meta,
            "stage1_summary": stage1_analysis["stage1_summary"],
            "llm": {
                "provider": cfg.llm.provider,
                "model": cfg.llm.model,
                "reasoning_effort": cfg.llm.reasoning_effort,
                "temperature": cfg.llm.temperature,
                "n_chunks": 0,
                "api_requests": 0,
            },
            "table_extraction_stats": table_stats,
            "extracted_tables": [t.to_dict() for t in extracted_tables],
            "structured_extraction": extraction.model_dump(),
            "evidence_verification": verification,
            "token_savings": token_savings,
            "api_usage": total_usage,
            "timing": {
                "table_extraction_seconds": table_stats["elapsed_seconds"],
                "llm_seconds": 0.0,
                "stage2_total_seconds": round(time.perf_counter() - t0, 3),
                "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            },
        }

    # Step 2: Partition into word-budgeted chunks and call OpenAI-compatible LLM
    llm_client = client if client is not None else _build_openai_client(cfg.llm)
    chunks = partition_evidence_into_chunks(
        paragraphs=climate_paragraphs,
        tables=extracted_tables,
        max_words_per_chunk=cfg.llm.max_context_words_per_chunk,
    )

    t_llm0 = time.perf_counter()
    chunk_extractions: list[StructuredClimateExtraction] = []
    last_headers: dict[str, str] = {}

    for idx, (chunk_paras, chunk_tables) in enumerate(chunks, start=1):
        if on_progress:
            on_progress(
                f"Running Stage 2 LLM extraction (chunk {idx}/{len(chunks)}: "
                f"{len(chunk_paras)} paragraphs, {len(chunk_tables)} tables)..."
            )
        user_prompt = _format_evidence_chunk_prompt(
            document_meta=doc_meta,
            paragraphs=chunk_paras,
            tables=chunk_tables,
            chunk_index=idx,
            total_chunks=len(chunks),
        )
        content, last_headers, usage = _call_stage2_completion(
            client=llm_client,
            config=cfg.llm,
            system_prompt=EXTRACTION_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            sleep_fn=sleep_fn,
        )
        n_api_requests += 1
        for k in total_usage:
            total_usage[k] += usage[k]

        chunk_extractions.append(parse_structured_extraction(content))

        if idx < len(chunks):
            _pace_from_headers(
                last_headers,
                min_remaining_tokens_buffer=cfg.llm.min_remaining_tokens_buffer,
                sleep_fn=sleep_fn,
            )

    extraction = _merge_chunk_extractions(chunk_extractions)

    # If multiple chunks were processed, run a lightweight final synthesis pass for a cohesive Executive Summary
    if len(chunks) > 1:
        if on_progress:
            on_progress("Synthesizing unified evidence-grounded Executive Summary across chunks...")
        _pace_from_headers(
            last_headers,
            min_remaining_tokens_buffer=cfg.llm.min_remaining_tokens_buffer,
            sleep_fn=sleep_fn,
        )
        synth_payload = extraction.model_dump(exclude_none=True)
        synth_payload.pop("executive_summary", None)
        synth_prompt = (
            "Synthesize a concise unified Executive Summary strictly from these merged structured findings. "
            "Preserve exact evidence citations.\n\n"
            + json.dumps(synth_payload, ensure_ascii=False)
        )
        synth_content, _, synth_usage = _call_stage2_completion(
            client=llm_client,
            config=cfg.llm,
            system_prompt=SYNTHESIS_SYSTEM_PROMPT,
            user_prompt=synth_prompt,
            sleep_fn=sleep_fn,
        )
        n_api_requests += 1
        for k in total_usage:
            total_usage[k] += synth_usage[k]
        try:
            synth_dict = json.loads(_strip_json_fences(synth_content))
            extraction.executive_summary = ExecutiveSummary.model_validate(
                _salvage_summary(synth_dict)
            )
        except (json.JSONDecodeError, ValidationError) as exc:
            logger.warning("Chunk synthesis summary fallback used due to parse error: %s", exc)

    llm_elapsed = round(time.perf_counter() - t_llm0, 3)

    # Step 3: Deterministic Evidence Verification Layer
    if on_progress:
        on_progress("Verifying every extracted claim against exact Stage 1 paragraphs and tables...")
    verification = verify_extraction_evidence(
        extraction=extraction,
        climate_paragraphs=climate_paragraphs,
        extracted_tables=extracted_tables,
    )

    # Step 4: Token / word reduction statistics
    token_savings = compute_stage2_token_savings(
        stage1_analysis=stage1_analysis,
        table_stats=table_stats,
        api_usage=total_usage,
        tokens_per_word_estimate=cfg.llm.tokens_per_word_estimate,
    )

    stage2_total_elapsed = round(time.perf_counter() - t0, 3)
    logger.info(
        "Stage 2 complete (%s): %d metrics, %d targets, %d risks, %d gov, %d actions | "
        "verified=%d/%d claims (%.1f%%) | tokens=%d | %.2fs",
        doc_id,
        len(extraction.emissions_metrics),
        len(extraction.climate_targets),
        len(extraction.climate_risks),
        len(extraction.governance_and_frameworks),
        len(extraction.mitigation_actions),
        verification["verified_claims"],
        verification["total_claims"],
        verification["claim_verification_rate_pct"],
        total_usage["total_tokens"],
        stage2_total_elapsed,
    )

    return {
        "document": doc_meta,
        "stage1_summary": stage1_analysis["stage1_summary"],
        "llm": {
            "provider": cfg.llm.provider,
            "model": cfg.llm.model,
            "reasoning_effort": cfg.llm.reasoning_effort,
            "temperature": cfg.llm.temperature,
            "n_chunks": len(chunks),
            "api_requests": n_api_requests,
        },
        "table_extraction_stats": table_stats,
        "extracted_tables": [t.to_dict() for t in extracted_tables],
        "structured_extraction": extraction.model_dump(),
        "evidence_verification": verification,
        "token_savings": token_savings,
        "api_usage": total_usage,
        "timing": {
            "table_extraction_seconds": table_stats["elapsed_seconds"],
            "llm_seconds": llm_elapsed,
            "stage2_total_seconds": stage2_total_elapsed,
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
    }


def analyze_pdf_end_to_end(
    pdf_path: str | Path,
    *,
    classifier: Stage1Classifier | None = None,
    model_path: str | Path | None = None,
    threshold: float = DEFAULT_THRESHOLD,
    max_length: int = DEFAULT_MAX_LENGTH,
    batch_size: int = DEFAULT_BATCH_SIZE,
    device: str | None = None,
    data_config_path: str | Path = "configs/data.yaml",
    stage2_config: Stage2Config | None = None,
    llm_client: OpenAI | None = None,
    include_tables: bool = True,
    on_stage1_progress: Callable[[int, int], None] | None = None,
    on_stage2_progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run full end-to-end ClimateScope Stage 1 + Stage 2 pipeline on a corporate ESG PDF."""
    stage1_analysis = analyze_pdf_stage1(
        pdf_path=pdf_path,
        classifier=classifier,
        model_path=model_path,
        threshold=threshold,
        max_length=max_length,
        batch_size=batch_size,
        device=device,
        data_config_path=data_config_path,
        on_progress=on_stage1_progress,
    )
    stage2_result = run_stage2_extraction(
        pdf_path=pdf_path,
        stage1_analysis=stage1_analysis,
        config=stage2_config,
        client=llm_client,
        include_tables=include_tables,
        on_progress=on_stage2_progress,
    )
    return {
        "stage1": stage1_analysis,
        "stage2": stage2_result,
    }


# ---------------------------------------------------------------------------
# Markdown Rendering & Persistence
# ---------------------------------------------------------------------------


def _fmt_citations(evidence_list: list[dict[str, Any]]) -> str:
    seen: set[tuple[str, int]] = set()
    parts: list[str] = []
    for ev in evidence_list:
        key = (str(ev["source_id"]), int(ev["page"]))
        if key in seen:
            continue
        seen.add(key)
        parts.append(f"`{key[0]}` (p.{key[1]})")
    return ", ".join(parts)


def render_executive_summary_markdown(stage2_result: dict[str, Any]) -> str:
    """Render a clean, human-readable Markdown report from a Stage 2 result dict."""
    doc = stage2_result["document"]
    ext = stage2_result["structured_extraction"]
    ver = stage2_result["evidence_verification"]
    sav = stage2_result["token_savings"]
    llm = stage2_result["llm"]
    summary = ext["executive_summary"]

    company = ext.get("company_name") or doc.get("document_id", "Unknown Company")
    period = ext.get("reporting_period") or "Unspecified Period"

    lines: list[str] = [
        f"# ClimateScope Stage 2 Climate Analysis — {company} ({period})",
        "",
        f"> **Source PDF:** `{doc.get('filename', '')}` (`{doc.get('n_pages', '?')}` pages) | "
        f"**Stage 2 LLM:** `{llm.get('model')}` | "
        f"**Evidence Verification:** `{ver['verified_claims']}/{ver['total_claims']}` claims fully verified "
        f"(`{ver['claim_verification_rate_pct']}%`), `{ver['id_page_exact_citations']}/{ver['total_citations']}` exact ID+page citations (`{ver['id_page_exact_rate_pct']}%`)",
        "",
        "## 1. Executive Summary",
        "",
        summary["overview"],
        "",
    ]

    if summary.get("key_takeaways"):
        lines.append("### Key Takeaways")
        lines.append("")
        for item in summary["key_takeaways"]:
            lines.append(f"- {item['statement']} — *Evidence: {_fmt_citations(item['evidence'])}*")
        lines.append("")

    if summary.get("notable_gaps_or_limitations"):
        lines.append("### Notable Disclosure Gaps / Limitations")
        lines.append("")
        for gap in summary["notable_gaps_or_limitations"]:
            lines.append(f"- {gap}")
        lines.append("")

    lines.append("## 2. Emissions & Energy Metrics")
    lines.append("")
    if ext.get("emissions_metrics"):
        lines.append("| Scope | Metric | Value | Unit | Year | Note | Evidence |")
        lines.append("|---|---|---|---|---|---|---|")
        for m in ext["emissions_metrics"]:
            lines.append(
                f"| `{m['scope']}` | {m['metric_name']} | **{m['value']}** | "
                f"{m.get('unit') or '—'} | {m.get('reporting_year') or '—'} | "
                f"{m.get('methodology_or_note') or '—'} | {_fmt_citations(m['evidence'])} |"
            )
    else:
        lines.append("_No quantified emissions metrics extracted._")
    lines.append("")

    lines.append("## 3. Net-Zero & Interim Climate Targets")
    lines.append("")
    if ext.get("climate_targets"):
        lines.append("| Type | Target | Target Year | Baseline | Reduction / Goal | Progress | Validation | Evidence |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for t in ext["climate_targets"]:
            lines.append(
                f"| `{t['target_type']}` | {t['description']} | {t.get('target_year') or '—'} | "
                f"{t.get('baseline_year') or '—'} | {t.get('reduction_pct_or_value') or '—'} | "
                f"{t.get('status_or_progress') or '—'} | {t.get('external_validation') or '—'} | "
                f"{_fmt_citations(t['evidence'])} |"
            )
    else:
        lines.append("_No climate targets extracted._")
    lines.append("")

    lines.append("## 4. Physical & Transition Climate Risks")
    lines.append("")
    if ext.get("climate_risks"):
        for r in ext["climate_risks"]:
            meta_bits = [b for b in (r.get("time_horizon"), r.get("financial_or_operational_impact")) if b]
            suffix = f" ({'; '.join(meta_bits)})" if meta_bits else ""
            lines.append(
                f"- **[{r['risk_category']}] {r['title']}:** {r['description']}{suffix} — "
                f"*Evidence: {_fmt_citations(r['evidence'])}*"
            )
    else:
        lines.append("_No specific climate risks extracted._")
    lines.append("")

    lines.append("## 5. Climate Governance & Reporting Frameworks")
    lines.append("")
    if ext.get("governance_and_frameworks"):
        for g in ext["governance_and_frameworks"]:
            lines.append(
                f"- **[{g['category']}] {g['title']}:** {g['description']} — "
                f"*Evidence: {_fmt_citations(g['evidence'])}*"
            )
    else:
        lines.append("_No climate governance items extracted._")
    lines.append("")

    lines.append("## 6. Decarbonization & Mitigation Actions")
    lines.append("")
    if ext.get("mitigation_actions"):
        for a in ext["mitigation_actions"]:
            impact = f" *(Impact: {a['quantified_impact']})*" if a.get("quantified_impact") else ""
            lines.append(
                f"- **[{a['action_type']}] {a['title']}:** {a['description']}{impact} — "
                f"*Evidence: {_fmt_citations(a['evidence'])}*"
            )
    else:
        lines.append("_No mitigation actions extracted._")
    lines.append("")

    lines.extend(
        [
            "## 7. Two-Stage Efficiency & Token Reduction Report",
            "",
            "| Metric | Value |",
            "|---|---:|",
            f"| Full Document Scored Body Paragraphs | `{sav['full_doc_body_paragraphs']}` (`{sav['full_doc_body_words']:,}` words) |",
            f"| Stage 1 Climate-Positive Paragraphs | `{sav['stage1_climate_paragraphs']}` (`{sav['stage1_climate_words']:,}` words) |",
            f"| Stage 1 Narrative Word Reduction | **`{sav['stage1_narrative_word_reduction_pct']}%`** (`{sav['stage1_paragraph_reduction_pct']}%` paragraphs) |",
            f"| Selective Table Scan Pages | `{sav['positive_pages_scanned_for_tables']}/{sav['total_pdf_pages']}` pages (`{sav['table_page_scan_reduction_pct']}%` pages skipped) |",
            f"| Extracted Positive-Page Markdown Tables | `{sav['stage2_tables_extracted']}` tables (`{sav['stage2_table_words']:,}` words) |",
            f"| Net Stage 2 Hybrid Word Reduction vs Full Body | **`{sav['net_hybrid_word_reduction_pct_vs_full_doc']}%`** (`{sav['stage2_hybrid_input_words']:,}` vs `{sav['full_doc_body_words']:,}` words) |",
            f"| Estimated Full-Document Input Tokens (~1.33 tok/word) | `{sav['estimated_full_doc_tokens']:,}` |",
            f"| Estimated Stage 2 Hybrid Content Tokens | `{sav['estimated_stage2_hybrid_tokens']:,}` (est. `{sav['estimated_tokens_saved_hybrid']:,}` saved) |",
            f"| Actual Measured LLM Usage (`prompt / completion / total`) | `{sav['actual_llm_prompt_tokens']:,}` / `{sav['actual_llm_completion_tokens']:,}` / `{sav['actual_llm_total_tokens']:,}` |",
            "",
        ]
    )
    return "\n".join(lines)


def save_stage2_outputs(
    stage2_result: dict[str, Any],
    output_dir: str | Path,
) -> tuple[Path, Path, Path]:
    """Save `stage2_climate_extraction.json`, `executive_summary.md`, and `extracted_tables.md`."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    json_path = out_root / "stage2_climate_extraction.json"
    json_path.write_text(json.dumps(stage2_result, indent=2, ensure_ascii=False), encoding="utf-8")

    md_path = out_root / "executive_summary.md"
    md_path.write_text(render_executive_summary_markdown(stage2_result), encoding="utf-8")

    tables_md_lines = [
        f"# Selectively Extracted Markdown Tables — {stage2_result['document'].get('filename', '')}",
        "",
        f"> Extracted strictly from Stage 1 climate-positive pages: "
        f"`{stage2_result['table_extraction_stats'].get('pages_requested', [])}`",
        "",
    ]
    for tbl in stage2_result.get("extracted_tables", []):
        tables_md_lines.extend(
            [
                f"## `{tbl['table_id']}` (Page {tbl['page']}, {tbl['n_rows']}x{tbl['n_cols']}, backend=`{tbl['backend']}`, climate_signals={tbl['climate_signal_hits']})",
                "",
                tbl["markdown"],
                "",
            ]
        )
    if not stage2_result.get("extracted_tables"):
        tables_md_lines.append("_No tables kept from climate-positive pages._\n")

    tables_path = out_root / "extracted_tables.md"
    tables_path.write_text("\n".join(tables_md_lines), encoding="utf-8")

    logger.info("Stage 2 outputs saved -> %s, %s, %s", json_path, md_path, tables_path)
    return json_path, md_path, tables_path


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ClimateScope Stage 2 CLI: hybrid table extraction + LLM climate extraction & verification."
    )
    parser.add_argument("--pdf", type=str, required=True, help="Path to input corporate ESG/sustainability PDF.")
    parser.add_argument("--out", type=str, default="output", help="Output directory for Stage 1 & Stage 2 artifacts.")
    parser.add_argument(
        "--stage1-json",
        type=str,
        default=None,
        help="Optional path to an existing Stage 1 `climate_analysis.json` (skips re-running Stage 1).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Stage 1 model path or HF Hub ID (defaults to local winning E3@256).",
    )
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--device", type=str, default=None, choices=["cpu", "cuda"])
    parser.add_argument("--data-config", type=str, default="configs/data.yaml")
    parser.add_argument("--config", type=str, default="configs/extraction.yaml", help="Stage 2 extraction YAML config.")
    parser.add_argument("--llm-model", type=str, default=None, help="Override Stage 2 LLM model ID.")
    parser.add_argument(
        "--reasoning-effort",
        type=str,
        default=None,
        help="Override reasoning_effort (use 'none' to omit for non-reasoning models).",
    )
    parser.add_argument(
        "--table-backend",
        type=str,
        default=None,
        choices=["auto", "pymupdf", "pdfplumber"],
        help="Override selective table extraction backend.",
    )
    parser.add_argument(
        "--no-tables",
        action="store_true",
        help="Disable selective positive-page table extraction (narrative-only ablation).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_cfg = Stage2Config.from_yaml(args.config)

    if args.reasoning_effort is None:
        reasoning_effort = base_cfg.llm.reasoning_effort
    elif args.reasoning_effort.strip().lower() in ("", "none", "null", "off"):
        reasoning_effort = None
    else:
        reasoning_effort = args.reasoning_effort.strip()

    llm_cfg = Stage2LLMConfig(
        provider=base_cfg.llm.provider,
        base_url=base_cfg.llm.base_url,
        api_key_env=base_cfg.llm.api_key_env,
        model=args.llm_model or base_cfg.llm.model,
        reasoning_effort=reasoning_effort,
        temperature=base_cfg.llm.temperature,
        max_tokens=base_cfg.llm.max_tokens,
        max_retries=base_cfg.llm.max_retries,
        min_remaining_tokens_buffer=base_cfg.llm.min_remaining_tokens_buffer,
        max_context_words_per_chunk=base_cfg.llm.max_context_words_per_chunk,
        tokens_per_word_estimate=base_cfg.llm.tokens_per_word_estimate,
    )

    table_cfg = TableExtractionConfig(
        backend=args.table_backend or base_cfg.table_extraction.backend,
        min_rows=base_cfg.table_extraction.min_rows,
        min_cols=base_cfg.table_extraction.min_cols,
        min_non_empty_cells=base_cfg.table_extraction.min_non_empty_cells,
        min_fill_ratio=base_cfg.table_extraction.min_fill_ratio,
        min_alnum_chars=base_cfg.table_extraction.min_alnum_chars,
        max_cell_chars=base_cfg.table_extraction.max_cell_chars,
        max_avg_cell_words=base_cfg.table_extraction.max_avg_cell_words,
        max_rows_per_table=base_cfg.table_extraction.max_rows_per_table,
        max_tables_per_page=base_cfg.table_extraction.max_tables_per_page,
        max_tables_total=base_cfg.table_extraction.max_tables_total,
        max_chars_per_table=base_cfg.table_extraction.max_chars_per_table,
        min_climate_signal_hits=base_cfg.table_extraction.min_climate_signal_hits,
    )
    stage2_cfg = Stage2Config(table_extraction=table_cfg, llm=llm_cfg)

    out_dir = Path(args.out)
    if args.stage1_json:
        stage1_analysis = json.loads(Path(args.stage1_json).read_text(encoding="utf-8"))
    else:
        stage1_analysis = analyze_pdf_stage1(
            pdf_path=args.pdf,
            model_path=args.model,
            threshold=args.threshold,
            max_length=args.max_length,
            batch_size=args.batch_size,
            device=args.device,
            data_config_path=args.data_config,
        )
        save_stage1_outputs(stage1_analysis, out_dir)

    stage2_result = run_stage2_extraction(
        pdf_path=args.pdf,
        stage1_analysis=stage1_analysis,
        config=stage2_cfg,
        include_tables=not args.no_tables,
    )
    save_stage2_outputs(stage2_result, out_dir)


if __name__ == "__main__":
    main()
