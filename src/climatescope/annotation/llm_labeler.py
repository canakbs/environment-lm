"""LLM-assisted silver annotation pipeline using OpenAI-compatible APIs (Groq default).

Designed for Option 1 (Gold Val/Test = Human Blind, Silver Train = LLM Teacher):
  - Strictly follows `docs/annotation_guideline.md` (climate-only binary labels).
  - Micro-batches paragraphs (`batch_size=8`) to stay far below Groq Free Tier
    RPD/TPD limits while validating every item with Pydantic.
  - Reads live `x-ratelimit-*` headers for proactive TPM pacing, retries transient
    errors/429s with exponential backoff, and falls back to single-item calls if
    any batch omits an ID or returns invalid JSON.
  - Persists results atomically after every batch with full resume support.
  - Guardrail: refuses to write to the human `gold_labels.csv` file.

Usage:
    python -m climatescope.annotation.llm_labeler --limit 10
    python -m climatescope.annotation.llm_labeler
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal

from dotenv import load_dotenv
from openai import APIConnectionError, APITimeoutError, InternalServerError, OpenAI, RateLimitError
from pydantic import BaseModel, Field, ValidationError

from climatescope.annotation.labeler_cli import load_existing_labels, load_pool_rows
from climatescope.utils import get_logger, load_config, resolve_path

logger = get_logger(__name__)

SILVER_LABEL_COLUMNS: list[str] = [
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
    "confidence",
    "rationale",
    "label_source",
    "model_id",
    "labeled_at_utc",
    "text",
]

SYSTEM_PROMPT = """\
You are a strict NLP annotator for ClimateScope, classifying paragraphs from corporate ESG/sustainability reports into binary labels: 1 (Climate-Related) or 0 (Not Climate-Related).

CORE RULE:
Label 1 ONLY if the paragraph directly discusses climate change, greenhouse gas (GHG) emissions, climate mitigation/adaptation, decarbonization, energy transition tied to emissions/clean energy, or physical/transition climate risks. Judge strictly on the paragraph text shown.

LABEL 1 (CLIMATE-RELATED) — INCLUDE:
1. GHG emissions & accounting: CO2, CO2e, methane (CH4), N2O, Scope 1/2/3, carbon footprint/intensity, GHG inventories, methane LDAR or flaring reduction tied to GHG/methane.
2. Net-zero & decarbonization: net-zero, carbon neutral, SBTi, Paris Agreement (1.5C/2C), interim emissions targets, CCS/CCUS, carbon credits/offsets, carbon pricing/tax/ETS, carbon sequestration.
3. Clean energy transition: solar, wind, geothermal, green hydrogen, biofuels/SAF, renewable electricity/PPAs, 24/7 carbon-free energy, fleet electrification, coal phase-out, energy efficiency explicitly tied to emissions/clean energy.
4. Climate risks & governance: physical climate risks (extreme weather/drought/flood/heatwaves explicitly linked to climate change), transition risks, climate scenario analysis (IEA/IPCC), TCFD, ISSB S2, CDP Climate, climate-linked executive KPIs.
5. Mixed ESG paragraphs: label 1 if the paragraph contains at least one substantive climate disclosure (NOT a bare topic list like "our material topics include climate, ethics, and diversity" -> 0).

LABEL 0 (NOT CLIMATE-RELATED) — EXCLUDE:
1. Non-climate environment WITHOUT explicit GHG/climate link: freshwater/water stewardship, waste/landfill/recycling/plastic packaging, mining tailings, biodiversity/habitats/rehabilitation.
2. Local air/chemical pollutants (NOT GHGs): NOx, SOx, particulate matter (PM), VOCs, spills, dust, noise, generic HSE compliance mentioning "emissions to air, wastewater, waste".
3. Generic ESG/sustainability boilerplate with no climate substance.
4. Routine oil/gas/coal/mining/utility operations or glossary definitions without climate/emissions framing (e.g., coal calorific value/low sulfur/particulates without CO2 mention -> 0).
5. Social, safety (TRIR/LTIF), DEI, human rights, community, ethics, governance, financial results.

OUTPUT FORMAT:
Return ONLY a valid JSON object matching this exact schema:
{"items": [{"paragraph_id": "<exact id>", "label": 0 or 1, "confidence": "high" | "medium" | "low", "rationale": "<concise <=12-word reason>"}]}
Include every input paragraph_id exactly once. Do not omit any item."""


class ParagraphAnnotation(BaseModel):
    """Single validated LLM annotation record."""

    paragraph_id: str = Field(..., min_length=1)
    label: Literal[0, 1]
    confidence: Literal["high", "medium", "low"]
    rationale: str = Field(..., min_length=1, max_length=240)


class BatchAnnotationResponse(BaseModel):
    """Validated batch JSON payload returned by the LLM."""

    items: list[ParagraphAnnotation]


@dataclass(frozen=True)
class LLMLabelerConfig:
    """Configuration for OpenAI-compatible LLM silver labeling."""

    provider: str = "groq"
    base_url: str = "https://api.groq.com/openai/v1"
    api_key_env: str = "GROQ_API_KEY"
    model: str = "openai/gpt-oss-120b"
    reasoning_effort: str | None = "low"
    temperature: float = 0.0
    batch_size: int = 8
    max_tokens: int = 1800
    min_remaining_tokens_buffer: int = 2200
    max_retries: int = 5

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> LLMLabelerConfig:
        llm_cfg = cfg.get("annotation", {}).get("llm_labeling", {})
        effort = llm_cfg.get("reasoning_effort", "low")
        return cls(
            provider=str(llm_cfg.get("provider", "groq")),
            base_url=str(llm_cfg.get("base_url", "https://api.groq.com/openai/v1")),
            api_key_env=str(llm_cfg.get("api_key_env", "GROQ_API_KEY")),
            model=str(llm_cfg.get("model", "openai/gpt-oss-120b")),
            reasoning_effort=str(effort) if effort else None,
            temperature=float(llm_cfg.get("temperature", 0.0)),
            batch_size=int(llm_cfg.get("batch_size", 8)),
            max_tokens=int(llm_cfg.get("max_tokens", 1800)),
            min_remaining_tokens_buffer=int(llm_cfg.get("min_remaining_tokens_buffer", 2200)),
            max_retries=int(llm_cfg.get("max_retries", 5)),
        )


def parse_duration_seconds(value: str | None) -> float:
    """Parse Groq duration header strings such as '1.995s', '1m26.4s', '500ms' into seconds."""
    if not value:
        return 0.0
    text = value.strip().lower()
    try:
        return max(0.0, float(text))
    except ValueError:
        pass

    total = 0.0
    for amount, unit in re.findall(r"(\d+(?:\.\d+)?)(ms|h|m|s)", text):
        num = float(amount)
        if unit == "h":
            total += num * 3600.0
        elif unit == "m":
            total += num * 60.0
        elif unit == "s":
            total += num
        elif unit == "ms":
            total += num / 1000.0
    return total


def build_batch_user_prompt(batch_rows: list[dict[str, str]]) -> str:
    """Format a micro-batch of paragraphs as clean JSON input for the LLM."""
    payload = [
        {"paragraph_id": row["paragraph_id"], "text": row["text"].strip()}
        for row in batch_rows
    ]
    return (
        "Classify every paragraph below strictly according to the system rules. "
        "Return JSON with key \"items\" containing one object per paragraph_id.\n\n"
        + json.dumps(payload, ensure_ascii=False)
    )


def parse_batch_response(
    raw_content: str,
    expected_ids: list[str],
) -> tuple[dict[str, ParagraphAnnotation], list[str]]:
    """Parse & validate JSON response, returning `(valid_by_id, missing_ids)`."""
    content = (raw_content or "").strip()
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?\s*", "", content)
        content = re.sub(r"\s*```$", "", content)

    try:
        data = json.loads(content)
    except json.JSONDecodeError as exc:
        logger.warning("Malformed JSON from LLM: %s", exc)
        return {}, list(expected_ids)

    expected_set = set(expected_ids)
    valid_by_id: dict[str, ParagraphAnnotation] = {}

    try:
        parsed = BatchAnnotationResponse.model_validate(data)
        for item in parsed.items:
            if item.paragraph_id in expected_set and item.paragraph_id not in valid_by_id:
                valid_by_id[item.paragraph_id] = item
    except ValidationError:
        # Salvage any individually valid items before falling back on broken ones.
        raw_items = data.get("items", []) if isinstance(data, dict) else []
        if isinstance(raw_items, list):
            for raw_item in raw_items:
                try:
                    item = ParagraphAnnotation.model_validate(raw_item)
                    if item.paragraph_id in expected_set and item.paragraph_id not in valid_by_id:
                        valid_by_id[item.paragraph_id] = item
                except ValidationError:
                    continue

    missing = [pid for pid in expected_ids if pid not in valid_by_id]
    return valid_by_id, missing


def save_silver_labels_atomic(
    labels_csv: Path,
    pool_order: list[str],
    labels_by_id: dict[str, dict[str, str]],
) -> None:
    """Atomically write silver labels in deterministic pool order."""
    labels_csv.parent.mkdir(parents=True, exist_ok=True)
    ordered_ids = [pid for pid in pool_order if pid in labels_by_id]
    seen = set(ordered_ids)
    extra_ids = [pid for pid in labels_by_id if pid not in seen]

    fd, tmp_name = tempfile.mkstemp(
        prefix=".silver_tmp_",
        suffix=".csv",
        dir=str(labels_csv.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=SILVER_LABEL_COLUMNS, extrasaction="ignore")
            writer.writeheader()
            for pid in ordered_ids + extra_ids:
                row = labels_by_id[pid]
                writer.writerow({col: row.get(col, "") for col in SILVER_LABEL_COLUMNS})
        os.replace(tmp_path, labels_csv)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def build_silver_record(
    pool_row: dict[str, str],
    annotation: ParagraphAnnotation,
    provider: str,
    model_id: str,
) -> dict[str, str]:
    """Build a persisted silver label row combining pool metadata and validated LLM output."""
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
        "label": str(annotation.label),
        "confidence": annotation.confidence,
        "rationale": annotation.rationale.strip(),
        "label_source": f"llm_{provider}",
        "model_id": model_id,
        "labeled_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "text": pool_row.get("text", ""),
    }


def _call_chat_completion(
    client: OpenAI,
    config: LLMLabelerConfig,
    batch_rows: list[dict[str, str]],
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[str, dict[str, str], dict[str, int]]:
    """Invoke OpenAI-compatible chat completion with header inspection and retry/backoff."""
    kwargs: dict[str, Any] = {
        "model": config.model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_batch_user_prompt(batch_rows)},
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
            wait_s = max(retry_after + 1.0, min(60.0, 2.0 ** attempt))
            logger.warning(
                "Rate limit hit (attempt %d/%d). Sleeping %.1fs before retry...",
                attempt,
                config.max_retries,
                wait_s,
            )
            sleep_fn(wait_s)
        except (APITimeoutError, APIConnectionError, InternalServerError) as exc:
            last_error = exc
            wait_s = min(30.0, 2.0 ** attempt)
            logger.warning(
                "Transient API error (%s, attempt %d/%d). Sleeping %.1fs...",
                type(exc).__name__,
                attempt,
                config.max_retries,
                wait_s,
            )
            sleep_fn(wait_s)

    raise RuntimeError(
        f"LLM request failed after {config.max_retries} attempts: {last_error}"
    ) from last_error


def _pace_from_headers(
    headers: dict[str, str],
    min_remaining_tokens_buffer: int,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> float:
    """Proactively pause when remaining per-minute token headroom drops below buffer."""
    rem_tokens_raw = headers.get("x-ratelimit-remaining-tokens")
    reset_tokens_raw = headers.get("x-ratelimit-reset-tokens")
    if rem_tokens_raw is None:
        return 0.0
    try:
        rem_tokens = int(float(rem_tokens_raw))
    except ValueError:
        return 0.0

    if rem_tokens < min_remaining_tokens_buffer:
        reset_s = parse_duration_seconds(reset_tokens_raw)
        wait_s = max(2.0, min(65.0, reset_s + 0.75))
        logger.info(
            "TPM pacing: remaining=%d (< %d buffer); waiting %.1fs for token bucket reset...",
            rem_tokens,
            min_remaining_tokens_buffer,
            wait_s,
        )
        sleep_fn(wait_s)
        return wait_s
    return 0.0


def run_llm_labeler(
    pool_csv: Path,
    out_csv: Path,
    config: LLMLabelerConfig,
    limit: int | None = None,
    summary_json: Path | None = None,
    client: OpenAI | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    allow_gold_overwrite: bool = False,
) -> dict[str, Any]:
    """Run micro-batched LLM silver annotation with resume, fallback, and atomic writes."""
    if not allow_gold_overwrite and out_csv.name == "gold_labels.csv":
        raise ValueError(
            "Refusing to write LLM silver labels to `gold_labels.csv`! "
            "Gold labels must be created via blind human annotation (`labeler_cli`)."
        )

    pool_rows = load_pool_rows(pool_csv)
    pool_order = [r["paragraph_id"] for r in pool_rows]
    labels_by_id = load_existing_labels(out_csv)

    pending = [r for r in pool_rows if r["paragraph_id"] not in labels_by_id]
    if limit is not None:
        pending = pending[: max(0, limit)]

    if client is None:
        load_dotenv(resolve_path(".env"))
        api_key = os.getenv(config.api_key_env, "").strip()
        if not api_key:
            raise EnvironmentError(
                f"Environment variable `{config.api_key_env}` is not set. "
                "Add it to your local `.env` file before running llm_labeler."
            )
        client = OpenAI(base_url=config.base_url, api_key=api_key)

    total_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    n_requests = 0
    n_fallbacks = 0
    start_time = time.monotonic()

    if not pending:
        logger.info("All %d paragraphs in %s are already labeled in %s.", len(pool_rows), pool_csv.name, out_csv)
    else:
        total_batches = (len(pending) + config.batch_size - 1) // config.batch_size
        logger.info(
            "Starting LLM silver labeling: %d pending paragraphs (%d batches of up to %d) | model=%s",
            len(pending),
            total_batches,
            config.batch_size,
            config.model,
        )

        for batch_idx in range(total_batches):
            batch_rows = pending[
                batch_idx * config.batch_size : (batch_idx + 1) * config.batch_size
            ]
            expected_ids = [r["paragraph_id"] for r in batch_rows]
            row_lookup = {r["paragraph_id"]: r for r in batch_rows}

            content, headers, usage = _call_chat_completion(
                client=client,
                config=config,
                batch_rows=batch_rows,
                sleep_fn=sleep_fn,
            )
            n_requests += 1
            for k in total_usage:
                total_usage[k] += usage[k]

            valid_by_id, missing_ids = parse_batch_response(content, expected_ids)

            # Single-item fallback for any omitted or invalidly formatted IDs.
            if missing_ids:
                logger.warning(
                    "Batch %d/%d missed %d/%d items (%s); running single-item fallback...",
                    batch_idx + 1,
                    total_batches,
                    len(missing_ids),
                    len(expected_ids),
                    ", ".join(missing_ids),
                )
                for mid in missing_ids:
                    _pace_from_headers(
                        headers,
                        min_remaining_tokens_buffer=config.min_remaining_tokens_buffer,
                        sleep_fn=sleep_fn,
                    )
                    fb_content, headers, fb_usage = _call_chat_completion(
                        client=client,
                        config=config,
                        batch_rows=[row_lookup[mid]],
                        sleep_fn=sleep_fn,
                    )
                    n_requests += 1
                    n_fallbacks += 1
                    for k in total_usage:
                        total_usage[k] += fb_usage[k]
                    fb_valid, _ = parse_batch_response(fb_content, [mid])
                    if mid in fb_valid:
                        valid_by_id[mid] = fb_valid[mid]
                    else:
                        logger.error("Fallback failed for %s; leaving unlabeled for manual/retry pass.", mid)

            for pid, ann in valid_by_id.items():
                labels_by_id[pid] = build_silver_record(
                    pool_row=row_lookup[pid],
                    annotation=ann,
                    provider=config.provider,
                    model_id=config.model,
                )

            save_silver_labels_atomic(
                labels_csv=out_csv,
                pool_order=pool_order,
                labels_by_id=labels_by_id,
            )

            logger.info(
                "Batch %d/%d saved (%d/%d labeled | tokens_used=%d | rem_tpm=%s)",
                batch_idx + 1,
                total_batches,
                len(labels_by_id),
                len(pool_rows),
                total_usage["total_tokens"],
                headers.get("x-ratelimit-remaining-tokens", "?"),
            )

            # Pace before next batch if more batches remain.
            if batch_idx + 1 < total_batches:
                _pace_from_headers(
                    headers,
                    min_remaining_tokens_buffer=config.min_remaining_tokens_buffer,
                    sleep_fn=sleep_fn,
                )

    elapsed_s = round(time.monotonic() - start_time, 1)
    labeled_in_pool = [labels_by_id[pid] for pid in pool_order if pid in labels_by_id]
    n_pos = sum(1 for r in labeled_in_pool if str(r.get("label")) == "1")
    n_neg = sum(1 for r in labeled_in_pool if str(r.get("label")) == "0")
    conf_counts = {
        lvl: sum(1 for r in labeled_in_pool if r.get("confidence") == lvl)
        for lvl in ("high", "medium", "low")
    }

    stats: dict[str, Any] = {
        "pool_csv": str(pool_csv.name),
        "out_csv": str(out_csv.name),
        "provider": config.provider,
        "model": config.model,
        "reasoning_effort": config.reasoning_effort,
        "pool_total": len(pool_rows),
        "labeled_total": len(labeled_in_pool),
        "remaining": len(pool_rows) - len(labeled_in_pool),
        "label_1": n_pos,
        "label_0": n_neg,
        "positive_rate": round(n_pos / len(labeled_in_pool), 4) if labeled_in_pool else 0.0,
        "confidence_counts": conf_counts,
        "api_requests_this_run": n_requests,
        "single_item_fallbacks_this_run": n_fallbacks,
        "usage_this_run": total_usage,
        "elapsed_seconds_this_run": elapsed_s,
    }

    if summary_json is not None:
        summary_json.parent.mkdir(parents=True, exist_ok=True)
        summary_json.write_text(json.dumps(stats, indent=2), encoding="utf-8")
        logger.info("Silver labeling summary written -> %s", summary_json)

    logger.info(
        "Done -> labeled=%d/%d (1=%d [%.1f%%], 0=%d | conf: high=%d, med=%d, low=%d) | "
        "requests=%d | tokens=%d | %.1fs",
        stats["labeled_total"],
        stats["pool_total"],
        n_pos,
        stats["positive_rate"] * 100.0,
        n_neg,
        conf_counts["high"],
        conf_counts["medium"],
        conf_counts["low"],
        n_requests,
        total_usage["total_tokens"],
        elapsed_s,
    )
    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run LLM-assisted silver labeling on a ClimateScope annotation pool."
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
        help="Override input pool CSV (default: silver_train_pool_csv from config).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Override output labels CSV (default: silver_train_labels_csv from config).",
    )
    parser.add_argument("--model", type=str, default=None, help="Override LLM model ID.")
    parser.add_argument(
        "--reasoning-effort",
        type=str,
        default=None,
        help="Override reasoning_effort (use 'none' to omit parameter for non-reasoning models).",
    )
    parser.add_argument("--batch-size", type=int, default=None, help="Override micro-batch size.")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Label at most N pending paragraphs (useful for smoke-testing).",
    )
    parser.add_argument(
        "--summary-out",
        type=str,
        default=None,
        help="Optional path to write non-sensitive run stats JSON.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    base_llm = LLMLabelerConfig.from_dict(cfg)
    if args.reasoning_effort is None:
        reasoning_effort = base_llm.reasoning_effort
    elif args.reasoning_effort.strip().lower() in ("", "none", "null", "off"):
        reasoning_effort = None
    else:
        reasoning_effort = args.reasoning_effort.strip()

    llm_cfg = LLMLabelerConfig(
        provider=base_llm.provider,
        base_url=base_llm.base_url,
        api_key_env=base_llm.api_key_env,
        model=args.model or base_llm.model,
        reasoning_effort=reasoning_effort,
        temperature=base_llm.temperature,
        batch_size=args.batch_size if args.batch_size is not None else base_llm.batch_size,
        max_tokens=base_llm.max_tokens,
        min_remaining_tokens_buffer=base_llm.min_remaining_tokens_buffer,
        max_retries=base_llm.max_retries,
    )
    pool_csv = resolve_path(
        args.pool
        or cfg["paths"].get("silver_train_pool_csv", "data/annotations/silver_train_pool.csv")
    )
    out_csv = resolve_path(
        args.out
        or cfg["paths"].get("silver_train_labels_csv", "data/annotations/silver_train_labels.csv")
    )
    summary_json = resolve_path(args.summary_out) if args.summary_out else None

    run_llm_labeler(
        pool_csv=pool_csv,
        out_csv=out_csv,
        config=llm_cfg,
        limit=args.limit,
        summary_json=summary_json,
    )


if __name__ == "__main__":
    main()
