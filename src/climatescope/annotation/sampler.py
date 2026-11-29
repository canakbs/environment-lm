"""Company-stratified hybrid annotation pool sampler (Phase 4).

Selects 600-800 narrative (`para_type == "body"`) paragraphs from
`data/processed/paragraphs.parquet` using:
  1. Strict `para_type == "body"` filtering.
  2. Water-filling company-stratified quotas with per-company caps so large
     reports (e.g., Bayer AG) do not dominate while small reports (e.g.,
     Lanthanein Resources, RWE AG) are preserved fairly.
  3. Optional pure-random unbiased sampling for designated holdout/test
     companies (`unbiased_companies`), ensuring test prevalence reflects
     real-world deployment without keyword-selection bias.
  4. Documented hybrid sampling (`random` + `keyword`-enriched) for remaining
     companies, recording `sampling_source`, `sampling_stratum`, and
     `matched_keywords` for full auditability (never shown during blind labeling).

Usage:
    python -m climatescope.annotation.sampler --dry-run
    python -m climatescope.annotation.sampler --unbiased-companies "Shell plc" "Sims Limited"
"""

from __future__ import annotations

import argparse
import csv
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from climatescope.utils import get_logger, load_config, resolve_path, set_seed

logger = get_logger(__name__)

DEFAULT_CLIMATE_KEYWORDS: tuple[str, ...] = (
    "climate",
    "ghg",
    "greenhouse",
    "co2",
    "co2e",
    "carbon",
    "emission",
    "emissions",
    "net-zero",
    "net zero",
    "decarbonize",
    "decarbonise",
    "decarbonization",
    "decarbonisation",
    "scope 1",
    "scope 2",
    "scope 3",
    "methane",
    "ch4",
    "tcfd",
    "issb",
    "sbti",
    "paris agreement",
    "global warming",
    "renewable energy",
    "renewable electricity",
    "energy transition",
    "clean energy",
    "low-carbon",
    "low carbon",
    "carbon-free",
    "ccs",
    "ccus",
    "carbon capture",
    "carbon offset",
    "carbon credit",
    "carbon pricing",
    "physical risk",
    "transition risk",
    "climate resilience",
    "fossil fuel",
)

POOL_COLUMNS: list[str] = [
    "paragraph_id",
    "document_id",
    "company",
    "sector",
    "report_year",
    "report_type",
    "page",
    "para_type",
    "n_words",
    "sampling_stratum",
    "sampling_source",
    "matched_keywords",
    "text",
]

SUMMARY_COLUMNS: list[str] = [
    "company",
    "sector",
    "available_body",
    "corpus_kw_hits",
    "corpus_kw_rate",
    "sampling_stratum",
    "sampled_total",
    "sampled_random",
    "sampled_keyword",
    "sampled_kw_hit_count",
    "sampled_kw_hit_rate",
]


@dataclass(frozen=True)
class SamplingConfig:
    """Configuration for Phase 4 company-stratified annotation sampling."""

    target_total: int = 750
    allowed_para_types: tuple[str, ...] = ("body",)
    max_per_company: int = 75
    random_ratio: float = 0.65
    unbiased_companies: tuple[str, ...] = ()
    unbiased_per_company: int = 90
    climate_keywords: tuple[str, ...] = field(default_factory=lambda: DEFAULT_CLIMATE_KEYWORDS)
    seed: int = 42

    def __post_init__(self) -> None:
        if self.target_total <= 0:
            raise ValueError(f"target_total must be positive, got {self.target_total}")
        if self.max_per_company <= 0:
            raise ValueError(f"max_per_company must be positive, got {self.max_per_company}")
        if self.unbiased_per_company <= 0:
            raise ValueError(
                f"unbiased_per_company must be positive, got {self.unbiased_per_company}"
            )
        if not (0.0 <= self.random_ratio <= 1.0):
            raise ValueError(f"random_ratio must be in [0, 1], got {self.random_ratio}")
        if not self.allowed_para_types:
            raise ValueError("allowed_para_types must be non-empty")

    @classmethod
    def from_dict(cls, cfg: dict[str, Any]) -> SamplingConfig:
        ann = cfg.get("annotation", {})
        return cls(
            target_total=int(ann.get("target_total", 750)),
            allowed_para_types=tuple(ann.get("allowed_para_types", ["body"])),
            max_per_company=int(ann.get("max_per_company", 75)),
            random_ratio=float(ann.get("random_ratio", 0.65)),
            unbiased_companies=tuple(ann.get("unbiased_companies", [])),
            unbiased_per_company=int(ann.get("unbiased_per_company", 90)),
            climate_keywords=tuple(ann.get("climate_keywords", DEFAULT_CLIMATE_KEYWORDS)),
            seed=int(cfg.get("seed", 42)),
        )


def compile_keyword_patterns(keywords: Sequence[str]) -> list[tuple[str, re.Pattern[str]]]:
    """Compile whole-word case-insensitive regex patterns for climate keywords."""
    compiled: list[tuple[str, re.Pattern[str]]] = []
    for kw in keywords:
        term = kw.strip()
        if not term:
            continue
        escaped = re.escape(term).replace(r"\ ", r"\s+")
        pattern = re.compile(rf"(?<!\w){escaped}(?!\w)", re.IGNORECASE)
        compiled.append((term, pattern))
    return compiled


def find_matched_keywords(
    text: str,
    compiled_patterns: Sequence[tuple[str, re.Pattern[str]]],
) -> list[str]:
    """Return all unique climate keywords matched in a paragraph text."""
    if not text:
        return []
    return [term for term, pattern in compiled_patterns if pattern.search(text)]


def compute_company_quotas(
    available_by_company: dict[str, int],
    target_total: int,
    max_per_company: int,
    unbiased_companies: Sequence[str] = (),
    unbiased_per_company: int = 90,
) -> dict[str, int]:
    """Allocate per-company quotas via deterministic water-filling with caps.

    Designated `unbiased_companies` receive `min(available, unbiased_per_company)`
    first so holdout test sets achieve sufficient unbiased positive counts.
    The remaining budget is distributed as evenly as possible across all other
    companies subject to `min(available, max_per_company)`.
    """
    if not available_by_company:
        raise ValueError("No companies available for sampling.")

    unbiased_set = set(unbiased_companies)
    unknown = sorted(unbiased_set - set(available_by_company))
    if unknown:
        valid = ", ".join(sorted(available_by_company))
        raise ValueError(
            f"Unknown unbiased_companies: {unknown}. Valid companies: [{valid}]"
        )

    quotas: dict[str, int] = {company: 0 for company in available_by_company}

    # Step 1: Allocate quotas to designated unbiased companies.
    for company in sorted(unbiased_set):
        quotas[company] = min(available_by_company[company], unbiased_per_company)

    assigned = sum(quotas.values())
    if assigned > target_total:
        logger.warning(
            "Unbiased company quotas (%d) exceed target_total (%d); scaling down proportionally.",
            assigned,
            target_total,
        )
        quotas = _water_fill(
            caps={c: quotas[c] for c in sorted(unbiased_set)},
            budget=target_total,
        )
        for c in available_by_company:
            quotas.setdefault(c, 0)
        return quotas

    # Step 2: Water-fill remaining budget across hybrid companies.
    hybrid_companies = sorted(set(available_by_company) - unbiased_set)
    remaining_budget = target_total - assigned
    if hybrid_companies and remaining_budget > 0:
        hybrid_caps = {
            c: min(available_by_company[c], max_per_company) for c in hybrid_companies
        }
        hybrid_quotas = _water_fill(caps=hybrid_caps, budget=remaining_budget)
        quotas.update(hybrid_quotas)

    total_allocated = sum(quotas.values())
    if total_allocated < target_total:
        logger.warning(
            "Allocated %d paragraphs (< target_total=%d) due to company caps/corpus size.",
            total_allocated,
            target_total,
        )
    return quotas


def _water_fill(caps: dict[str, int], budget: int) -> dict[str, int]:
    """Distribute `budget` as evenly as possible across keys respecting `caps`."""
    alloc = {k: 0 for k in caps}
    remaining = max(0, budget)

    while remaining > 0:
        eligible = [k for k in sorted(caps) if alloc[k] < caps[k]]
        if not eligible:
            break
        step = remaining // len(eligible)
        if step > 0:
            for k in eligible:
                add = min(step, caps[k] - alloc[k])
                alloc[k] += add
                remaining -= add
        else:
            # Distribute leftover units deterministically to companies with most headroom.
            eligible_by_headroom = sorted(
                eligible,
                key=lambda k: (-(caps[k] - alloc[k]), k),
            )
            for k in eligible_by_headroom[:remaining]:
                alloc[k] += 1
                remaining -= 1
    return alloc


def sample_annotation_pool(
    df: pd.DataFrame,
    config: SamplingConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sample a company-stratified annotation pool and return `(pool_df, summary_df)`."""
    required = {
        "paragraph_id",
        "document_id",
        "company",
        "sector",
        "report_year",
        "report_type",
        "page",
        "para_type",
        "n_words",
        "text",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Input dataframe missing required columns: {sorted(missing)}")

    filtered = df[df["para_type"].isin(config.allowed_para_types)].copy()
    if filtered.empty:
        raise ValueError(
            f"No paragraphs remaining after filtering para_type in {config.allowed_para_types}"
        )

    compiled_patterns = compile_keyword_patterns(config.climate_keywords)
    filtered["_matched_kw_list"] = filtered["text"].apply(
        lambda t: find_matched_keywords(str(t), compiled_patterns)
    )
    filtered["_has_kw"] = filtered["_matched_kw_list"].map(bool)

    available_by_company = (
        filtered.groupby("company")["paragraph_id"].count().to_dict()
    )
    quotas = compute_company_quotas(
        available_by_company=available_by_company,
        target_total=config.target_total,
        max_per_company=config.max_per_company,
        unbiased_companies=config.unbiased_companies,
        unbiased_per_company=config.unbiased_per_company,
    )

    rng = random.Random(config.seed)
    unbiased_set = set(config.unbiased_companies)
    sampled_frames: list[pd.DataFrame] = []
    summary_rows: list[dict[str, Any]] = []

    for company in sorted(available_by_company):
        comp_df = filtered[filtered["company"] == company].sort_values("paragraph_id").reset_index(drop=True)
        target_n = quotas[company]
        n_avail = len(comp_df)
        n_kw_corpus = int(comp_df["_has_kw"].sum())
        sector = str(comp_df.iloc[0]["sector"])

        is_unbiased = company in unbiased_set or config.random_ratio >= 1.0
        stratum = "unbiased_random" if is_unbiased else "hybrid"

        if target_n == 0:
            chosen_indices: list[int] = []
            sources: list[str] = []
        elif is_unbiased:
            chosen_indices = rng.sample(range(n_avail), target_n)
            sources = ["random"] * len(chosen_indices)
        else:
            n_random_target = int(round(target_n * config.random_ratio))
            n_random_target = max(0, min(target_n, n_random_target))
            n_kw_target = target_n - n_random_target

            all_indices = list(range(n_avail))
            random_indices = rng.sample(all_indices, n_random_target)
            used = set(random_indices)

            remaining_kw = [i for i in all_indices if i not in used and bool(comp_df.at[i, "_has_kw"])]
            n_kw_actual = min(n_kw_target, len(remaining_kw))
            kw_indices = rng.sample(remaining_kw, n_kw_actual) if n_kw_actual > 0 else []
            used.update(kw_indices)

            # Backfill any shortfall if fewer keyword hits remain than requested.
            shortfall = target_n - len(random_indices) - len(kw_indices)
            backfill_indices: list[int] = []
            if shortfall > 0:
                remaining_any = [i for i in all_indices if i not in used]
                backfill_indices = rng.sample(remaining_any, min(shortfall, len(remaining_any)))

            chosen_indices = random_indices + kw_indices + backfill_indices
            sources = (
                ["random"] * len(random_indices)
                + ["keyword"] * len(kw_indices)
                + ["random"] * len(backfill_indices)
            )

        if chosen_indices:
            comp_sample = comp_df.iloc[chosen_indices].copy()
            comp_sample["sampling_stratum"] = stratum
            comp_sample["sampling_source"] = sources
            comp_sample["matched_keywords"] = comp_sample["_matched_kw_list"].map(
                lambda kws: ";".join(kws)
            )
            sampled_frames.append(comp_sample)
            sampled_kw_hits = int(comp_sample["_has_kw"].sum())
            sampled_random = sum(1 for s in sources if s == "random")
            sampled_keyword = sum(1 for s in sources if s == "keyword")
        else:
            sampled_kw_hits = 0
            sampled_random = 0
            sampled_keyword = 0

        summary_rows.append(
            {
                "company": company,
                "sector": sector,
                "available_body": n_avail,
                "corpus_kw_hits": n_kw_corpus,
                "corpus_kw_rate": round(n_kw_corpus / n_avail, 4) if n_avail else 0.0,
                "sampling_stratum": stratum,
                "sampled_total": len(chosen_indices),
                "sampled_random": sampled_random,
                "sampled_keyword": sampled_keyword,
                "sampled_kw_hit_count": sampled_kw_hits,
                "sampled_kw_hit_rate": (
                    round(sampled_kw_hits / len(chosen_indices), 4) if chosen_indices else 0.0
                ),
            }
        )

    pool_df = pd.concat(sampled_frames, ignore_index=True) if sampled_frames else pd.DataFrame(columns=POOL_COLUMNS)
    # Shuffle deterministically for blind labeling so company/source order is randomized.
    shuffle_order = list(range(len(pool_df)))
    rng.shuffle(shuffle_order)
    pool_df = pool_df.iloc[shuffle_order][POOL_COLUMNS].reset_index(drop=True)

    # Strict integrity assertions.
    assert pool_df["paragraph_id"].is_unique, "Duplicate paragraph_id detected in annotation pool!"
    assert set(pool_df["para_type"]).issubset(set(config.allowed_para_types)), (
        "Disallowed para_type leaked into annotation pool!"
    )

    summary_df = (
        pd.DataFrame(summary_rows, columns=SUMMARY_COLUMNS)
        .sort_values(["sampling_stratum", "available_body", "company"], ascending=[False, False, True])
        .reset_index(drop=True)
    )
    return pool_df, summary_df


def write_sampling_summary(
    summary_df: pd.DataFrame,
    config: SamplingConfig,
    summary_csv: Path,
    summary_md: Path,
) -> tuple[Path, Path]:
    """Persist per-company sampling diagnostics (CSV + Markdown, zero raw text)."""
    summary_csv.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(summary_csv, index=False, encoding="utf-8")

    total_avail = int(summary_df["available_body"].sum())
    total_sampled = int(summary_df["sampled_total"].sum())
    total_random = int(summary_df["sampled_random"].sum())
    total_keyword = int(summary_df["sampled_keyword"].sum())
    total_kw_hits = int(summary_df["sampled_kw_hit_count"].sum())
    unbiased_list = ", ".join(config.unbiased_companies) if config.unbiased_companies else "None (uniform hybrid)"

    lines = [
        "# Phase 4 Annotation Sampling Summary",
        "",
        f"- **Seed:** `{config.seed}`",
        f"- **Allowed `para_type`:** `{', '.join(config.allowed_para_types)}`",
        f"- **Target total / Actual sampled:** `{config.target_total}` / **`{total_sampled}`** (from `{total_avail:,}` body paragraphs)",
        f"- **Hybrid company cap (`max_per_company`):** `{config.max_per_company}` | **Hybrid `random_ratio`:** `{config.random_ratio:.2f}`",
        f"- **Unbiased random-only companies:** `{unbiased_list}` (target `{config.unbiased_per_company}`/company)",
        f"- **Overall source split:** `{total_random}` random ({total_random / total_sampled:.1%}) | `{total_keyword}` keyword-enriched ({total_keyword / total_sampled:.1%})" if total_sampled else "- **Overall source split:** `0`",
        f"- **Overall keyword-match rate in sample:** `{total_kw_hits}/{total_sampled}` ({total_kw_hits / total_sampled:.1%})" if total_sampled else "",
        "",
        "| Company | Sector | Stratum | Avail Body | Corpus KW Rate | Sampled | Random | Keyword | Sample KW Rate |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]

    for _, r in summary_df.iterrows():
        lines.append(
            f"| {r['company']} | {r['sector']} | `{r['sampling_stratum']}` | "
            f"{int(r['available_body']):,} | {float(r['corpus_kw_rate']):.1%} | "
            f"**{int(r['sampled_total'])}** | {int(r['sampled_random'])} | "
            f"{int(r['sampled_keyword'])} | {float(r['sampled_kw_hit_rate']):.1%} |"
        )

    lines.append(
        f"| **TOTAL** | **{summary_df['sector'].nunique()} sectors** | — | "
        f"**{total_avail:,}** | — | **{total_sampled}** | **{total_random}** | "
        f"**{total_keyword}** | **{total_kw_hits / total_sampled:.1%}** |"
        if total_sampled
        else "| **TOTAL** | — | — | 0 | — | 0 | 0 | 0 | 0.0% |"
    )
    lines.append("")

    summary_md.parent.mkdir(parents=True, exist_ok=True)
    summary_md.write_text("\n".join(lines), encoding="utf-8")
    return summary_csv, summary_md


def run_sampler(
    data_config_path: str | Path = "configs/data.yaml",
    target_total: int | None = None,
    max_per_company: int | None = None,
    random_ratio: float | None = None,
    unbiased_companies: Sequence[str] | None = None,
    unbiased_per_company: int | None = None,
    seed: int | None = None,
    dry_run: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load corpus parquet, run stratified sampling, and optionally write outputs."""
    cfg = load_config(data_config_path)
    base_sampling = SamplingConfig.from_dict(cfg)

    sampling_cfg = SamplingConfig(
        target_total=target_total if target_total is not None else base_sampling.target_total,
        allowed_para_types=base_sampling.allowed_para_types,
        max_per_company=max_per_company if max_per_company is not None else base_sampling.max_per_company,
        random_ratio=random_ratio if random_ratio is not None else base_sampling.random_ratio,
        unbiased_companies=(
            tuple(unbiased_companies)
            if unbiased_companies is not None
            else base_sampling.unbiased_companies
        ),
        unbiased_per_company=(
            unbiased_per_company
            if unbiased_per_company is not None
            else base_sampling.unbiased_per_company
        ),
        climate_keywords=base_sampling.climate_keywords,
        seed=seed if seed is not None else base_sampling.seed,
    )
    set_seed(sampling_cfg.seed)

    parquet_path = resolve_path(cfg["paths"]["processed_parquet"])
    pool_csv = resolve_path(
        cfg["paths"].get("annotation_pool_csv", "data/annotations/annotation_pool.csv")
    )
    diagnostics_dir = resolve_path(cfg["paths"]["diagnostics_dir"])
    summary_csv = diagnostics_dir / "sampling_summary.csv"
    summary_md = diagnostics_dir / "sampling_summary.md"

    if not parquet_path.is_file():
        raise FileNotFoundError(
            f"Processed corpus parquet not found at {parquet_path}. Run Phase 3 build_corpus first."
        )

    df = pd.read_parquet(parquet_path)
    pool_df, summary_df = sample_annotation_pool(df=df, config=sampling_cfg)

    if dry_run:
        logger.info("Dry-run complete (%d paragraphs planned; no files written).", len(pool_df))
        print(summary_df.to_string(index=False))
        print(
            f"\nTotal sampled: {len(pool_df)} | "
            f"random: {int((pool_df['sampling_source'] == 'random').sum())} | "
            f"keyword: {int((pool_df['sampling_source'] == 'keyword').sum())}"
        )
        return pool_df, summary_df

    pool_csv.parent.mkdir(parents=True, exist_ok=True)
    pool_df.to_csv(pool_csv, index=False, encoding="utf-8", quoting=csv.QUOTE_MINIMAL)
    write_sampling_summary(
        summary_df=summary_df,
        config=sampling_cfg,
        summary_csv=summary_csv,
        summary_md=summary_md,
    )
    logger.info("Annotation pool written -> %s (%d paragraphs)", pool_csv, len(pool_df))
    logger.info("Sampling summary written -> %s and %s", summary_csv, summary_md)

    # Optionally export separated Gold (human val+test) and Silver (LLM train) pools.
    ann_cfg = cfg.get("annotation", {})
    gold_val_companies = list(ann_cfg.get("gold_val_companies", []))
    gold_test_companies = list(ann_cfg.get("gold_test_companies", []))
    if gold_val_companies or gold_test_companies:
        gold_pool_csv = resolve_path(
            cfg["paths"].get("gold_pool_csv", "data/annotations/gold_val_test_pool.csv")
        )
        silver_pool_csv = resolve_path(
            cfg["paths"].get("silver_train_pool_csv", "data/annotations/silver_train_pool.csv")
        )
        split_gold_silver_pools(
            pool_df=pool_df,
            gold_companies=gold_val_companies + gold_test_companies,
            gold_pool_csv=gold_pool_csv,
            silver_pool_csv=silver_pool_csv,
        )

    return pool_df, summary_df


def split_gold_silver_pools(
    pool_df: pd.DataFrame,
    gold_companies: Sequence[str],
    gold_pool_csv: Path,
    silver_pool_csv: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a shuffled annotation pool into Gold (human val+test) and Silver (LLM train) CSVs.

    Preserves the already-shuffled blind ordering within each output pool and verifies
    strict company-level disjointness between Gold and Silver.
    """
    gold_set = set(gold_companies)
    present_companies = set(pool_df["company"].unique())
    unknown = sorted(gold_set - present_companies)
    if unknown:
        raise ValueError(f"Unknown gold_companies not in pool: {unknown}")

    gold_df = pool_df[pool_df["company"].isin(gold_set)].reset_index(drop=True)
    silver_df = pool_df[~pool_df["company"].isin(gold_set)].reset_index(drop=True)

    assert not (set(gold_df["company"]) & set(silver_df["company"])), (
        "Company overlap detected between Gold and Silver pools!"
    )
    assert len(gold_df) + len(silver_df) == len(pool_df)

    gold_pool_csv.parent.mkdir(parents=True, exist_ok=True)
    silver_pool_csv.parent.mkdir(parents=True, exist_ok=True)
    gold_df.to_csv(gold_pool_csv, index=False, encoding="utf-8", quoting=csv.QUOTE_MINIMAL)
    silver_df.to_csv(silver_pool_csv, index=False, encoding="utf-8", quoting=csv.QUOTE_MINIMAL)

    logger.info(
        "Split Gold/Silver pools -> Gold (%d rows, %d companies): %s | Silver (%d rows, %d companies): %s",
        len(gold_df),
        gold_df["company"].nunique(),
        gold_pool_csv,
        len(silver_df),
        silver_df["company"].nunique(),
        silver_pool_csv,
    )
    return gold_df, silver_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sample a company-stratified annotation pool from paragraphs.parquet."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/data.yaml",
        help="Path to data YAML config (default: configs/data.yaml).",
    )
    parser.add_argument("--target-total", type=int, default=None, help="Total paragraphs to sample.")
    parser.add_argument(
        "--max-per-company",
        type=int,
        default=None,
        help="Cap per company for hybrid stratum.",
    )
    parser.add_argument(
        "--random-ratio",
        type=float,
        default=None,
        help="Fraction of random samples in hybrid companies (0.0-1.0).",
    )
    parser.add_argument(
        "--unbiased-companies",
        nargs="*",
        default=None,
        help="Company names to sample 100%% randomly (e.g. designated test companies).",
    )
    parser.add_argument(
        "--unbiased-per-company",
        type=int,
        default=None,
        help="Target sample count per unbiased company.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed override.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview per-company sampling table without writing files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_sampler(
        data_config_path=args.config,
        target_total=args.target_total,
        max_per_company=args.max_per_company,
        random_ratio=args.random_ratio,
        unbiased_companies=args.unbiased_companies,
        unbiased_per_company=args.unbiased_per_company,
        seed=args.seed,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
