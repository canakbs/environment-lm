"""ClimateScope — Thin Streamlit Demo UI (Hugging Face Spaces & Local Ready).

Wraps our reproducible two-stage NLP pipeline without duplicating business logic:
- Stage 1 (`climatescope.inference.predict`): Layout-aware PDF extraction + FP32
  fine-tuned `E3@256` ClimateBERT-F classifier (local checkpoint or HF Model Hub ID).
- Stage 2 (`climatescope.extraction`): Selective Markdown table extraction strictly on
  Stage 1 climate-positive pages + Groq OpenAI-compatible LLM structured extraction,
  deterministic `(source_id, page, quote)` verification, and evidence-grounded summary.

Run locally:
    streamlit run app.py

Deploy on Hugging Face Spaces (Streamlit SDK, 16 GB RAM CPU):
    Set Space Variable: `CLIMATESCOPE_MODEL_ID=<your-hf-username>/climatescope-climatebert-f-256`
    Set Space Secret:   `GROQ_API_KEY=<your-groq-api-key>`
"""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

# Ensure `src/` is importable on Hugging Face Spaces where `streamlit run app.py` runs directly.
_REPO_ROOT = Path(__file__).resolve().parent
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import fitz
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from climatescope.extraction import (
    Stage2Config,
    Stage2LLMConfig,
    TableExtractionConfig,
    render_executive_summary_markdown,
    run_stage2_extraction,
)
from climatescope.inference.predict import (
    DEFAULT_MAX_LENGTH,
    DEFAULT_THRESHOLD,
    Stage1Classifier,
    analyze_pdf_stage1,
    resolve_default_model_ref,
)

load_dotenv(_REPO_ROOT / ".env")

DEFAULT_HF_PLACEHOLDER_HINT = "canakbs/climatescope-climatebert-f-256"
MAX_UPLOAD_MB = 40


# ---------------------------------------------------------------------------
# Pure Helpers (Testable Without Launching Streamlit Server)
# ---------------------------------------------------------------------------


def check_groq_available() -> bool:
    """Return True when `GROQ_API_KEY` is configured in the environment."""
    return bool(os.getenv("GROQ_API_KEY", "").strip())


def resolve_stage1_model_source(explicit_ref: str | None = None) -> tuple[str | None, str | None]:
    """Resolve Stage 1 model path or HF Model Hub ID, returning `(model_ref, error_msg)`."""
    try:
        return resolve_default_model_ref(explicit_ref), None
    except FileNotFoundError as exc:
        return None, str(exc)


def format_climate_paragraphs_csv(climate_paragraphs: list[dict[str, Any]]) -> bytes:
    """Serialize Stage 1 climate paragraphs to UTF-8 CSV bytes for download."""
    cols = ["document_id", "paragraph_id", "page", "n_words", "prob_climate", "label", "text"]
    df = pd.DataFrame(climate_paragraphs, columns=cols) if climate_paragraphs else pd.DataFrame(columns=cols)
    return df.to_csv(index=False).encode("utf-8")


def _draw_demo_table(
    page: fitz.Page,
    x0: float,
    y0: float,
    col_widths: list[float],
    row_height: float,
    rows: list[list[str]],
) -> None:
    n_rows = len(rows)
    n_cols = len(col_widths)
    total_w = sum(col_widths)
    total_h = n_rows * row_height

    shape = page.new_shape()
    for r in range(n_rows + 1):
        y = y0 + r * row_height
        shape.draw_line(fitz.Point(x0, y), fitz.Point(x0 + total_w, y))
    cx = x0
    for c in range(n_cols + 1):
        shape.draw_line(fitz.Point(cx, y0), fitz.Point(cx, y0 + total_h))
        if c < n_cols:
            cx += col_widths[c]
    shape.finish(color=(0.15, 0.15, 0.15), width=0.75)
    shape.commit()

    for r_idx, row in enumerate(rows):
        cx = x0
        for c_idx, cell_text in enumerate(row):
            rect = fitz.Rect(
                cx + 4,
                y0 + r_idx * row_height + 4,
                cx + col_widths[c_idx] - 4,
                y0 + (r_idx + 1) * row_height - 2,
            )
            page.insert_textbox(rect, cell_text, fontsize=9.2)
            cx += col_widths[c_idx]


def build_sample_demo_pdf_bytes() -> bytes:
    """Generate a synthetic 3-page corporate ESG PDF in memory for 1-click demo testing."""
    doc = fitz.open()

    # Page 1: Climate targets, TCFD governance, and Scope 1/2/3 + renewable table
    p1 = doc.new_page()
    p1.insert_textbox(
        fitz.Rect(50, 48, 545, 80),
        "Meridian Industrial Group — FY24 Sustainability & Climate Overview (Synthetic Demo)",
        fontsize=13,
    )
    p1.insert_textbox(
        fitz.Rect(50, 88, 545, 225),
        (
            "Meridian Industrial Group has committed to achieving net-zero Scope 1 and Scope 2 "
            "greenhouse gas emissions across all global operations by 2050, supported by a validated "
            "Science Based Targets initiative (SBTi) interim goal to cut operational emissions by "
            "45 percent by 2030 against our FY20 baseline. Our TCFD-aligned climate governance "
            "framework assigns direct Board Sustainability Committee oversight and links 15 percent "
            "of executive annual bonuses to verified decarbonization milestones."
        ),
        fontsize=10.5,
    )
    _draw_demo_table(
        p1,
        x0=50,
        y0=240,
        col_widths=[195, 95, 95, 110],
        row_height=28,
        rows=[
            ["Climate & Energy KPI", "FY20 Baseline", "FY24 Actual", "FY30 Target"],
            ["Scope 1 Direct GHG (tCO2e)", "182,400", "129,500", "98,000"],
            ["Scope 2 Market-Based (tCO2e)", "94,600", "31,200", "0"],
            ["Scope 3 Value Chain (tCO2e)", "1,420,000", "1,285,000", "995,000"],
            ["Renewable Electricity Share (%)", "18%", "79%", "100%"],
        ],
    )
    p1.insert_textbox(
        fitz.Rect(50, 415, 545, 530),
        (
            "In FY24, we commissioned 42 MW of onsite solar arrays and signed three long-term "
            "wind power purchase agreements across Europe and North America, reducing market-based "
            "Scope 2 emissions by 67 percent since FY20. Additionally, electrifying 35 heavy yard "
            "material handlers is projected to abate 3,100 tonnes of CO2e annually."
        ),
        fontsize=10.5,
    )

    # Page 2: Non-climate HR, workplace safety, and water/packaging paragraphs + non-climate table
    p2 = doc.new_page()
    p2.insert_textbox(
        fitz.Rect(50, 55, 545, 190),
        (
            "Employee health, occupational safety, and inclusive workplace culture remained core "
            "operational priorities throughout FY24. Over sixteen thousand employees completed "
            "mandatory safety leadership workshops, and our independent audit committee reviewed "
            "anti-bribery compliance, whistleblower channels, and regional scholarship grants."
        ),
        fontsize=10.5,
    )
    _draw_demo_table(
        p2,
        x0=50,
        y0=205,
        col_widths=[210, 110, 110],
        row_height=28,
        rows=[
            ["Workforce & Safety Indicator", "FY23", "FY24"],
            ["Total Recordable Injury Rate (TRIR)", "1.14", "0.96"],
            ["Women in Senior Leadership (%)", "31%", "34%"],
            ["Ethics Training Completion (%)", "98%", "100%"],
        ],
    )
    p2.insert_textbox(
        fitz.Rect(50, 345, 545, 480),
        (
            "Water stewardship and municipal packaging recycling initiatives across our bottling "
            "plants reduced freshwater withdrawals by nine percent compared with the prior year. "
            "Site environmental teams also maintained strict compliance with local noise limits, "
            "stormwater filtration permits, and biodiversity habitat restoration guidelines."
        ),
        fontsize=10.5,
    )

    # Page 3: Climate physical & transition risks + non-climate governance paragraph
    p3 = doc.new_page()
    p3.insert_textbox(
        fitz.Rect(50, 55, 545, 200),
        (
            "Using IPCC SSP2-4.5 and IEA Net Zero 2050 climate scenarios over short (2030) and "
            "long-term (2050) horizons, we assessed acute physical risks including coastal storm "
            "surges and extreme heatwaves alongside transition policy risks from the EU Carbon "
            "Border Adjustment Mechanism (CBAM) and expanding carbon pricing regimes."
        ),
        fontsize=10.5,
    )
    p3.insert_textbox(
        fitz.Rect(50, 225, 545, 360),
        (
            "Board independence stood at 80 percent during the reporting period, with twelve formal "
            "audit and nomination committee sessions convened. Supplier payment terms, cybersecurity "
            "penetration audits, and regional community volunteering hours were reviewed quarterly "
            "in accordance with local corporate governance listing standards."
        ),
        fontsize=10.5,
    )

    buf = io.BytesIO()
    doc.save(buf)
    doc.close()
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Cached Model Resource
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner="Loading Stage 1 ClimateBERT-F (E3@256, FP32)...")
def load_cached_stage1_classifier(model_ref: str, max_length: int = DEFAULT_MAX_LENGTH) -> Stage1Classifier:
    return Stage1Classifier(model_ref=model_ref, max_length=max_length)


# ---------------------------------------------------------------------------
# Streamlit UI Rendering
# ---------------------------------------------------------------------------


def _render_evidence_badges(evidence_list: list[dict[str, Any]]) -> str:
    seen: set[tuple[str, int]] = set()
    parts: list[str] = []
    for ev in evidence_list:
        key = (str(ev["source_id"]), int(ev["page"]))
        if key not in seen:
            seen.add(key)
            parts.append(f"`{key[0]}` (p.{key[1]})")
    return ", ".join(parts)


def _render_results(stage1: dict[str, Any], stage2: dict[str, Any] | None) -> None:
    s1 = stage1["stage1_summary"]
    doc = stage1["document"]

    st.success(
        f"Analyzed **{doc['filename']}** ({doc['n_pages']} pages) — "
        f"Stage 1 scored `{s1['n_scored_paragraphs']}` body paragraphs in `{s1['elapsed_seconds']}s` "
        f"(`{s1['throughput_para_per_sec']} para/s` on `{stage1['model']['device']}`)."
    )

    # Top-level KPI row
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Climate Paragraphs",
        f"{s1['n_climate_paragraphs']} / {s1['n_scored_paragraphs']}",
        f"{s1['climate_ratio_pct']}% of body text",
    )
    c2.metric(
        "Stage 1 Word Reduction",
        f"{s1['word_reduction_pct']}%",
        f"{s1['passed_words']:,} / {s1['total_words']:,} words kept",
    )
    if stage2 is not None:
        sav = stage2["token_savings"]
        ver = stage2["evidence_verification"]
        c3.metric(
            "Net Hybrid Reduction",
            f"{sav['net_hybrid_word_reduction_pct_vs_full_doc']}%",
            f"+{sav['stage2_tables_extracted']} climate tables ({sav['stage2_table_words']}w)",
        )
        c4.metric(
            "Evidence Verified",
            f"{ver['verified_claims']} / {ver['total_claims']}",
            f"{ver['id_page_exact_rate_pct']}% exact ID+page",
        )
    else:
        c3.metric("Positive Pages", f"{s1['n_positive_pages']} / {doc['n_pages']}")
        c4.metric("Stage 2 LLM", "Disabled", "Stage 1-only mode")

    tabs = st.tabs(
        [
            "Executive Summary & Savings",
            "Structured Climate Data",
            "Stage 1 Paragraphs",
            "Extracted Tables",
            "Evidence Audit & Export",
        ]
    )

    # Tab 1: Executive Summary & Two-Stage Efficiency
    with tabs[0]:
        if stage2 is not None:
            ext = stage2["structured_extraction"]
            summary = ext["executive_summary"]
            company = ext.get("company_name") or doc["document_id"]
            period = ext.get("reporting_period") or "Unspecified Period"
            st.subheader(f"{company} — {period}")
            st.markdown(summary["overview"])

            if summary.get("key_takeaways"):
                st.markdown("#### Key Evidence-Backed Takeaways")
                for item in summary["key_takeaways"]:
                    st.markdown(
                        f"- {item['statement']}  \n"
                        f"  *Evidence:* {_render_evidence_badges(item['evidence'])}"
                    )

            if summary.get("notable_gaps_or_limitations"):
                st.markdown("#### Notable Disclosure Gaps / Limitations")
                for gap in summary["notable_gaps_or_limitations"]:
                    st.markdown(f"- {gap}")

            st.divider()
            st.markdown("#### Two-Stage Efficiency & Token Reduction")
            sav = stage2["token_savings"]
            eff_df = pd.DataFrame(
                [
                    ("Full Document Body Paragraphs", f"{sav['full_doc_body_paragraphs']} ({sav['full_doc_body_words']:,} words)"),
                    ("Stage 1 Climate Paragraphs", f"{sav['stage1_climate_paragraphs']} ({sav['stage1_climate_words']:,} words)"),
                    ("Stage 1 Narrative Word Reduction", f"{sav['stage1_narrative_word_reduction_pct']}%"),
                    ("Selective Table Pages Scanned", f"{sav['positive_pages_scanned_for_tables']} / {sav['total_pdf_pages']} ({sav['table_page_scan_reduction_pct']}% skipped)"),
                    ("Kept Positive-Page Climate Tables", f"{sav['stage2_tables_extracted']} tables ({sav['stage2_table_words']:,} words)"),
                    ("Net Hybrid Word Reduction vs Full Doc", f"{sav['net_hybrid_word_reduction_pct_vs_full_doc']}%"),
                    ("Est. Full-Doc vs Hybrid Content Tokens", f"{sav['estimated_full_doc_tokens']:,} -> {sav['estimated_stage2_hybrid_tokens']:,} (est. {sav['estimated_tokens_saved_hybrid']:,} saved)"),
                    ("Actual LLM API Usage (prompt / completion / total)", f"{sav['actual_llm_prompt_tokens']:,} / {sav['actual_llm_completion_tokens']:,} / {sav['actual_llm_total_tokens']:,}"),
                ],
                columns=["Metric", "Value"],
            )
            st.dataframe(eff_df, use_container_width=True, hide_index=True)
        else:
            st.info(
                "Stage 2 LLM extraction was skipped. Enable **Stage 2 LLM Extraction** in the sidebar "
                "(with `GROQ_API_KEY` configured) to generate structured JSON, selective Markdown tables, "
                "deterministic evidence verification, and an executive summary."
            )

    # Tab 2: Structured Climate Data
    with tabs[1]:
        if stage2 is None:
            st.info("Enable Stage 2 LLM Extraction in the sidebar to view structured climate disclosures.")
        else:
            ext = stage2["structured_extraction"]

            st.markdown("### Emissions & Energy Metrics")
            if ext["emissions_metrics"]:
                rows = [
                    {
                        "Scope": m["scope"],
                        "Metric": m["metric_name"],
                        "Value": m["value"],
                        "Unit": m.get("unit") or "—",
                        "Year": m.get("reporting_year") or "—",
                        "Note": m.get("methodology_or_note") or "—",
                        "Evidence": ", ".join(f"{e['source_id']} (p.{e['page']})" for e in m["evidence"]),
                    }
                    for m in ext["emissions_metrics"]
                ]
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            else:
                st.caption("No quantified emissions metrics extracted.")

            st.markdown("### Net-Zero & Interim Climate Targets")
            if ext["climate_targets"]:
                rows = [
                    {
                        "Type": t["target_type"],
                        "Description": t["description"],
                        "Target Year": t.get("target_year") or "—",
                        "Baseline": t.get("baseline_year") or "—",
                        "Goal": t.get("reduction_pct_or_value") or "—",
                        "Progress": t.get("status_or_progress") or "—",
                        "Validation": t.get("external_validation") or "—",
                        "Evidence": ", ".join(f"{e['source_id']} (p.{e['page']})" for e in t["evidence"]),
                    }
                    for t in ext["climate_targets"]
                ]
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            else:
                st.caption("No climate targets extracted.")

            col_r, col_g = st.columns(2)
            with col_r:
                st.markdown("### Physical & Transition Climate Risks")
                if ext["climate_risks"]:
                    for r in ext["climate_risks"]:
                        st.markdown(
                            f"**[{r['risk_category']}] {r['title']}**  \n"
                            f"{r['description']}  \n"
                            f"*Evidence:* {_render_evidence_badges(r['evidence'])}"
                        )
                else:
                    st.caption("No climate risks extracted.")
            with col_g:
                st.markdown("### Governance & Frameworks")
                if ext["governance_and_frameworks"]:
                    for g in ext["governance_and_frameworks"]:
                        st.markdown(
                            f"**[{g['category']}] {g['title']}**  \n"
                            f"{g['description']}  \n"
                            f"*Evidence:* {_render_evidence_badges(g['evidence'])}"
                        )
                else:
                    st.caption("No climate governance items extracted.")

            st.markdown("### Decarbonization & Mitigation Actions")
            if ext["mitigation_actions"]:
                for a in ext["mitigation_actions"]:
                    impact = f" *(Impact: {a['quantified_impact']})*" if a.get("quantified_impact") else ""
                    st.markdown(
                        f"- **[{a['action_type']}] {a['title']}:** {a['description']}{impact}  \n"
                        f"  *Evidence:* {_render_evidence_badges(a['evidence'])}"
                    )
            else:
                st.caption("No mitigation actions extracted.")

    # Tab 3: Stage 1 Classified Paragraphs
    with tabs[2]:
        climate_paras = stage1.get("climate_paragraphs", [])
        st.caption(
            f"Showing `{len(climate_paras)}` climate-positive `body` paragraphs across "
            f"`{s1['n_positive_pages']}` pages: `{s1['positive_pages']}`"
        )
        if climate_paras:
            min_prob_filter = st.slider("Filter by minimum Stage 1 probability", 0.0, 1.0, float(stage1["model"]["threshold"]), 0.01)
            filtered = [p for p in climate_paras if float(p["prob_climate"]) >= min_prob_filter]
            para_df = pd.DataFrame(filtered)[["paragraph_id", "page", "prob_climate", "n_words", "text"]]
            st.dataframe(para_df, use_container_width=True, hide_index=True)
        else:
            st.warning("No paragraphs exceeded the Stage 1 classification threshold.")

    # Tab 4: Selectively Extracted Tables
    with tabs[3]:
        if stage2 is None:
            st.info("Enable Stage 2 to run selective Markdown table extraction on climate-positive pages.")
        else:
            tstats = stage2["table_extraction_stats"]
            st.caption(
                f"Scanned `{tstats['n_pages_scanned']}` climate-positive pages -> kept "
                f"`{tstats['tables_kept']}/{tstats['raw_tables_found']}` climate-relevant Markdown tables "
                f"(`{tstats['total_table_words']}` words, `{tstats['elapsed_seconds']}s`)."
            )
            if stage2["extracted_tables"]:
                for tbl in stage2["extracted_tables"]:
                    with st.expander(
                        f"{tbl['table_id']} — Page {tbl['page']} ({tbl['n_rows']}x{tbl['n_cols']}, "
                        f"backend={tbl['backend']}, climate_signals={tbl['climate_signal_hits']})",
                        expanded=True,
                    ):
                        st.markdown(tbl["markdown"])
            else:
                st.info("No climate-relevant structured tables were kept on the climate-positive pages.")

    # Tab 5: Deterministic Verification & Export
    with tabs[4]:
        if stage2 is not None:
            ver = stage2["evidence_verification"]
            st.markdown("### Deterministic Evidence Verification Report")
            v1, v2, v3, v4 = st.columns(4)
            v1.metric("Fully Verified Claims", f"{ver['verified_claims']} / {ver['total_claims']}", f"{ver['claim_verification_rate_pct']}%")
            v2.metric("Exact ID+Page Citations", f"{ver['id_page_exact_citations']} / {ver['total_citations']}", f"{ver['id_page_exact_rate_pct']}%")
            v3.metric("Partial / Flagged", ver["partial_claims"])
            v4.metric("Unverified / Missing ID", ver["unverified_claims"])

            sec_df = pd.DataFrame(
                [{"Section": k, **v} for k, v in ver["section_breakdown"].items()]
            )
            st.dataframe(sec_df, use_container_width=True, hide_index=True)

            if ver["flagged_items"]:
                with st.expander(f"Inspect {len(ver['flagged_items'])} flagged item(s)", expanded=False):
                    st.json(ver["flagged_items"])
            else:
                st.success("Zero flagged or unverified claims — every extracted citation passed exact ID, page, and quote grounding checks.")

        st.divider()
        st.markdown("### Download Artifacts")
        dl1, dl2, dl3, dl4 = st.columns(4)
        s1_export = {k: v for k, v in stage1.items() if k != "all_paragraphs"}
        dl1.download_button(
            "Stage 1 JSON",
            data=json.dumps(s1_export, indent=2, ensure_ascii=False).encode("utf-8"),
            file_name=f"{doc['document_id']}_climate_analysis.json",
            mime="application/json",
            use_container_width=True,
        )
        dl2.download_button(
            "Stage 1 CSV",
            data=format_climate_paragraphs_csv(stage1.get("climate_paragraphs", [])),
            file_name=f"{doc['document_id']}_climate_paragraphs.csv",
            mime="text/csv",
            use_container_width=True,
        )
        if stage2 is not None:
            dl3.download_button(
                "Stage 2 JSON",
                data=json.dumps(stage2, indent=2, ensure_ascii=False).encode("utf-8"),
                file_name=f"{doc['document_id']}_stage2_extraction.json",
                mime="application/json",
                use_container_width=True,
            )
            dl4.download_button(
                "Executive Summary (.md)",
                data=render_executive_summary_markdown(stage2).encode("utf-8"),
                file_name=f"{doc['document_id']}_executive_summary.md",
                mime="text/markdown",
                use_container_width=True,
            )


def main() -> None:
    st.set_page_config(
        page_title="ClimateScope — Two-Stage ESG Climate Analyzer",
        page_icon="🌍",
        layout="wide",
    )

    st.title("ClimateScope — Two-Stage Corporate ESG Climate Analyzer")
    st.markdown(
        "**Stage 1** filters corporate sustainability/ESG PDFs locally using a fine-tuned FP32 "
        "`ClimateBERT-F` (`E3@256`, `Macro F1 = 0.9275 ± 0.0045` on unseen companies, ~78–82% word reduction). "
        "**Stage 2** selectively extracts Markdown tables from climate-positive pages only and synthesizes "
        "Pydantic-validated structured climate disclosures with deterministic `(source_id, page, quote)` verification."
    )

    # Sidebar controls
    with st.sidebar:
        st.header("Pipeline Settings")
        model_ref, model_err = resolve_stage1_model_source()
        if model_ref:
            st.caption(f"Stage 1 Model: `{model_ref}`")
        else:
            st.error(
                f"Stage 1 model not found locally. Set `CLIMATESCOPE_MODEL_ID` "
                f"(e.g., `{DEFAULT_HF_PLACEHOLDER_HINT}`)."
            )

        threshold = st.slider(
            "Stage 1 Climate Threshold",
            min_value=0.10,
            max_value=0.95,
            value=float(DEFAULT_THRESHOLD),
            step=0.05,
            help="Paragraphs with P(climate) >= threshold pass to Stage 2 (default 0.50).",
        )

        groq_ready = check_groq_available()
        enable_stage2 = st.toggle(
            "Enable Stage 2 LLM Extraction",
            value=groq_ready,
            disabled=not groq_ready,
            help="Requires GROQ_API_KEY in `.env` or Hugging Face Spaces Secrets.",
        )
        if not groq_ready:
            st.warning("`GROQ_API_KEY` not detected — running in Stage 1-only mode.")

        include_tables = st.toggle(
            "Selective Positive-Page Tables",
            value=True,
            disabled=not enable_stage2,
            help="Extract Markdown tables strictly from Stage 1 climate-positive pages (Option 2 Hybrid).",
        )

        base_s2_cfg = Stage2Config.from_yaml(_REPO_ROOT / "configs/extraction.yaml")
        llm_model = st.text_input(
            "Stage 2 LLM Model (Groq)",
            value=base_s2_cfg.llm.model,
            disabled=not enable_stage2,
        )

        st.divider()
        st.markdown(
            "**Model Benchmark (Sacred Unseen Test)**  \n"
            "- `E3` ClimateBERT-F @256: **0.9275 F1**  \n"
            "- `E5b` Own Mini-DAPT: `0.9018 F1`  \n"
            "- `E5a` No-DAPT DistilRoBERTa: `0.8946 F1`  \n"
            "- `E4` DeBERTa-v3-base (184M): `0.8704 F1`  \n"
            "- `E1` TF-IDF + LogReg: `0.8438 F1`"
        )

    # Input selector: Upload PDF or 1-click Synthetic Demo PDF
    col_up, col_demo = st.columns([3, 1])
    with col_up:
        uploaded = st.file_uploader(
            f"Upload an English corporate ESG / sustainability PDF (max {MAX_UPLOAD_MB} MB)",
            type=["pdf"],
        )
    with col_demo:
        st.write("")
        st.write("")
        run_demo = st.button("Load 3-Page Demo ESG PDF", use_container_width=True, type="secondary")

    pdf_bytes: bytes | None = None
    pdf_filename: str | None = None

    if run_demo:
        pdf_bytes = build_sample_demo_pdf_bytes()
        pdf_filename = "meridian_industrial_esg_2024_demo.pdf"
        st.session_state["demo_pdf"] = (pdf_filename, pdf_bytes)
    elif uploaded is not None:
        raw = uploaded.getvalue()
        if len(raw) > MAX_UPLOAD_MB * 1024 * 1024:
            st.error(f"Uploaded PDF exceeds {MAX_UPLOAD_MB} MB limit.")
            return
        pdf_bytes = raw
        pdf_filename = uploaded.name
        st.session_state.pop("demo_pdf", None)
    elif "demo_pdf" in st.session_state:
        pdf_filename, pdf_bytes = st.session_state["demo_pdf"]

    if pdf_bytes is None or pdf_filename is None:
        st.info("Upload a corporate sustainability/ESG PDF or click **Load 3-Page Demo ESG PDF** to run ClimateScope.")
        return

    st.caption(f"Ready to analyze: **{pdf_filename}** ({len(pdf_bytes) / 1024:.1f} KB)")
    if not st.button("Run ClimateScope Analysis", type="primary"):
        if "last_result" in st.session_state and st.session_state["last_result"]["filename"] == pdf_filename:
            _render_results(
                st.session_state["last_result"]["stage1"],
                st.session_state["last_result"]["stage2"],
            )
        return

    if not model_ref:
        st.error(model_err or "Stage 1 model could not be resolved.")
        return

    with tempfile.TemporaryDirectory(prefix="climatescope_ui_") as tmpdir:
        tmp_pdf = Path(tmpdir) / Path(pdf_filename).name
        tmp_pdf.write_bytes(pdf_bytes)

        classifier = load_cached_stage1_classifier(model_ref, max_length=DEFAULT_MAX_LENGTH)
        progress_bar = st.progress(0.0, text="Stage 1: Extracting and classifying paragraphs...")

        def _on_s1_progress(done: int, total: int) -> None:
            frac = min(1.0, done / max(1, total))
            progress_bar.progress(frac, text=f"Stage 1: Classified {done}/{total} body paragraphs...")

        stage1 = analyze_pdf_stage1(
            pdf_path=tmp_pdf,
            classifier=classifier,
            threshold=threshold,
            max_length=DEFAULT_MAX_LENGTH,
            data_config_path=_REPO_ROOT / "configs/data.yaml",
            on_progress=_on_s1_progress,
        )
        progress_bar.progress(1.0, text="Stage 1 complete.")

        stage2: dict[str, Any] | None = None
        if enable_stage2:
            s2_status = st.status("Stage 2: Running selective table extraction & Groq LLM analysis...", expanded=True)
            s2_cfg = Stage2Config(
                table_extraction=TableExtractionConfig(**base_s2_cfg.table_extraction.__dict__),
                llm=Stage2LLMConfig(
                    **{**base_s2_cfg.llm.__dict__, "model": llm_model.strip() or base_s2_cfg.llm.model}
                ),
            )
            try:
                stage2 = run_stage2_extraction(
                    pdf_path=tmp_pdf,
                    stage1_analysis=stage1,
                    config=s2_cfg,
                    include_tables=include_tables,
                    on_progress=lambda msg: s2_status.write(msg),
                )
                s2_status.update(label="Stage 2 complete!", state="complete", expanded=False)
            except Exception as exc:
                s2_status.update(label="Stage 2 failed (showing Stage 1 results)", state="error", expanded=True)
                st.error(f"Stage 2 error: {exc}")

    st.session_state["last_result"] = {
        "filename": pdf_filename,
        "stage1": stage1,
        "stage2": stage2,
    }
    _render_results(stage1, stage2)


if __name__ == "__main__":
    main()
