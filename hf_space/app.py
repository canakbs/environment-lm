"""ClimateScope — Hugging Face Spaces ZeroGPU Gradio Demo.

Two-Stage Option 2 Hybrid Pipeline:
- Stage 1 (ZeroGPU): Layout-aware PDF extraction (`climatescope.processing`) + FP32
  fine-tuned `canakbs0/climatescope-climatebert-f-256` (`E3@256`, Macro F1 = 0.9275).
- Stage 2 (CPU + Groq API): Selective Markdown table extraction strictly on Stage 1
  climate-positive pages + Pydantic-validated structured climate JSON (`openai/gpt-oss-120b`)
  + deterministic `(source_id, page, quote)` verification + evidence-grounded Executive Summary.
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import spaces  # MUST precede torch / transformers / climatescope imports on ZeroGPU

import json
import sys
import tempfile
from pathlib import Path
from typing import Any

# Ensure bundled `src/` is importable on Hugging Face Spaces
_SPACE_ROOT = Path(__file__).resolve().parent
_SRC_DIR = _SPACE_ROOT / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import fitz
import gradio as gr
import pandas as pd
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
)

load_dotenv(_SPACE_ROOT / ".env")

MODEL_ID = os.environ.get("CLIMATESCOPE_MODEL_ID", "canakbs0/climatescope-climatebert-f-256").strip()
DATA_CONFIG_PATH = _SPACE_ROOT / "configs/data.yaml"
EXTRACTION_CONFIG_PATH = _SPACE_ROOT / "configs/extraction.yaml"
BASE_STAGE2_CFG = Stage2Config.from_yaml(EXTRACTION_CONFIG_PATH)

# Eager module-scope load onto `"cuda"` (ZeroGPU intercepts & streams weights cleanly per request)
CLASSIFIER = Stage1Classifier(
    model_ref=MODEL_ID,
    max_length=DEFAULT_MAX_LENGTH,
    device="cuda",
)

_EXPORT_DIR = Path(tempfile.mkdtemp(prefix="climatescope_exports_"))


# ---------------------------------------------------------------------------
# Built-in 3-Page Synthetic ESG Demo PDF (Zero Copyrighted Files Required)
# ---------------------------------------------------------------------------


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


def ensure_demo_pdf_path() -> str:
    """Create a 3-page synthetic corporate sustainability PDF for 1-click live testing."""
    demo_path = _EXPORT_DIR / "meridian_industrial_esg_2024_demo.pdf"
    if demo_path.is_file():
        return str(demo_path)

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

    # Page 2: Non-climate HR/safety/water paragraphs + non-climate safety table (filtered out!)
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

    # Page 3: Climate physical & transition risks + non-climate board governance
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

    doc.save(demo_path)
    doc.close()
    return str(demo_path)


DEMO_PDF_PATH = ensure_demo_pdf_path()


# ---------------------------------------------------------------------------
# Stage 1 GPU Handlers (@spaces.GPU — Fast GPU Allocation Only)
# ---------------------------------------------------------------------------


@spaces.GPU(duration=15)
def classify_single_paragraph(
    text: str,
    threshold: float = DEFAULT_THRESHOLD,
) -> tuple[dict[str, float], str]:
    """Classify a single corporate ESG paragraph as climate-related or non-climate.

    Args:
        text: Paragraph text from a corporate sustainability/ESG report.
        threshold: Probability threshold for climate-related classification (default 0.50).
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return {"Climate-Related (1)": 0.0, "Not Climate-Related (0)": 1.0}, "Enter a paragraph to classify."

    probs, info = CLASSIFIER.predict_proba([cleaned], batch_size=1)
    p_climate = float(probs[0])
    p_non = 1.0 - p_climate
    verdict = "**Climate-Related (1)** — passes Stage 1 gatekeeper to Stage 2" if p_climate >= threshold else "**Not Climate-Related (0)** — filtered out before Stage 2"
    detail = (
        f"### Prediction: {verdict}\n"
        f"- **P(climate-related):** `{p_climate:.4f}` (threshold: `{threshold:.2f}`)\n"
        f"- **Model:** `{MODEL_ID}` (`max_length={DEFAULT_MAX_LENGTH}`, FP32 on `{info['device']}` in `{info['elapsed_seconds']}s`)"
    )
    return {"Climate-Related (1)": round(p_climate, 4), "Not Climate-Related (0)": round(p_non, 4)}, detail


@spaces.GPU(duration=30)
def run_stage1_pdf(
    pdf_path: str | None,
    threshold: float = DEFAULT_THRESHOLD,
) -> tuple[str, pd.DataFrame, str | None, str | None]:
    """Run ClimateScope Stage 1 (layout-aware extraction + ZeroGPU ClimateBERT-F filter) on a PDF.

    Args:
        pdf_path: Local path to an uploaded English corporate ESG/sustainability PDF.
        threshold: Stage 1 positive probability cutoff (default 0.50).
    """
    empty_df = pd.DataFrame(columns=["paragraph_id", "page", "prob_climate", "n_words", "text"])
    if not pdf_path or not Path(pdf_path).is_file():
        return "Upload a corporate ESG PDF or click **Load Built-in Demo PDF** first.", empty_df, None, None

    analysis = analyze_pdf_stage1(
        pdf_path=pdf_path,
        classifier=CLASSIFIER,
        threshold=float(threshold),
        max_length=DEFAULT_MAX_LENGTH,
        batch_size=32,
        data_config_path=DATA_CONFIG_PATH,
    )
    s1_compact = {k: v for k, v in analysis.items() if k != "all_paragraphs"}
    s1 = s1_compact["stage1_summary"]
    doc = s1_compact["document"]

    summary_md = (
        f"### Stage 1 Complete — `{doc['filename']}` ({doc['n_pages']} pages)\n"
        f"| Metric | Value |\n|---|---:|\n"
        f"| Scored `body` Paragraphs | `{s1['n_scored_paragraphs']}` (`{s1['total_words']:,}` words) |\n"
        f"| Climate-Positive Paragraphs | **`{s1['n_climate_paragraphs']}`** (`{s1['passed_words']:,}` words, `{s1['climate_ratio_pct']}%`) |\n"
        f"| **Stage 1 Word Reduction** | **`{s1['word_reduction_pct']}%`** (`{s1['paragraph_reduction_pct']}%` paragraphs removed) |\n"
        f"| Climate-Positive Pages | `{s1['n_positive_pages']} / {doc['n_pages']}` (`{s1['positive_pages']}`) |\n"
        f"| Inference Speed | `{s1['elapsed_seconds']}s` (`{s1['throughput_para_per_sec']} para/s` on `{s1_compact['model']['device']}`) |"
    )

    climate_rows = s1_compact.get("climate_paragraphs", [])
    df = (
        pd.DataFrame(climate_rows)[["paragraph_id", "page", "prob_climate", "n_words", "text"]]
        if climate_rows
        else empty_df
    )

    doc_id = doc["document_id"]
    s1_json_path = _EXPORT_DIR / f"{doc_id}_climate_analysis.json"
    s1_json_path.write_text(json.dumps(s1_compact, indent=2, ensure_ascii=False), encoding="utf-8")

    csv_cols = ["document_id", "paragraph_id", "page", "n_words", "prob_climate", "label", "text"]
    s1_csv_path = _EXPORT_DIR / f"{doc_id}_climate_paragraphs.csv"
    csv_df = pd.DataFrame(climate_rows, columns=csv_cols) if climate_rows else pd.DataFrame(columns=csv_cols)
    csv_df.to_csv(s1_csv_path, index=False, encoding="utf-8")

    return summary_md, df, str(s1_json_path), str(s1_csv_path)


# ---------------------------------------------------------------------------
# Stage 2 CPU Handler (Zero GPU Quota Burn During Table Parsing & Groq HTTP)
# ---------------------------------------------------------------------------


def run_stage2_pdf(
    pdf_path: str | None,
    stage1_json_path: str | None,
    enable_stage2: bool = True,
    include_tables: bool = True,
    llm_model: str = "openai/gpt-oss-120b",
) -> tuple[str, dict[str, Any], str, str, str | None, str | None]:
    """Run ClimateScope Stage 2 selective Markdown table extraction + Groq LLM extraction + evidence verification.

    Args:
        pdf_path: Path to the analyzed PDF.
        stage1_json_path: Path to `climate_analysis.json` produced by `run_stage1_pdf`.
        enable_stage2: Whether to invoke the Groq OpenAI-compatible LLM extractor.
        include_tables: Whether to extract Markdown tables from Stage 1 positive pages.
        llm_model: Groq LLM model identifier (default `openai/gpt-oss-120b`).
    """
    if not stage1_json_path or not Path(stage1_json_path).is_file() or not pdf_path:
        return "Run Stage 1 first.", {}, "_No tables extracted._", "_No verification report._", None, None

    stage1_analysis = json.loads(Path(stage1_json_path).read_text(encoding="utf-8"))

    if not enable_stage2:
        return (
            "Stage 2 LLM extraction is disabled (running in Stage 1-only mode). Enable **Run Stage 2 LLM Extraction** in Pipeline Settings to generate structured disclosures & executive summary.",
            {},
            "_Stage 2 disabled._",
            "_Stage 2 disabled._",
            None,
            None,
        )

    if not os.getenv("GROQ_API_KEY", "").strip():
        return (
            "**`GROQ_API_KEY` secret is not configured on this Space.** Stage 1 completed successfully; add `GROQ_API_KEY` in Space Secrets to enable Stage 2 LLM extraction.",
            {},
            "_Requires `GROQ_API_KEY`._",
            "_Requires `GROQ_API_KEY`._",
            None,
            None,
        )

    s2_cfg = Stage2Config(
        table_extraction=TableExtractionConfig(**BASE_STAGE2_CFG.table_extraction.__dict__),
        llm=Stage2LLMConfig(
            **{
                **BASE_STAGE2_CFG.llm.__dict__,
                "model": (llm_model or BASE_STAGE2_CFG.llm.model).strip(),
            }
        ),
    )
    try:
        stage2 = run_stage2_extraction(
            pdf_path=pdf_path,
            stage1_analysis=stage1_analysis,
            config=s2_cfg,
            include_tables=bool(include_tables),
        )
    except Exception as exc:
        return (
            f"### Stage 2 Error\n`{type(exc).__name__}: {exc}`\n\nStage 1 results remain available in the **Stage 1 Paragraphs** tab.",
            {"error": str(exc)},
            "_Stage 2 failed._",
            "_Stage 2 failed._",
            None,
            None,
        )

    report_md = render_executive_summary_markdown(stage2)

    # Render selectively extracted positive-page Markdown tables
    tstats = stage2["table_extraction_stats"]
    tbl_lines = [
        f"### Selectively Extracted Climate Tables ({tstats['tables_kept']} kept / {tstats['raw_tables_found']} raw across {tstats['n_pages_scanned']} positive pages, `{tstats['total_table_words']}` words)",
        "",
    ]
    if stage2["extracted_tables"]:
        for tbl in stage2["extracted_tables"]:
            tbl_lines.extend(
                [
                    f"#### `{tbl['table_id']}` — Page {tbl['page']} (`{tbl['n_rows']}x{tbl['n_cols']}`, backend=`{tbl['backend']}`, climate_signals=`{tbl['climate_signal_hits']}`)",
                    "",
                    tbl["markdown"],
                    "",
                ]
            )
    else:
        tbl_lines.append("_No climate-relevant structured tables were kept on the climate-positive pages._")
    tables_md = "\n".join(tbl_lines)

    # Render deterministic evidence verification report
    ver = stage2["evidence_verification"]
    ver_lines = [
        "### Deterministic Evidence Verification Report",
        "",
        "| Check | Result |",
        "|---|---:|",
        f"| Fully Verified Claims (`ID + Page + Quote`) | **`{ver['verified_claims']} / {ver['total_claims']}` (`{ver['claim_verification_rate_pct']}%`)** |",
        f"| Exact `(source_id, page)` Citations | **`{ver['id_page_exact_citations']} / {ver['total_citations']}` (`{ver['id_page_exact_rate_pct']}%`)** |",
        f"| Partial / Quote-Flagged Claims | `{ver['partial_claims']}` |",
        f"| Unverified / Missing-ID Claims | `{ver['unverified_claims']}` |",
        f"| Overview Inline Citations Valid / Invalid | `{len(ver['overview_inline_ids_valid'])}` / `{len(ver['overview_inline_ids_invalid'])}` |",
        "",
        "#### Per-Section Breakdown",
        "",
        "| Section | Total | Verified | Partial | Unverified |",
        "|---|---:|---:|---:|---:|",
    ]
    for sec, stats in ver["section_breakdown"].items():
        ver_lines.append(
            f"| `{sec}` | {stats['total']} | {stats['verified']} | {stats['partial']} | {stats['unverified']} |"
        )
    if ver["flagged_items"]:
        ver_lines.extend(["", "#### Flagged Items for Review", "", "```json", json.dumps(ver["flagged_items"], indent=2), "```"])
    verification_md = "\n".join(ver_lines)

    doc_id = stage1_analysis["document"]["document_id"]
    s2_json_path = _EXPORT_DIR / f"{doc_id}_stage2_climate_extraction.json"
    s2_json_path.write_text(json.dumps(stage2, indent=2, ensure_ascii=False), encoding="utf-8")

    s2_md_path = _EXPORT_DIR / f"{doc_id}_executive_summary.md"
    s2_md_path.write_text(report_md, encoding="utf-8")

    return (
        report_md,
        stage2["structured_extraction"],
        tables_md,
        verification_md,
        str(s2_json_path),
        str(s2_md_path),
    )


def load_demo_pdf_file() -> str:
    """Return path to the built-in 3-page synthetic ESG demo PDF."""
    return DEMO_PDF_PATH


# ---------------------------------------------------------------------------
# Gradio UI Layout
# ---------------------------------------------------------------------------

CSS = """
#climatescope-root { max-width: 1180px; margin: 0 auto !important; }
.dark .gradio-container { color: var(--body-text-color); }
"""

PARAGRAPH_EXAMPLES = [
    [
        "In FY23, we reduced our Scope 1 and Scope 2 market-based greenhouse gas emissions by 32% against our FY20 baseline to 101.2 kt CO2e and reached 84% renewable electricity toward our 2050 net-zero commitment."
    ],
    [
        "Using IPCC and IEA climate scenarios over 2030 and 2050 horizons, we assessed acute physical risks such as coastal storm surges alongside transition policy risks from carbon pricing and EU CBAM."
    ],
    [
        "Workplace safety remained our top priority: our Total Recordable Injury Frequency Rate (TRIFR) improved from 1.18 to 1.08, and 14,000 employees completed annual ethics and leadership training."
    ],
    [
        "Water stewardship and plastic packaging recycling programs across our bottling facilities reduced freshwater withdrawals by 9% year-on-year while maintaining full compliance with local wastewater permits."
    ],
    [
        "The metal shredder facility installed advanced air-quality scrubbers designed to meet US EPA and state volatile organic compound (VOC) and particulate matter control standards."
    ],
]

with gr.Blocks(title="ClimateScope — Two-Stage Corporate ESG Climate Analyzer") as demo:
    with gr.Column(elem_id="climatescope-root"):
        gr.Markdown(
            f"# 🌍 ClimateScope — Two-Stage Corporate ESG Climate Analyzer\n"
            f"**Stage 1 (ZeroGPU):** Fine-tuned FP32 [`{MODEL_ID}`](https://huggingface.co/{MODEL_ID}) "
            f"(`E3@256`, **0.9275 ± 0.0045 Macro F1** on unseen companies, ~78–82% word reduction) → "
            f"**Stage 2 (Option 2 Hybrid):** Selective Markdown tables from climate-positive pages only + "
            f"Pydantic-validated Groq LLM extraction + deterministic `(source_id, page, quote)` verification.\n\n"
            f"[Model Card](https://huggingface.co/{MODEL_ID}) · "
            f"[GitHub Repository](https://github.com/canakbs/environment-lm)"
        )

        with gr.Tabs():
            # Tab 1: Full PDF End-to-End Two-Stage Pipeline
            with gr.Tab("1. Full ESG PDF Analysis (Stage 1 + Stage 2)"):
                with gr.Row():
                    pdf_input = gr.File(
                        label="Upload English Corporate ESG / Sustainability PDF",
                        file_types=[".pdf"],
                        type="filepath",
                        scale=3,
                    )
                    with gr.Column(scale=1):
                        load_demo_btn = gr.Button("Load 3-Page Synthetic ESG Demo PDF", variant="secondary")
                        analyze_btn = gr.Button("Run ClimateScope Analysis", variant="primary")

                with gr.Accordion("Pipeline Settings", open=False):
                    with gr.Row():
                        pdf_threshold = gr.Slider(
                            minimum=0.10,
                            maximum=0.95,
                            value=DEFAULT_THRESHOLD,
                            step=0.05,
                            label="Stage 1 Climate Probability Threshold",
                        )
                        enable_stage2 = gr.Checkbox(
                            value=bool(os.getenv("GROQ_API_KEY", "").strip()),
                            label="Run Stage 2 LLM Extraction (Groq)",
                        )
                        include_tables = gr.Checkbox(
                            value=True,
                            label="Selective Positive-Page Markdown Tables",
                        )
                        llm_model_box = gr.Textbox(
                            value=BASE_STAGE2_CFG.llm.model,
                            label="Stage 2 LLM Model (Groq)",
                        )

                stage1_summary_md = gr.Markdown(
                    "Upload a PDF or click **Load 3-Page Synthetic ESG Demo PDF**, then click **Run ClimateScope Analysis**."
                )

                with gr.Tabs():
                    with gr.Tab("Executive Summary & Token Savings"):
                        s2_report_md = gr.Markdown("_Stage 2 Executive Summary will appear here._")
                    with gr.Tab("Structured Climate JSON"):
                        s2_json_view = gr.JSON(label="Pydantic-Validated Structured Climate Extraction")
                    with gr.Tab("Stage 1 Climate Paragraphs"):
                        s1_df = gr.Dataframe(
                            headers=["paragraph_id", "page", "prob_climate", "n_words", "text"],
                            wrap=True,
                            label="Climate-Related Body Paragraphs (Stage 1 Output)",
                        )
                    with gr.Tab("Selective Markdown Tables"):
                        s2_tables_md = gr.Markdown("_Positive-page Markdown tables will appear here._")
                    with gr.Tab("Evidence Verification & Downloads"):
                        s2_ver_md = gr.Markdown("_Deterministic evidence verification audit will appear here._")
                        with gr.Row():
                            dl_s1_json = gr.File(label="Stage 1 JSON (`climate_analysis.json`)")
                            dl_s1_csv = gr.File(label="Stage 1 CSV (`climate_paragraphs.csv`)")
                            dl_s2_json = gr.File(label="Stage 2 JSON (`stage2_climate_extraction.json`)")
                            dl_s2_md = gr.File(label="Executive Summary (`executive_summary.md`)")

                load_demo_btn.click(fn=load_demo_pdf_file, outputs=[pdf_input], api_name=False)

                analyze_btn.click(
                    fn=run_stage1_pdf,
                    inputs=[pdf_input, pdf_threshold],
                    outputs=[stage1_summary_md, s1_df, dl_s1_json, dl_s1_csv],
                    api_name="analyze_pdf_stage1",
                ).then(
                    fn=run_stage2_pdf,
                    inputs=[pdf_input, dl_s1_json, enable_stage2, include_tables, llm_model_box],
                    outputs=[s2_report_md, s2_json_view, s2_tables_md, s2_ver_md, dl_s2_json, dl_s2_md],
                    api_name="analyze_pdf_stage2",
                )

            # Tab 2: Instant Single-Paragraph Climate Classifier
            with gr.Tab("2. Quick Paragraph Classifier (Stage 1 ZeroGPU)"):
                with gr.Row():
                    para_input = gr.Textbox(
                        lines=5,
                        label="ESG / Sustainability Paragraph",
                        placeholder="Paste any paragraph from a corporate sustainability report...",
                        scale=3,
                    )
                    with gr.Column(scale=1):
                        para_threshold = gr.Slider(
                            minimum=0.10,
                            maximum=0.95,
                            value=DEFAULT_THRESHOLD,
                            step=0.05,
                            label="Threshold",
                        )
                        classify_btn = gr.Button("Classify Paragraph", variant="primary")

                with gr.Row():
                    para_label = gr.Label(num_top_classes=2, label="Stage 1 Probabilities")
                    para_detail_md = gr.Markdown()

                classify_btn.click(
                    fn=classify_single_paragraph,
                    inputs=[para_input, para_threshold],
                    outputs=[para_label, para_detail_md],
                    api_name="classify_paragraph",
                )

                gr.Examples(
                    examples=PARAGRAPH_EXAMPLES,
                    inputs=[para_input],
                    outputs=[para_label, para_detail_md],
                    fn=classify_single_paragraph,
                    cache_examples=True,
                    cache_mode="lazy",
                )

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Citrus(), css=CSS, mcp_server=True)
