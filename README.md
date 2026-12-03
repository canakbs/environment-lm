# ClimateScope

**Reproducible Two-Stage NLP Pipeline for Corporate Climate Disclosure Detection, Hybrid Table-Aware Extraction, and Evidence-Grounded Summarization**

[![Live Demo — HF Spaces (ZeroGPU)](https://img.shields.io/badge/🤗%20Live%20Demo-Hugging%20Face%20Spaces-yellow)](https://huggingface.co/spaces/canakbs0/climatescope)
[![Model Weights — E3@256](https://img.shields.io/badge/🤗%20Model%20Hub-canakbs0%2Fclimatescope--climatebert--f--256-blue)](https://huggingface.co/canakbs0/climatescope-climatebert-f-256)

> Built as a rigorous, leakage-free NLP & ML engineering portfolio project: layout-aware PDF data engineering across 12 companies (7 sectors), Dual-LLM cross-family consensus annotation ($\kappa = 0.9057$), controlled 82M Domain-Adaptive Pretraining (Mini-DAPT) vs. public DAPT benchmarking on Tesla T4 x2, single-shot unseen-company evaluation, and a cost-efficient two-stage inference pipeline with deterministic evidence verification — live on **[Hugging Face Spaces (ZeroGPU)](https://huggingface.co/spaces/canakbs0/climatescope)**.

---

## 1. Architecture (Option 2 Two-Stage Hybrid)

Corporate sustainability and ESG reports routinely span 80–250+ pages, of which only ~15–30% directly address **climate change** (GHG inventories, Scope 1/2/3 accounting, net-zero targets, physical/transition risks, TCFD/ISSB governance). Sending entire PDFs directly to an LLM is expensive, slow, and prone to *lost-in-the-middle* degradation.

**ClimateScope** solves this with a modular two-stage coarse-to-fine pipeline:

```mermaid
flowchart LR
    A["Corporate ESG PDF"] --> B["Multi-Column Extraction & Cleaning (PyMuPDF)"]
    B --> C["Traceable body Paragraphs (page + paragraph_id)"]
    C --> D["Stage 1: Fine-Tuned ClimateBERT-F (E3@256, FP32)"]
    D -->|"Not Climate (0)"| E["Filtered Out (~78-82% Word Reduction)"]
    D -->|"Climate-Related (1)"| F["Climate Paragraphs + Positive Page IDs"]
    F --> T["Selective Markdown Tables (Positive Pages Only)"]
    F --> G["Stage 2: LLM API (Groq / OpenAI-Compatible)"]
    T --> G
    G --> V["Deterministic Evidence Verifier (ID + Page + Quote)"]
    V --> H["Structured Climate JSON + Cited Executive Summary"]
```

- **Stage 1 (Local High-Recall Climate Gatekeeper):** Fine-tuned FP32 `ClimateBERT-F` (`max_length=256`, 82.3M parameters) trained strictly on clean narrative `body` paragraphs. Filters out **~77.6–81.9%** of non-climate text locally (237 para/s on T4 GPU, 12.7 para/s on CPU).
- **Stage 2 (Hybrid Table-Aware LLM Extractor & Verifier):** Scans **only Stage 1 climate-positive pages** for structured Markdown tables (`PyMuPDF` + `pdfplumber` fallback with climate-signal filtering), then calls an OpenAI-compatible LLM API (Groq default: `openai/gpt-oss-120b`) to extract Pydantic-validated metrics, targets, risks, governance, mitigation actions, and an evidence-grounded Executive Summary. A deterministic verification layer audits every `(source_type, source_id, page, quote)` citation before output.

---

## 2. Headline Results (Single-Shot Sacred Unseen Test)

All models were trained and tuned strictly on 8 train + 2 validation companies, then evaluated **once** at a fixed `0.50` threshold on **2 completely unseen test companies** (`Shell plc` + `Sims Limited`, `n=180`, 100% unbiased random sample, `0` company/text/near-duplicate leakage, `max_cross_split_jaccard = 0.0851`).

### 2.1 Stage 1 Controlled Benchmark & DAPT Ladder

| Experiment | Model / Regime | Max Len | Seeds | Sacred Test Macro F1 | Recall (1) | Precision (1) | PR-AUC | Stage 1 Word Reduction |
|---|---|---:|---|---:|---:|---:|---:|---:|
| **E3 (Winner)** | `climatebert/distilroberta-base-climate-f` (48h public DAPT → FT) | 256 | 42, 123, 2025 | **0.9275 ± 0.0045** | 0.8682 ± 0.0134 | 0.9107 ± 0.0124 | **0.9633 ± 0.0014** | **77.6 ± 0.4%** |
| **E3 @512** | `climatebert/distilroberta-base-climate-f` (48h public DAPT → FT) | 512 | 42 | **0.9236** `[0.871, 0.964]` | 0.8837 | 0.8837 | 0.9599 | 76.7% |
| **E5b** | `distilroberta-base` + **Own Mini-DAPT** (3,292 train-only paras → FT) | 512 | 42 | **0.9018** `[0.844, 0.951]` | 0.7674 | 0.9429 | 0.9520 | 80.3% |
| **E5a** | `distilroberta-base` (No DAPT control → FT) | 512 | 42 | **0.8946** `[0.833, 0.946]` | 0.7674 | 0.9167 | 0.9471 | 78.8% |
| **E4** | `microsoft/deberta-v3-base` (184M RTD backbone → FT) | 512 | 42 | **0.8704** `[0.807, 0.921]` | 0.8837 | 0.7451 | 0.9040 | 72.9% |
| **E1** | `TF-IDF + Logistic Regression` (tuned on val) | — | 42 | **0.8438** `[0.769, 0.904]` | 0.6279 | 0.9310 | 0.8686 | 83.7% |
| **E2** | Zero-Shot `climatebert/distilroberta-base-climate-detector` | 512 | 42 | **0.6242** `[0.553, 0.695]` | 1.0000 | 0.3945 | 0.7135 | 42.3% |

**Key Scientific Takeaways:**
1. **Controlled 82M DAPT Ladder Held Monotonically on Unseen Companies:** `48h Public Climate DAPT (E3: 0.9275)` > `Own 195k-word Train-Only Mini-DAPT (E5b: 0.9018, eval PPL 9.38 → 5.27)` > `No-DAPT Control (E5a: 0.8946)` — outperforming a 2.25x larger general-domain `DeBERTa-v3-base` (`E4: 0.8704`, 2.7x slower on T4).
2. **Zero-Shot ClimateBERT Needs Fine-Tuning on Full ESG Reports:** While `E2` scores `0.9572` F1 on its own external human-labeled `climatebert/climate_detection` test split (`n=400`), it produces `66` false positives on full corporate reports (`Precision = 0.3945`, `F1 = 0.6242`) due to broad-ESG/positive-prior drift. Fine-tuned `E3@256` resolves this cleanly while maintaining `Precision = 1.0000` (`PR-AUC = 0.9625`) on the external human benchmark.
3. **Efficiency Without Accuracy Loss:** `max_length=256` beats `512` on both validation (`0.9287` vs `0.9230`) and sacred test (`0.9275` vs `0.9236`) with **zero truncation-induced false negatives**, running at **237.2 para/s on Tesla T4 GPU** (`2.1s` per 500-para report) and **12.7 para/s on CPU** (`39.3s` per 500-para report).

*(Full programmatic evaluation tables, bootstrap 95% CIs, GPU/CPU latency, and error analysis: [reports/evaluation_report.md](reports/evaluation_report.md).)*

### 2.2 Stage 2 End-to-End Verification & 28-Item Manual Audit (`ASX_SGM_2023.pdf`)

Evaluated end-to-end on the unseen 32-page Sims Limited FY23 Sustainability Overview (`229` scored body paragraphs, `14,069` words):
- **Stage 1 Filtering:** `229 → 39` climate paragraphs (**`81.85%`** narrative word reduction) across `13/32` climate-positive pages.
- **Selective Positive-Page Table Extraction:** Skipped `59.38%` of pages; kept `2/20` climate-relevant Markdown tables (`299` words; filtered `13` decorative boxes, `2` low-content grids, and `3` non-climate safety/HR tables).
- **Net Hybrid Word Reduction:** **`79.73%`** (`2,852` hybrid words vs. `14,069` full-body words; est. `14,919` input tokens saved).
- **Deterministic Evidence Verification:** **`27/28` (`96.43%`)** claims fully verified (`id + page + quote`), **`36/36` (`100.0%`)** exact `(source_id, page)` matches, **`0` fabricated numbers**.
- **28-Item Manual Audit ([reports/diagnostics/phase12_stage2_audit.md](reports/diagnostics/phase12_stage2_audit.md)):** `24/28` (`85.7%`) exact, `3/28` (`10.7%`) minor issues (1 cross-paragraph split caught by the verifier, 1 chunk duplicate, 1 acronym slip), `1/28` (`3.6%`) Stage 1 FP cascade (US EPA local VOC shredder controls), `0/28` hallucinations.

---

## 3. Quickstart

### Installation
```bash
git clone https://github.com/canakbs/environment-lm.git
cd environment-lm
pip install -e ".[data,ml,extraction,app,dev]"
```

Configure environment variables in a local `.env` (gitignored):
```dotenv
GROQ_API_KEY=your_groq_api_key_here
# Optional: load Stage 1 directly from Hugging Face Model Hub instead of local checkpoint
CLIMATESCOPE_MODEL_ID=canakbs0/climatescope-climatebert-f-256
```

### Stage 1 CLI (PDF → Climate Paragraphs)
```bash
python -m climatescope.inference.predict \
  --pdf path/to/sustainability_report.pdf \
  --model artifacts/E3_climatebert_f/lr_3e-5_maxlen_256/seed_42/best_model \
  --out output/stage1_run
```
Outputs `climate_analysis.json` (with `positive_pages` and token-reduction stats) and `climate_paragraphs.csv`.

### Stage 1 + Stage 2 End-to-End CLI (PDF → Structured JSON + Executive Summary)
```bash
python -m climatescope.extraction.structured_extraction \
  --pdf path/to/sustainability_report.pdf \
  --out output/stage2_run
```
Outputs `stage2_climate_extraction.json`, `executive_summary.md`, and `extracted_tables.md` (pass `--stage1-json` to reuse an existing Stage 1 output, or `--no-tables` for a narrative-only ablation).

### Thin Streamlit Demo App (Local & Hugging Face Spaces)
```bash
streamlit run app.py
```
Includes a **1-click 3-page synthetic ESG PDF demo** so anyone can test both stages immediately without uploading a third-party report, plus graceful fallback to Stage 1-only mode if `GROQ_API_KEY` is unset.

### Docker (CPU Container)
```bash
docker build -t climatescope .
docker run -p 7860:7860 \
  -e CLIMATESCOPE_MODEL_ID=canakbs0/climatescope-climatebert-f-256 \
  -e GROQ_API_KEY=your_groq_api_key \
  climatescope
```

### Run Full Unit Test Suite
```bash
pytest -v
```

---

## 4. Repository Structure

```text
├── app.py                                 # Thin Streamlit UI wrapping Stage 1 + Stage 2 (HF Spaces ready)
├── Dockerfile                             # Slim CPU-only Python 3.11 container
├── configs/                               # Reproducible YAML configs (data, models, DAPT, Stage 2 extraction)
├── data/
│   ├── metadata/reports.csv               # Tracked SHA-256 metadata for all 12 corporate reports (PDFs gitignored)
│   └── splits/splits.json                 # Committed leakage-free 8/2/2 company split IDs
├── docs/
│   ├── annotation_guideline.md            # Climate-only vs. general environment guideline + 18 edge cases
│   ├── data_card.md                       # Complete dataset provenance, QA, split & ethics documentation
│   └── model_card.md                      # Winning E3@256 model card (metrics, latency, error analysis)
├── notebooks/                             # Thin Kaggle T4 x2 training & Phase 10 evaluation runners
├── reports/
│   ├── evaluation_report.md               # Programmatic Phase 10 evaluation report
│   ├── benchmark_results.csv              # All verified val/test/external run metrics
│   └── diagnostics/                       # PDF diagnostics, sampling, Dual-LLM QA, error analysis, Stage 2 audit
├── scripts/                               # GPU checks, Kaggle runners, HF Hub uploader
├── src/climatescope/
│   ├── ingestion/                         # SHA-256 report registration
│   ├── processing/                        # Diagnostics, XY-cut multi-column extractor, splitter, cleaner/dedup
│   ├── annotation/                        # Stratified sampler, blind CLI, Groq labeler, Dual-LLM agreement
│   ├── data/                              # Company-based split & cross-split leakage auditor
│   ├── training/                          # TF-IDF baseline, train-only Mini-DAPT MLM, FP32 Transformer trainer
│   ├── evaluation/                        # Metrics, bootstrap CI, single-shot benchmark, latency, error analysis
│   ├── inference/                         # Reusable Stage 1 inference engine & CLI
│   └── extraction/                        # Selective Markdown table extractor, Stage 2 LLM & evidence verifier
└── tests/                                 # Comprehensive pytest unit test suite
```

---

## 5. Documentation & Governance

- **Data Card:** [docs/data_card.md](docs/data_card.md)
- **Model Card (`E3@256`):** [docs/model_card.md](docs/model_card.md)
- **Annotation Guideline:** [docs/annotation_guideline.md](docs/annotation_guideline.md)
- **Stage 1 Evaluation Report:** [reports/evaluation_report.md](reports/evaluation_report.md)
- **Stage 2 28-Item Manual Audit:** [reports/diagnostics/phase12_stage2_audit.md](reports/diagnostics/phase12_stage2_audit.md)
- **Git & Copyright Hygiene:** Raw corporate PDFs, full extracted text corpora, private annotation files, API keys (`.env`), and large model checkpoints (`artifacts/`) are strictly excluded via `.gitignore`.
