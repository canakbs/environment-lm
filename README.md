# ClimateScope

**Two-stage NLP pipeline for corporate ESG climate detection, table-aware structured extraction, and verified summarization.**

[![Live Demo — HF Spaces (ZeroGPU)](https://img.shields.io/badge/🤗%20Live%20Demo-Hugging%20Face%20Spaces-yellow)](https://huggingface.co/spaces/canakbs0/climatescope)
[![Model Weights — E3@256](https://img.shields.io/badge/🤗%20Model%20Hub-canakbs0%2Fclimatescope--climatebert--f--256-blue)](https://huggingface.co/canakbs0/climatescope-climatebert-f-256)

- **Live Demo (ZeroGPU):** https://huggingface.co/spaces/canakbs0/climatescope
- **Fine-Tuned Model (`E3@256`, FP32):** https://huggingface.co/canakbs0/climatescope-climatebert-f-256

---

## Architecture

Corporate ESG reports span 80–250+ pages, yet only ~15–30% directly discuss climate change. **ClimateScope** filters reports locally before calling an LLM:

```mermaid
flowchart LR
    A["ESG PDF"] --> B["Multi-Column Extraction (PyMuPDF)"]
    B --> C["Stage 1: Fine-Tuned ClimateBERT-F (E3@256)"]
    C -->|"~78-82% Filtered Out"| D["Non-Climate Text"]
    C -->|"Climate Paragraphs + Positive Pages"| E["Selective Positive-Page Markdown Tables"]
    C --> F["Stage 2: Groq LLM (gpt-oss-120b)"]
    E --> F
    F --> G["Deterministic Verifier (ID + Page + Quote)"]
    G --> H["Structured Climate JSON + Executive Summary"]
```

- **Stage 1 (Gatekeeper):** Fine-tuned FP32 `ClimateBERT-F` (`82.3M`, `max_length=256`) classifies clean `body` paragraphs (`237 para/s` GPU, `12.7 para/s` CPU) and returns climate-positive pages.
- **Stage 2 (Hybrid Extractor):** Extracts Markdown tables **only** on Stage 1 positive pages, runs Pydantic-validated LLM extraction via Groq (`openai/gpt-oss-120b`), and deterministically verifies every `(source_id, page, quote)` citation.

---

## Results

Evaluated **once** (fixed threshold `0.50`) on 2 completely unseen test companies (`Shell plc` + `Sims Limited`, `n=180`, 100% unbiased random, zero company/text leakage):

| Experiment | Model / Regime | Macro F1 | Recall (1) | Precision (1) | PR-AUC | Word Reduction |
|---|---|---:|---:|---:|---:|---:|
| **E3 (Winner)** | `ClimateBERT-F` (`max_len=256`, 3 seeds) | **0.9275 ± 0.0045** | 0.8682 | 0.9107 | **0.9633** | **77.6%** |
| **E5b** | `DistilRoBERTa` + Own Mini-DAPT (`3,292` train paras) | 0.9018 | 0.7674 | 0.9429 | 0.9520 | 80.3% |
| **E5a** | `DistilRoBERTa` (No DAPT control) | 0.8946 | 0.7674 | 0.9167 | 0.9471 | 78.8% |
| **E4** | `DeBERTa-v3-base` (`184M`) | 0.8704 | 0.8837 | 0.7451 | 0.9040 | 72.9% |
| **E1** | `TF-IDF + Logistic Regression` | 0.8438 | 0.6279 | 0.9310 | 0.8686 | 83.7% |
| **E2** | Zero-Shot `ClimateBERT Detector` | 0.6242 | 1.0000 | 0.3945 | 0.7135 | 42.3% |

- **Controlled 82M DAPT Ladder:** `Public 48h DAPT (0.9275)` > `Own Mini-DAPT (0.9018)` > `No-DAPT (0.8946)` > `DeBERTa-v3 184M (0.8704)`.
- **Dataset QA:** 12 companies / 7 sectors, Dual-LLM cross-family consensus ($\kappa = 0.9057$, `96.0%` unanimous), company-based 8/2/2 split (`max_cross_split_jaccard = 0.0851`).
- **Stage 2 Live Audit (`ASX_SGM_2023.pdf`):** **`79.73%`** net hybrid word reduction (`13/32` positive pages scanned, `2/20` climate tables kept), **`27/28` (`96.4%`)** verified claims (`36/36` exact ID+page), **`0` fabricated numbers**.

---

## Quickstart

```bash
git clone https://github.com/canakbs/environment-lm.git
cd environment-lm
pip install -e ".[data,ml,extraction,app,dev]"
```

Create a local `.env` (optional for Stage 1-only mode):
```dotenv
CLIMATESCOPE_MODEL_ID=canakbs0/climatescope-climatebert-f-256
GROQ_API_KEY=your_groq_api_key
```

Run Stage 1 + Stage 2 CLI on any ESG PDF:
```bash
python -m climatescope.extraction.structured_extraction --pdf report.pdf --out output/
```

Run locally with Streamlit, Docker, or `pytest`:
```bash
streamlit run app.py
docker build -t climatescope . && docker run -p 7860:7860 -e CLIMATESCOPE_MODEL_ID=canakbs0/climatescope-climatebert-f-256 -e GROQ_API_KEY=$GROQ_API_KEY climatescope
pytest -q
```

---

## Deep-Dive Documentation

- **Live Demo (HF Spaces):** https://huggingface.co/spaces/canakbs0/climatescope
- **Model Weights (HF Hub):** https://huggingface.co/canakbs0/climatescope-climatebert-f-256
- **Evaluation Report:** [reports/evaluation_report.md](reports/evaluation_report.md)
- **Stage 2 28-Item Audit:** [reports/diagnostics/phase12_stage2_audit.md](reports/diagnostics/phase12_stage2_audit.md)
- **Data Card:** [docs/data_card.md](docs/data_card.md) · **Model Card:** [docs/model_card.md](docs/model_card.md) · **Annotation Guideline:** [docs/annotation_guideline.md](docs/annotation_guideline.md)
