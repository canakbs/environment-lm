# ClimateScope — Project Goals & Living Roadmap

> Living document tracking the scientific goals, end-to-end architecture, scope boundaries, and phase-by-phase progress of **ClimateScope**. Updated as phases complete or decisions evolve.

---

## 1. Mission & Problem Statement

Corporate sustainability, ESG, and responsibility reports routinely span **80–250+ pages**, covering governance, workforce safety, community programs, financial summaries, general environmental topics, and climate disclosures. In practice, only a fraction (~10–25%) of paragraphs directly address **climate change** (GHG emissions, Scope 1/2/3 inventories, net-zero transition plans, physical/transition climate risks, climate adaptation and mitigation).

**ClimateScope** solves this with a reproducible, **two-stage coarse-to-fine NLP pipeline**:

```mermaid
flowchart LR
    A["Corporate ESG PDF (80-250 pages)"] --> B["PDF Extraction & Cleaning"]
    B --> C["Traceable Paragraphs (page + paragraph_id)"]
    C --> D["Stage 1: Fine-Tuned Classifier (High-Recall Climate Gatekeeper)"]
    D -->|Not Climate-Related (0)| E["Filtered Out (~75-85% token reduction)"]
    D -->|Climate-Related (1)| F["Climate Paragraphs + Confidence Scores"]
    F --> G["Stage 2: LLM API Synthesizer & Extractor"]
    G --> H["Structured Climate JSON + Evidence-Grounded Executive Summary"]
```

### Why Two Stages (Encoder Filter + LLM API)?
1. **Cost & Latency Efficiency:** A compact fine-tuned Transformer filters out ~75–85% of non-climate paragraphs locally (even on CPU) before any LLM API call.
2. **Reduced Context Noise & Hallucination:** Feeding only verified climate-related paragraphs prevents *lost-in-the-middle* degradation and keeps the LLM focused on concrete disclosures.
3. **Full Auditability:** Every extracted target or summary statement traces back to exact `(document_id, page, paragraph_id)` evidence.
4. **Clear Metric Motivation:** Because Stage 1 acts as a gatekeeper for Stage 2, **positive-class Recall** is prioritized alongside **Macro F1** — missing a real climate paragraph (False Negative) means Stage 2 never sees it.

---

## 2. Core Objectives & Scope

### In Scope
- **Data Engineering:** Diagnostic-driven PDF extraction, multi-column reading order, header/footer removal, deduplication, and traceable paragraph datasets across **11 distinct companies**.
- **Rigorous Annotation:** Clear English annotation guidelines distinguishing **climate-related (1)** from **non-climate / general environmental (0)**, manual labeling (600–800 paragraphs), and intra-annotator agreement (Cohen's kappa).
- **Leakage-Free Experimental Design:** Strict **company-based split** (target: 7 train / 2 validation / 2 test companies), ensuring zero text or company leakage into validation/test.
- **Model Benchmarking:** Comparing TF-IDF + Logistic Regression, zero-shot ClimateBERT detector, fine-tuned DeBERTa-v3-base, fine-tuned ClimateBERT-F, and optionally ModernBERT-base, with bootstrap 95% confidence intervals, multi-seed variance, ablation (256 vs 512 tokens), and manual error analysis.
- **End-to-End Product Value:** CLI inference pipeline (`PDF -> climate paragraphs`) extended with a Stage 2 LLM API layer producing **structured climate target JSON** and an **evidence-grounded executive summary** plus measured **token reduction** statistics.

### Out of Scope
- Web frontend / UI dashboard
- OCR for scanned/outlined-text PDFs (flagged and excluded/replaced during diagnostics)
- Complex table extraction
- Multilingual reports (English only)
- RAG / vector databases or 7B–8B LLM fine-tuning
- Multi-company scoring / ranking platform

### Success Criterion
The goal is **not** to artificially beat ClimateBERT, but to deliver an honest, methodologically sound, fully reproducible NLP portfolio project for **Summer 2027 NLP/ML/AI/Data Science internship applications**. If ClimateBERT outperforms larger general-domain encoders, that is a valid scientific finding.

---

## 3. Label Boundary: Climate vs. General Environment

To keep labels scientifically consistent and ensure a fair comparison with `ClimateBERT`:
- **Label `1` (Climate-Related):** Paragraphs directly discussing climate change, GHG / CO2 / methane emissions, Scope 1/2/3 accounting, carbon footprint, net-zero or decarbonization targets, carbon pricing/offsets, physical or transition climate risks (TCFD/ISSB), climate adaptation/mitigation/resilience, or energy transition **explicitly linked to emissions or climate goals**.
- **Label `0` (Not Climate-Related):** Social/governance/financial text, generic corporate "sustainability" boilerplate without climate substance, and **non-climate environmental topics** (biodiversity, waste/recycling, plastic packaging, water stewardship, local air/soil pollutants) **unless explicitly connected to climate change or GHG emissions** (e.g., water stress caused by climate change, methane from landfill waste).

*(Exact edge-case rules will be finalized and approved in `docs/annotation_guideline.md` during Phase 4.)*

---

## 4. Phase Roadmap & Progress Tracker

| Phase | Name | Key Deliverables | Status |
|---|---|---|---|
| **0** | Repo & Environment Setup | Directory skeleton, `AGENTS.md`, `PROJECT_GOALS.md`, `pyproject.toml`, `requirements.txt`, `.gitignore`, YAML configs, seed/config/logging utils, smoke tests | Done |
| **1** | Report Registration | `register_reports.py`, verified `data/metadata/reports.csv` (11 companies, SHA-256 hashes, pages, URLs) | Done |
| **2** | PDF Diagnostics | `diagnostics.py`, `reports/diagnostics/pdf_diagnostics.csv`, flagging low-text/outlined PDFs | Pending |
| **3** | Extraction & Segmentation | `pdf_extractor.py`, `paragraph_splitter.py`, `cleaner.py`, `paragraphs.parquet`, exact & near-dedup, spot-check report | Pending |
| **4** | Annotation Preparation | `docs/annotation_guideline.md`, `sampler.py`, blind `labeler_cli.py` | Pending |
| **5** | Human Annotation & QA | 600–800 human labels, 10% re-annotation Cohen's kappa (`agreement.py`), exploration notebook | Pending |
| **6** | Company-Based Split | `splits.py`, committed `data/splits/splits.json` (7 train / 2 val / 2 test), leakage unit tests | Pending |
| **7** | CPU Baselines | E1 (TF-IDF + LogReg) & E2 (ClimateBERT detector) on val/test, metrics unit tests | Pending |
| **8** | Cloud GPU Preparation | `scripts/check_gpu.py`, AMD Developer Cloud / Kaggle / Colab smoke test, private data transfer | Pending |
| **9** | Transformer Fine-Tuning | E4 (DeBERTa-v3), E3 (ClimateBERT-F), optional E5 (ModernBERT), 3 seeds for best model | Pending |
| **10** | Evaluation & Error Analysis | Single-run test benchmark, bootstrap 95% CI, latency/throughput, ablation (256 vs 512), manual error analysis | Pending |
| **11** | Stage 1 Inference CLI | `python -m climatescope.inference.predict` outputting `climate_analysis.json` & `climate_paragraphs.csv` | Pending |
| **12** | Packaging & Documentation | `Dockerfile`, full `pytest` suite, `README.md`, `data_card.md`, `model_card.md`, `evaluation_report.md` | Pending |
| **13** | Stage 2 LLM Extraction & Summary | Structured climate JSON (Pydantic + evidence verification), evidence-grounded executive summary, token reduction report, 20–30 item manual eval | Pending |

---

## 5. Change Log

- **2026-11-28:** Initialized `PROJECT_GOALS.md`. Confirmed **11 unique companies** (target split: 7 train / 2 val / 2 test) and formally adopted the **two-stage architecture** (High-Recall Fine-Tuned Classifier Filter -> LLM API Structured Extraction & Evidence-Grounded Summary).
