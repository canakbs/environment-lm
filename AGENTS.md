# ClimateScope: Coding Agent Instructions

> Master operating instructions for coding agents working in this repository. For living project goals and phase status, see `PROJECT_GOALS.md`.

---

## 0. Project Summary

**ClimateScope** is a reproducible NLP project that classifies paragraphs from English corporate sustainability/ESG/responsibility reports as **climate-related (1)** or **not climate-related (0)**, benchmarks multiple Transformer models, and uses the best high-recall classifier as a **Stage 1 gatekeeper** feeding a **Stage 2 LLM API** for structured climate extraction and evidence-grounded summarization.

- **Purpose:** Portfolio project for Summer 2027 NLP/ML/AI/Data Science internship applications.
- **Focus:** Data engineering, rigorous experimental design, model training, evaluation, and cost-efficient two-stage inference.
- **Dataset Scope:** **12 unique companies** across multiple sectors (raw PDFs stored locally in `data/raw/`, gitignored).
- **Out of Scope:** Frontend UI, OCR, table extraction for Stage 1 training, multilingual text, RAG, 7B–8B LLM fine-tuning, company ranking platform.
- **Stage 2 Hybrid Architecture (Option 2):** Stage 1 classifier trains/evaluates strictly on clean narrative paragraphs (multi-column layout-aware extraction). Stage 2 LLM pipeline consumes Stage 1 climate-positive paragraphs **plus** selectively extracted Markdown tables (`find_tables()`/`pdfplumber`) strictly from those climate-positive pages so tabular Scope 1/2/3 metrics and targets are preserved without polluting Stage 1.
- **Success Criterion:** Honest, reproducible experiments based on real runs. ClimateBERT winning is a completely valid finding.

---

## 1. Agent Operating Rules

1. **Every phase ends with output + verification.** Do not advance until verification passes.
2. **Stop and report at phase boundaries.** Wait for user approval at every human-in-the-loop gate (metadata verification, PDF diagnostics decisions, extraction spot check, guideline approval, labeling, split approval, cloud GPU activation, public release).
3. **Write complete, runnable modules** (`python -m climatescope.<module>` or CLI). No half-finished snippets.
4. **Reproducibility:** Default `seed=42`, parameters read from YAML configs under `configs/`, zero hard-coded absolute paths.
5. **The test set is sacred.** Test companies are never used for training, hyperparameter tuning, augmentation, or threshold selection; evaluated once in final benchmarking.
6. **Never fabricate results.** Benchmark tables only contain results from executed runs; unexecuted experiments stay `TODO`.
7. **Git hygiene:** Raw PDFs, processed text corpora, annotated datasets, and model checkpoints are gitignored. Track only metadata (company, sector, year, report type, URL, SHA-256, page count) and split IDs.
8. **Blind annotation:** Never display model predictions during human labeling (prevents annotation bias and benchmark circularity).
9. **Ask when in doubt.** Do not silently guess ambiguous design choices; ask a brief, concrete question.
10. **Language convention:** Code, comments, commit messages, and repository documentation in **English**; conversation with the user in **Turkish** (technical terms in English).
11. **Keep `PROJECT_GOALS.md` updated** whenever a phase finishes or scope/architecture decisions change.

---

## 2. Phase Overview

- **Phase 0:** Repo skeleton, `pyproject.toml`, `requirements.txt`, `.gitignore`, YAML configs, `utils/` (`config.py`, `seed.py`, `logging.py`), smoke tests.
- **Phase 1:** `ingestion/register_reports.py` -> `data/metadata/reports.csv` for all 12 PDFs (user verifies `company`, `sector`, `report_year`, `report_type`, `source_url`).
- **Phase 2:** `processing/diagnostics.py` -> `reports/diagnostics/pdf_diagnostics.csv`; flag PDFs with `< 80` avg words/page for user decision.
- **Phase 3:** `processing/pdf_extractor.py`, `paragraph_splitter.py`, `cleaner.py` -> `data/processed/paragraphs.parquet`, exact + MinHash near-dedup (Jaccard >= 0.90), `paragraph_counts.csv`, `spot_check.md` (20 random paragraphs/company), unit tests.
- **Phase 4:** `docs/annotation_guideline.md` (climate-only vs general environment rules), `annotation/sampler.py` (600–800 paragraphs; stratified + documented hybrid sampling; unbiased protocol on test companies), blind `annotation/labeler_cli.py`.
- **Phase 5:** Human labeling (600–800 paragraphs), 10% re-labeling intra-annotator Cohen's kappa (`annotation/agreement.py`), `notebooks/02_annotation_analysis.ipynb`.
- **Phase 6:** `data/splits.py` -> committed `data/splits/splits.json` (**8 train / 2 val / 2 test** companies), sector diversity, >= 25–30 positives in val/test, leakage unit test.
- **Phase 7:** CPU baselines — E1 (`TF-IDF + Logistic Regression`, tuned on val only), E2 (`climatebert/distilroberta-base-climate-detector`), optional sanity check on `climatebert/climate_detection` test set.
- **Phase 8:** Cloud GPU setup (`scripts/check_gpu.py`, AMD Developer Cloud MI300X / Kaggle / Colab), 20–30 sample smoke test, BF16/FP32 check, private data transfer.
- **Phase 9:** Full fine-tuning — E4 (`microsoft/deberta-v3-base`), E3 (`climatebert/distilroberta-base-climate-f`), optional E5 (`answerdotai/ModernBERT-base`), 3 seeds for best model (mean +/- std).
- **Phase 10:** Final test evaluation (`benchmark.py`, `latency.py`, `error_analysis.py`), Macro F1 + positive Recall + PR-AUC + bootstrap 95% CI, ablation (256 vs 512), per-company breakdown.
- **Phase 11:** Stage 1 CLI inference (`inference/predict.py`) outputting `climate_analysis.json` and `climate_paragraphs.csv` (plus optional FastAPI).
- **Phase 12:** `Dockerfile` (CPU inference), complete `pytest` suite, `README.md`, `docs/data_card.md`, `docs/model_card.md`, `reports/evaluation_report.md`.
- **Phase 13:** Stage 2 LLM API pipeline (`extraction/structured_extraction.py` & evidence-grounded executive summary) running **only** on Stage 1 climate-positive paragraphs plus selectively extracted Markdown tables from those climate-positive pages (`find_tables()`/`pdfplumber`), with Pydantic validation, evidence matching, token-reduction statistics, and a 20–30 paragraph manual accuracy check.
