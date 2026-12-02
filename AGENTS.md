# ClimateScope: Coding Agent Instructions

> Master operating instructions for coding agents working in this repository. For living project goals and phase status, see `PROJECT_GOALS.md`. For session continuity, see `HANDOFF.md`.

---

## 0. Project Summary

**ClimateScope** is a reproducible NLP project that classifies paragraphs from English corporate sustainability/ESG/responsibility reports as **climate-related (1)** or **not climate-related (0)**, benchmarks multiple Transformer models, and uses the best high-recall classifier as a **Stage 1 gatekeeper** feeding a **Stage 2 LLM API** for structured climate extraction and evidence-grounded summarization.

- **Purpose:** Portfolio project for Summer 2027 NLP/ML/AI/Data Science internship applications.
- **Focus:** Data engineering, rigorous experimental design, model training, evaluation, and cost-efficient two-stage inference.
- **Dataset Scope:** **12 unique companies** across 7 sectors (raw PDFs stored locally in `data/raw/`, gitignored).
- **Compute Environment:** No local GPU. Primary training environment is **Kaggle Notebook (GPU T4 x2)**. Backup: Google Colab. AMD Developer Cloud (ROCm) is optional only (not on the critical path; if credits arrive, run the same configs for cross-hardware validation).
- **Out of Scope:** Full custom web platform (Next.js/React/auth/DB), OCR, table extraction for Stage 1 training, multilingual text, RAG, 7B–8B LLM fine-tuning, company ranking platform. *(A thin Streamlit demo app deployed on Hugging Face Spaces wrapping our Stage 1 + Stage 2 Python modules IS in scope.)*
- **Stage 2 Hybrid Architecture (Option 2):** Stage 1 classifier trains/evaluates strictly on clean narrative paragraphs (multi-column layout-aware extraction, `para_type == "body"`). Stage 2 LLM pipeline consumes Stage 1 climate-positive paragraphs **plus** selectively extracted Markdown tables (`find_tables()`/`pdfplumber`) strictly from those climate-positive pages so tabular Scope 1/2/3 metrics and targets are preserved without polluting Stage 1.
- **Success Criterion:** Honest, reproducible experiments based on real runs. ClimateBERT winning is a completely valid finding.

---

## 1. Agent Operating Rules

1. **Every phase ends with output + verification.** Do not advance until verification passes.
2. **Stop and report at phase boundaries.** Wait for user approval at every human-in-the-loop gate (metadata verification, PDF diagnostics decisions, extraction spot check, guideline approval, labeling, split approval, Kaggle dataset/secrets setup, public release).
3. **Write complete, runnable modules** (`python -m climatescope.<module>` or CLI). No half-finished snippets.
4. **Reproducibility:** Default `seed=42`, parameters read from YAML configs under `configs/`, zero hard-coded absolute paths.
5. **The test set is sacred.** Test companies are never used for training, hyperparameter tuning, augmentation, or threshold selection; evaluated once in final benchmarking.
6. **Never fabricate results.** Benchmark tables only contain results from executed runs; unexecuted experiments stay `TODO`.
7. **Git hygiene:** Raw PDFs, processed text corpora, annotated datasets, and model checkpoints are gitignored. Track only metadata (`reports.csv`), split IDs (`splits.json`), diagnostics, configs, and metrics/logs (`reports/runs/<experiment>/<seed>/metrics.json`).
8. **Blind annotation:** Never display model predictions during human labeling (prevents annotation bias and benchmark circularity).
9. **Ask when in doubt.** Do not silently guess ambiguous design choices; ask a brief, concrete question.
10. **Language convention:** Code, comments, commit messages, and repository documentation in **English**; conversation with the user in **Turkish** (technical terms in English).
11. **Keep `PROJECT_GOALS.md` updated** whenever a phase finishes or scope/architecture decisions change.

---

## 2. Phase Overview

- **Phase 0 (Done):** Repo skeleton, `pyproject.toml`, `requirements.txt`, `.gitignore`, YAML configs, `utils/` (`config.py`, `seed.py`, `logging.py`), smoke tests.
- **Phase 1 (Done):** `ingestion/register_reports.py` -> `data/metadata/reports.csv` for all 12 PDFs (SHA-256, pages, company, sector, year, type).
- **Phase 2 (Done):** `processing/diagnostics.py` -> `reports/diagnostics/pdf_diagnostics.csv` + `pdf_diagnostics_summary.md`; flagged 2 PDFs (`metro_ag_2022`, `tesla_2022`) were replaced with 3 clean PDFs (`shell_2022`, `woodside_energy_2022`, `rwe_2024`); 12/12 pass (`0 flagged`).
- **Phase 3 (Done — v2 verified):** `processing/pdf_extractor.py`, `paragraph_splitter.py`, `cleaner.py`, `build_corpus.py` -> `data/processed/paragraphs.parquet` (4,681 paragraphs, 10 columns including `para_type`), exact + MinHash near-dedup (Jaccard >= 0.90), `paragraph_counts.csv`, `spot_check.md`, 23 passing unit tests.
- **Phase 4 (Done):** `docs/annotation_guideline.md` (climate-only vs general environment rules + 18 sector edge cases), `annotation/sampler.py` (750 `body` paragraphs, Option A: 100% unbiased random on `Shell plc` + `Sims Limited` [180], hybrid on remaining 10 companies [570], split into `gold_val_test_pool.csv` [298] & `silver_train_pool.csv` [452]), blind `annotation/labeler_cli.py`, and Groq API silver labeler `annotation/llm_labeler.py` (`openai/gpt-oss-120b`, micro-batched, Pydantic-validated, adaptive rate-limit pacing).
- **Phase 5 (Done):** LLM-to-Encoder Knowledge Distillation + Dual-LLM Cross-Family Consensus annotation — **8 Train companies (`452` paragraphs)** silver-labeled via Groq API (`openai/gpt-oss-120b`); **2 Val (`Phillips 66`, `Triple Flag Precious Metals`, `118`) + 2 Test (`Shell plc`, `Sims Limited`, `180` unbiased random) = `298` paragraphs** independently cross-labeled by two distinct model families (`openai/gpt-oss-120b` + `qwen/qwen3.8-27b`) achieving **Cohen's kappa = `0.9057`** (`286/298` [96.0%] unanimous; 12 disagreements guideline-adjudicated in `configs/val_test_adjudications.json`). Unified `data/annotations/labels.csv` (`750` rows: `223` positive [29.7%], `527` negative [70.3%]; Val `49` pos, Test `43` pos) built via `annotation/build_labels.py`; commit-safe diagnostics in `reports/diagnostics/annotation_summary.{json,md}` & `dual_llm_val_test_agreement.json`. External 100% human-labeled validation planned via `climatebert/climate_detection` test set in Phases 7 & 10.
- **Phase 6 (Done):** `data/splits.py` -> committed `data/splits/splits.json` (**8 train / 2 val / 2 test** companies: `452` train [`131` pos, 6 sectors] / `118` val [`49` pos, 2 sectors] / `180` test [`43` pos, 2 sectors, 100% unbiased random]), exhaustive cross-split leakage checks (`0` company, `0` ID, `0` exact text, `0` near-dup; `max_cross_split_jaccard = 0.0851`), `tests/test_splits.py`.
- **Phase 7 (Done):** `evaluation/metrics.py` (binary metrics, bootstrap 95% CI, val threshold selection) + `tests/test_metrics.py`; **E1** (`training/baseline.py` — TF-IDF + LogReg tuned strictly on `val`: `macro_f1 = 0.8106`, `recall = 0.6939`, `precision = 0.8500`, `pr_auc = 0.8958` @0.50); **E2** (`evaluation/zero_shot_climatebert.py` — unmodified `climatebert/distilroberta-base-climate-detector`: `val macro_f1 = 0.6007`, `recall = 1.0000`, `precision = 0.5213`, `pr_auc = 0.8108` due to heavy positive prior/broad-ESG FP drift, while achieving `macro_f1 = 0.9572` / `pr_auc = 0.9982` on external human-labeled `climatebert/climate_detection` test `n=400`, vs E1 `macro_f1 = 0.5057` / `pr_auc = 0.9482`). Logged to `reports/runs/` and `reports/benchmark_results.csv`; sacred test split remains untouched until Phase 10.
- **Phase 8 (Code & Local Export Done — Kaggle Human Gate Pending):**
  - Agent deliverables (all implemented, merged to `main`, `48/48` unit tests passing):
    - `src/climatescope/training/export_dapt_corpus.py`: exported train-only unlabeled DAPT corpus (`data/processed/train_unlabeled_dapt.parquet` — strictly `3,292` `body` paragraphs / `195,648` words from the 8 train companies, zero Val/Test leakage).
    - `src/climatescope/training/train_dapt_mlm.py`: FP32 MLM Mini-DAPT on `distilroberta-base` (82M), dynamic padding, epoch checkpoints + `--resume_from_checkpoint`, train/eval perplexity logging. *(Architectural note: `DeBERTa-v3-base` uses ELECTRA-style RTD without a pretrained MLM head, so it is fine-tuned directly rather than MLM-adapted.)*
    - `src/climatescope/training/train_transformer.py` + `_transformer_utils.py`: device-agnostic (`cuda`/`cpu`) FP32 classifier fine-tuning for E3/E4/E5a/E5b, dynamic padding, batch 8 x grad_accum 4, early stopping on val Macro F1, epoch resume, sacred test exclusion, and standardized `reports/runs/<experiment>/<seed>/val_metrics.json` output.
    - `configs/dapt_distilroberta.yaml`, `scripts/check_gpu.py`, `scripts/smoke_test.sh`, `scripts/run_experiments.sh` (`dapt | models | all`, parallel single-GPU `CUDA_VISIBLE_DEVICES=0/1`), thin `notebooks/kaggle_runner.ipynb` (pinned commit SHA), and `tests/test_training.py`.
  - Remaining human gate before Phase 9: upload `data/annotations/labels.csv`, `data/splits/splits.json`, and `data/processed/train_unlabeled_dapt.parquet` as a **private Kaggle Dataset** (`climatescope-data`), configure Kaggle Notebook (`Accelerator = GPU T4 x2`, `Internet = On`, `HF_TOKEN` secret, `CLIMATESCOPE_COMMIT=<HEAD SHA>`), and run the smoke test.
  - Session resilience: 9-hour ephemeral sessions -> save checkpoint + trainer state every epoch to `/kaggle/working/`, support `--resume_from_checkpoint`, export `reports/runs/<experiment>/<seed>/metrics.json` (only metrics/logs enter git; checkpoints never enter git).
  - Optional AMD Developer Cloud: if credits arrive later, run identical configs for ROCm verification (30-day clock; destroy VM immediately after run).
- **Phase 9 (Mini-DAPT & Fine-Tuning on Kaggle T4 x2):**
  - Default fine-tuning settings: `max_length=512` with **dynamic padding**, `per_device_train_batch_size=8` (4 if OOM), `gradient_accumulation_steps=4` (effective batch 32), `epochs=3–5`, `lr=2e-5` (grid: `1e-5, 2e-5, 3e-5`), `weight_decay=0.01`, `AdamW` + linear scheduler, `warmup_ratio=0.06`, early stopping on validation Macro F1, **FP32 default** (T4 does not support BF16; FP16 only as optional experiment and compared against FP32 due to DeBERTa-v3 FP16 instability).
  - Parallelism: two independent single-GPU processes (`CUDA_VISIBLE_DEVICES=0` and `=1`) for parallel seeds or models — **no DDP/multi-GPU training**.
  - Experiments (controlled DAPT & architecture benchmark):
    - **E3:** `climatebert/distilroberta-base-climate-f` (48h public DAPT, 82M -> fine-tuned).
    - **E4:** `microsoft/deberta-v3-base` (184M RTD backbone -> fine-tuned directly).
    - **E5a (Control):** `distilroberta-base` (82M, NO DAPT -> fine-tuned directly).
    - **E5b (Own Mini-DAPT):** `distilroberta-base` (82M) -> **Own MLM DAPT** on `3,292` unlabeled train-company paragraphs (`195,648` words) -> fine-tuned! Enables an exact apples-to-apples 82M ablation: *No-DAPT (`E5a`)* vs *Own Mini-DAPT (`E5b`)* vs *48h Public DAPT (`E3`)*.
    - Optional **E6:** `answerdotai/ModernBERT-base` (skip and document if unsupported/too slow on T4).
  - Order: smoke test -> Mini-DAPT (`distilroberta-base` MLM) -> single-seed E3, E4, E5a, E5b -> val LR sweep -> 3 seeds (`42, 123, 2025`) for top model(s) (`mean +/- std`), logging config + seed + git commit hash + metrics.
- **Phase 10 (Done):** Single-shot sacred test evaluation (`benchmark.py`, `latency.py`, `error_analysis.py`, `report.py`), bootstrap 95% CI, GPU/CPU latency, 256 vs 512 ablation, per-company breakdown, FP/FN error analysis; winning `E3@256` (`Macro F1 = 0.9275 ± 0.0045`, `PR-AUC = 0.9633 ± 0.0014`, `77.6%` word reduction) saved locally (`artifacts/E3_climatebert_f/lr_3e-5_maxlen_256/seed_42/best_model/`).
- **Phase 11 (Stage 1 Inference Engine & CLI):** Reusable `inference/predict.py` (reusing Phase 3 PDF extraction/cleaning + FP32 `E3@256` classifier loaded from local path or HF Hub ID) returning structured Stage 1 outputs + CLI outputting `climate_analysis.json` and `climate_paragraphs.csv`.
- **Phase 12 (Stage 2 Hybrid LLM Extraction & Summary):** Selective Markdown table extraction (`table_extractor.py`) strictly on Stage-1 climate-positive pages + Groq OpenAI-compatible LLM pipeline (`extraction/structured_extraction.py`) with Pydantic validation, evidence verification, evidence-grounded Executive Summary, token-reduction statistics, and a 20–30 paragraph manual accuracy check.
- **Phase 13 (Thin Streamlit Demo on Hugging Face Spaces, Packaging & Portfolio Docs):** Thin `app.py` (Streamlit UI wrapping `inference/` + `extraction/`), winning `E3@256` uploaded to Hugging Face Model Hub, deployed live on **Hugging Face Spaces (Streamlit SDK, 16 GB RAM CPU, `GROQ_API_KEY` secret)**, `Dockerfile`, full `pytest` suite, `README.md`, `docs/data_card.md`, `docs/model_card.md`.
