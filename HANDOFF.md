# ClimateScope — Session Handoff & Continuation Guide

> **Purpose:** Complete context transfer from Session 1 (Phases 0–3) to Session 2 (Phase 4 onward). Read this file together with `AGENTS.md` and `PROJECT_GOALS.md` before taking action.

---

## 1. Strategic & Architectural Decisions Locked In

1. **Core Task & Label Boundary (Climate-Only, NOT Broad Environment):**
   - Binary classification of corporate ESG/sustainability report paragraphs: **climate-related (`1`)** vs **not climate-related (`0`)**.
   - **Why climate-only:** Ensures an apples-to-apples benchmark against `ClimateBERT`, matches TCFD/ISSB S2 scope, and maximizes intra-annotator Cohen's kappa.
   - General environmental topics (biodiversity, waste, plastic packaging, water stewardship, SOx/NOx local pollution) are **`0`** unless explicitly linked to climate change or GHG/methane emissions in the paragraph.
2. **Two-Stage Hybrid Architecture (Option 2):**
   - **Stage 1 (Fine-Tuned Classifier — High-Recall Gatekeeper):** Trained and evaluated strictly on clean narrative paragraphs (`para_type == "body"`). High positive-class Recall is prioritized alongside Macro F1 so real climate disclosures are not dropped before Stage 2.
   - **Stage 2 (Phase 13 LLM API Layer):** Consumes Stage 1 climate-positive paragraphs **plus** selectively extracted Markdown tables (`find_tables()`/`pdfplumber`) strictly from those climate-positive pages. Produces structured climate JSON (Pydantic-validated + evidence-matched to `page`/`paragraph_id`), an evidence-grounded Climate Executive Summary, and measured token-reduction statistics (~75–85% reduction).
3. **Compute & Training Environment (Updated 2026-11-30):**
   - Local machine: **Windows, Python 3.11.4 (system environment, no local GPU)**.
   - Primary GPU training environment: **Kaggle Notebook (GPU T4 x2)**. Backup: Google Colab. AMD Developer Cloud (ROCm) is optional only (not on the critical path).
   - Training precision: **FP32 default** (`fp16: false`, `bf16: false` — T4 lacks BF16 and DeBERTa-v3 can suffer FP16 instability; FP16 only as optional comparison experiment).
   - Parallelism: Two independent single-GPU processes (`CUDA_VISIBLE_DEVICES=0` and `=1`) for parallel seeds or models (no DDP/multi-GPU).
   - Batching: `per_device_train_batch_size: 8` (4 if OOM), `gradient_accumulation_steps: 4` (effective batch 32), `max_length: 512` with **dynamic padding**.
4. **Language & Hygiene Rules:**
   - Code, comments, commit messages, and repo docs in **English**; user communication in **Turkish** (technical terms in English).
   - Remote GitHub repo: `https://github.com/canakbs/environment-lm` (`main` branch).
   - Never commit `data/raw/`, `data/processed/`, `data/annotations/`, `artifacts/`, or model weights.

---

## 2. Work Completed in Session 1 (Phases 0–3)

### Phase 0 — Repo & Environment Setup (`Done`, committed `1284600`)
- Created full `src/climatescope/` package layout, `pyproject.toml` (installed editable via `pip install -e .`), `requirements.txt`, `.gitignore`, `README.md`, `AGENTS.md`, `PROJECT_GOALS.md`.
- Implemented reusable utilities: `utils/config.py` (YAML loader + project-root path resolver), `utils/seed.py` (`seed=42`), `utils/logging.py`.
- Installed `datasketch` (`2.0.0`); system Python already has `pymupdf`, `pdfplumber`, `pandas`, `pyarrow`, `scikit-learn`, `transformers`, `datasets`, `torch`, `accelerate`, `matplotlib`, `pydantic`, `pytest`. *(Only `evaluate` is still not installed locally; install when needed in Phase 7/9.)*

### Phase 1 & Phase 2 — Report Registration & PDF Diagnostics (`Done`, committed `6291be5`)
- Implemented `src/climatescope/ingestion/register_reports.py` (`configs/report_metadata.yaml` -> `data/metadata/reports.csv`) and `src/climatescope/processing/diagnostics.py` (`reports/diagnostics/pdf_diagnostics.csv` + auto-generated `reports/diagnostics/pdf_diagnostics_summary.md`).
- **Diagnostics caught 2 unusable PDFs** in the initial batch: `OTC_MTAGF_2022.pdf` (METRO AG, 5.0 words/page, outlined text) and `NASDAQ_TSLA_2022.pdf` (Tesla, 27.0 words/page, slide deck).
- User replaced those 2 PDFs with 3 text-rich corporate reports (`NYSE_SHEL_2022.pdf`, `NYSE_WDS_2022.pdf`, `OTC_RWNEF_2024.pdf`), giving **12 unique companies** across **7 sectors**, **816 total pages**, **391,268 total words**, **0 flagged PDFs** (target split restored to **8 train / 2 val / 2 test**).

### Phase 3 — Layout-Aware Extraction, Segmentation, Cleaning & Dedup (`Done — v2 verified`, **uncommitted locally!**)
- Built 4 modules:
  - `src/climatescope/processing/pdf_extractor.py`: PyMuPDF `get_text("dict")`, two-pass repeating header/footer & standalone margin page-number removal (top/bottom 8%, >=30% pages), full-width band slicing + recursive XY-cut multi-column reading order, **span-level bold/font-size heading separation**, and **span-level superscript footnote stripping** (protecting `CO2`, `CH4`, `m2`, `Scope 1`, etc.).
  - `src/climatescope/processing/paragraph_splitter.py`: Within-column, cross-column, and **cross-page merge pass** for mid-sentence breaks; **15,034-token corpus-lexicon + compound-rule dehyphenation**; glyph normalization (`Ǣ`, Wingdings PUA, Bayer `//` -> `•`); safe fallback footnote marker cleanup; sentence-boundary splitting for `>250` word paragraphs.
  - `src/climatescope/processing/cleaner.py`: Config-driven quality filters (`25–250` words, numeric/table noise, dot-leader & dotless TOCs, ALL-CAPS & spaced-letter banners, English check), non-destructive **`para_type` tagging** (`body`, `index`, `footnote`, `disclaimer`, `quote`), exact SHA-256 dedup, and `datasketch` MinHash LSH + exact Jaccard (`>= 0.90`) near-dedup.
  - `src/climatescope/processing/build_corpus.py`: End-to-end CLI (`python -m climatescope.processing.build_corpus`).
- **Verified Phase 3 v2 Outputs:**
  - `data/processed/paragraphs.parquet` (gitignored): **4,681 rows × 10 columns** (`document_id, company, sector, report_year, report_type, page, paragraph_id, para_type, text, n_words`), **0 nulls**, words in `25–249`.
  - `para_type` distribution: **`body`: 4,528 (96.7%)** | `index`: 49 | `footnote`: 43 | `disclaimer`: 42 | `quote`: 19.
  - Exact dups removed: 12 within-company, 0 cross-company; Near dups removed: 2 within-company, 0 cross-company.
  - Residual artifact scan across all 4,681 paragraphs: `over-thecounter`, `riskbased`, `nextgeneration`, `dietrelated`, `supplierspecific`, `gasfired`, `year-onyear`, `coowner`, `Ǣ`, `// ` -> **all 0**.
  - Diagnostics: `reports/diagnostics/paragraph_counts.csv` and `reports/diagnostics/spot_check.md` (240 sampled paragraphs, 20/company, with `para_type`).
  - Tests: `pytest -v` -> **23/23 PASSED** (`test_smoke.py`, `test_register_reports.py`, `test_diagnostics.py`, `test_processing.py`).

### Current Per-Company Clean Corpus Summary (12 Companies)

| Company | Sector | Pages | Final Paragraphs | `body` | Non-body (`index/fn/disc/quote`) | Mean Words |
|---|---|---:|---:|---:|---:|---:|
| Bayer AG | Healthcare | 157 | 1,264 | 1,255 | 9 | 70.4 |
| Woodside Energy | Energy | 128 | 735 | 705 | 30 | 53.5 |
| Google (Alphabet) | Technology | 86 | 693 | 685 | 8 | 58.0 |
| Shell plc | Energy | 91 | 426 | 387 | 39 | 60.3 |
| Whitehaven Coal | Energy | 58 | 354 | 351 | 3 | 42.5 |
| Phillips 66 | Energy | 88 | 338 | 331 | 7 | 56.1 |
| Triple Flag Precious Metals | Materials | 77 | 318 | 289 | 29 | 68.2 |
| Sims Limited | Industrials | 32 | 238 | 229 | 9 | 61.5 |
| Danone | Consumer Staples | 31 | 120 | 120 | 0 | 61.2 |
| Northern Oil and Gas | Energy | 32 | 90 | 71 | 19 | 52.1 |
| RWE AG | Utilities | 20 | 66 | 66 | 0 | 47.9 |
| Lanthanein Resources | Materials | 16 | 39 | 39 | 0 | 46.5 |
| **TOTAL** | **7 sectors** | **816** | **4,681** | **4,528** | **153** | **25–249** |

> **Important note for Phase 4 sampling:** Paragraph volume is highly skewed (`Bayer 1,255` vs `Lanthanein 39`, `RWE 66`, `NOG 71`). Phase 4 `sampler.py` MUST filter to `para_type == "body"` and use **company-stratified sampling with per-company caps**!

---

## 3. Exact Next Steps (Phase 4 -> Phase 13)

### Immediate First Action in New Chat
1. **Commit & push Phase 3 v2 + Kaggle config/doc updates** (currently modified/untracked locally: `AGENTS.md`, `PROJECT_GOALS.md`, `HANDOFF.md`, `configs/{climatebert,deberta,modernbert}.yaml`, `src/climatescope/processing/{pdf_extractor,paragraph_splitter,cleaner,build_corpus}.py`, `tests/test_processing.py`, `reports/diagnostics/{paragraph_counts.csv,spot_check.md}`). Confirm user approval on `spot_check.md` first if not yet confirmed.

### Phase 4 — Annotation Preparation (Next Implementation Phase)
- Write **`docs/annotation_guideline.md`** (English): clear climate-only (`1`) vs non-climate / general environment (`0`) decision rules, concrete edge-case examples drawn from our actual sectors (e.g., renewable energy tied to emissions vs energy cost; water stress tied to climate change vs general water management; methane vs SOx/NOx air pollution; fossil fuel LNG transition claims; circular packaging vs carbon footprint). **Stop for user guideline approval.**
- Implement **`src/climatescope/annotation/sampler.py`**:
  - Select **600–800 paragraphs** strictly from `para_type == "body"`.
  - **Company-balanced stratified sampling** (handle smaller companies like Lanthanein 39 / RWE 66 / NOG 71 gracefully, cap large companies like Bayer/Woodside/Google so no company dominates).
  - **Hybrid sampling (random + keyword-enriched pool)** documented cleanly (recording `sampling_source: random | keyword` per row so data card & split analysis stay transparent).
  - **Important methodological note:** Keep **unbiased random sampling** (or a clearly documented fixed protocol) on candidate test companies so test distribution reflects real-world deployment! Discuss with user whether to designate the 2 test companies *before* hybrid keyword sampling (recommended!) or apply a documented protocol uniformly.
- Implement **`src/climatescope/annotation/labeler_cli.py`**:
  - Terminal UI showing paragraph text only (optionally hiding company name to minimize bias). **NEVER display any model predictions.**
  - Controls: `1` (climate), `0` (not climate), `s` (skip/ambiguous), `b` (back), `q` (quit).
  - Writes immediately to `data/annotations/labels.csv` (gitignored) with resume support + progress counter.
- Unit tests for sampler & labeler persistence (`tests/test_annotation.py`).

### Phase 5 — Human Labeling & Quality Assurance
- Human labels 600–800 paragraphs (quick check after first 300).
- Implement **`src/climatescope/annotation/agreement.py`**: re-label a random 10% subset after a few days, compute **intra-annotator Cohen's kappa**; refine guideline if kappa is low.
- Create **`notebooks/02_annotation_analysis.ipynb`**: class balance, company/sector distribution, sampling-source breakdown.

### Phase 6 — Company-Based Split
- Implement **`src/climatescope/data/splits.py`**:
  - Company-level split: **8 train / 2 val / 2 test** companies.
  - Ensure sector diversity in val and test, and `>= 25–30` positive examples in both val and test.
  - Write and **commit** `data/splits/splits.json` (company assignments + `paragraph_id` lists).
  - Unit test verifying **zero company overlap** and **zero exact/near-duplicate text leakage** between train and val/test.
- **Stop for user split approval (locked once approved).**

### Phase 7 — CPU Baselines
- Implement **`src/climatescope/evaluation/metrics.py`** (accuracy, precision, recall, macro F1, PR-AUC, confusion matrix, bootstrap 95% CI) + unit tests on hand-crafted examples.
- **E1 (`src/climatescope/training/baseline.py`):** TF-IDF + Logistic Regression tuned strictly on validation (`configs/baseline.yaml`).
- **E2:** Unmodified `climatebert/distilroberta-base-climate-detector` inference on val/test (CPU). Optional sanity check on `climatebert/climate_detection` test set (400 paragraphs, CC BY-NC-SA 4.0).
- Write first rows of `reports/benchmark_results.csv`.

### Phase 8 — Kaggle Notebook (GPU T4 x2) Training Setup
- **Human one-time setup:** Phone-verified Kaggle account; upload labeled CSV + `splits.json` as a **private Kaggle Dataset**; Notebook settings: `Accelerator = GPU T4 x2`, `Internet = On`; add `HF_TOKEN` (and optional `WANDB_API_KEY`) to Kaggle Secrets; check weekly GPU quota (~30 hrs).
- **Agent deliverables:**
  - `scripts/check_gpu.py`: `torch.cuda.is_available()`, GPU count/names, VRAM, `torch.__version__`.
  - `scripts/smoke_test.sh`: 20–30 samples, 1 short train step + 1 eval step (must pass before full runs).
  - `scripts/run_experiments.sh`: sequential/parallel runner executing configs cleanly (device-agnostic `cuda`/`cpu`).
  - `notebooks/kaggle_runner.ipynb`: **thin runner only** (no training logic): `git clone` + `git checkout <sha>`, `pip install -e .`, link/copy private dataset from `/kaggle/input/...`, run `check_gpu.py`, run `bash scripts/run_experiments.sh <config>`, save metrics/logs/best checkpoint to `/kaggle/working/`.
  - Session resilience (9-hr limit): epoch-end checkpoint + trainer state saving, `--resume_from_checkpoint`, standardized metric export at `reports/runs/<experiment>/<seed>/metrics.json` (only metrics/logs enter git; checkpoints never enter git).
  - Optional AMD Developer Cloud: if credits arrive, run identical configs for ROCm verification (30-day clock; destroy VM when done).

### Phase 9 — Fine-Tuning on Kaggle T4 x2
- Shared defaults (already updated in `configs/{deberta,climatebert,modernbert}.yaml`): `max_length=512` + dynamic padding, `batch_size=8` (4 if OOM), `grad_accum=4` (effective 32), `epochs=3–5`, `lr=2e-5` (grid `1e-5, 2e-5, 3e-5`), `weight_decay=0.01`, AdamW + linear, `warmup_ratio=0.06`, early stopping on val Macro F1, **FP32 default** (FP16 optional experiment only; compare vs FP32 for DeBERTa-v3).
- Parallel execution on T4 x2: two independent single-GPU processes (`CUDA_VISIBLE_DEVICES=0` and `=1`), no DDP.
- Order: smoke test (measure 1-epoch runtime first) -> single-seed **E4** (`microsoft/deberta-v3-base`) & **E3** (`climatebert/distilroberta-base-climate-f`) -> val LR sweep -> **3 seeds** (`42, 123, 2025`) for best model (`mean +/- std`) -> optional **E5** (`answerdotai/ModernBERT-base`, skip & document if incompatible/slow on T4).
- All seeds fixed (`random`, `numpy`, `torch`, Trainer `seed` + `data_seed`); log config + seed + git commit hash + metrics.

### Phase 10 — Final Test Evaluation & Error Analysis
- `evaluation/benchmark.py`: evaluate all models **once** on sacred test set -> `reports/benchmark_results.csv` (Macro F1, positive Recall, Precision, Accuracy, PR-AUC, confusion matrix, **bootstrap 95% CI**).
- `evaluation/latency.py`: CPU & GPU inference latency + throughput (paragraphs/sec).
- Ablation: `max_length` 256 vs 512. Per-company/per-sector test breakdown.
- `evaluation/error_analysis.py` + `notebooks/03_error_analysis.ipynb`: export misclassifications for manual categorization (general sustainability, environmental protection, renewable energy, climate risk, carbon reduction, net-zero).
- Every number in `reports/evaluation_report.md` generated programmatically from CSVs.

### Phase 11 — Stage 1 Inference CLI
- `python -m climatescope.inference.predict --pdf <path> --model <path_or_hub_id> --out output/`
- Outputs: `climate_analysis.json`, `climate_paragraphs.csv` (page, paragraph_id, score, text), console summary. Optional FastAPI endpoint (`POST /analyze`).

### Phase 12 — Docker, Tests & Documentation
- `Dockerfile` (CPU inference image; Kaggle CUDA training note in `README.md`).
- Complete `pytest` suite (`extraction`, `cleaning`, `dedup`, `split leakage`, `metrics`, `inference`).
- Portfolio-grade English docs: `README.md`, `docs/data_card.md`, `docs/model_card.md`, `reports/evaluation_report.md`.
- **Human gate:** Final review & public release decision (including annotation distribution policy).

### Phase 13 — Stage 2 LLM Extraction & Evidence-Grounded Summary (Option 2 Hybrid)
- Runs **strictly** on Stage 1 climate-positive paragraphs **plus** selectively extracted Markdown tables (`find_tables()`/`pdfplumber`) from those climate-positive pages only.
- Structured JSON schema (`topic, scope, target, target_year, baseline_year, unit, evidence{page, paragraph_id}`), `null` when absent, Pydantic validation, source-paragraph evidence verification, evidence-grounded Executive Summary, token-reduction statistics, and 20–30 paragraph manual accuracy check.

---

## 4. Suggested Prompt to Start Session 2

```text
Bu repo ClimateScope projesi. Önce HANDOFF.md, AGENTS.md ve PROJECT_GOALS.md dosyalarını oku.
Faz 0–3 tamamlandı (23/23 pytest geçiyor). Faz 3 çıktılarını commit+push edip Faz 4 (annotation_guideline.md, company-stratified sampler.py ve blind labeler_cli.py) ile devam edelim.
```
