# ClimateScope — Session Handoff & Continuation Guide

> **Purpose:** Complete context transfer from Sessions 1–2 (Phases 0–7 complete) to **Session 3 (Phase 8 onward: Kaggle T4 x2 Mini-DAPT + Transformer Fine-Tuning)**. Read this file together with `AGENTS.md` and `PROJECT_GOALS.md` before taking action.

---

## 1. Strategic & Architectural Decisions Locked In

1. **Core Task & Label Boundary (Strictly Climate-Only, NOT Broad Environment):**
   - Binary classification of corporate ESG/sustainability report paragraphs (`para_type == "body"`): **climate-related (`1`)** vs **not climate-related (`0`)**.
   - Aligned with TCFD / ISSB IFRS S2 and ClimateBERT; general environmental topics (water, waste, plastic packaging, tailings, biodiversity, local `NOx/SOx/PM` air pollutants) and generic ESG boilerplate are **`0`** unless explicitly linked to climate change or GHG/methane emissions (`docs/annotation_guideline.md`).
2. **Two-Stage Hybrid Architecture (Option 2):**
   - **Stage 1 (Fine-Tuned High-Recall Climate Gatekeeper):** Trained and evaluated strictly on clean narrative paragraphs (`para_type == "body"`). Prioritizes **positive-class Recall** alongside **Macro F1** so true climate disclosures are not lost before Stage 2.
   - **Stage 2 (Phase 13 LLM API Layer):** Consumes Stage 1 climate-positive paragraphs **plus** selectively extracted Markdown tables (`find_tables()`/`pdfplumber`) strictly from those climate-positive pages -> Pydantic-validated structured climate JSON + evidence-grounded Executive Summary + measured token-reduction statistics (~75–85%).
3. **Annotation & Distillation Architecture (Locked in Phase 5):**
   - **LLM-to-Encoder Knowledge Distillation + Dual-LLM Cross-Family Consensus:**
     - **Train (`8` companies, `452` paragraphs):** Labeled via Groq API (`openai/gpt-oss-120b`, `reasoning_effort="low"`, `temperature=0.0`, Pydantic-validated).
     - **Val (`2` companies, `118`) + Test (`2` companies, `180` 100% unbiased random) = `298` paragraphs:** Independently cross-labeled by **two distinct model families** (`openai/gpt-oss-120b` + `qwen/qwen3.8-27b`), achieving **Cohen's $\kappa = 0.9057$** (`286/298` [96.0%] unanimous; `12` disagreements transparently adjudicated per guideline in `configs/val_test_adjudications.json`).
   - **External 100% Human-Labeled Benchmark (`climatebert/climate_detection` test split, `n=400`):** Evaluated alongside our 12-company split in Phases 7 & 10 to prevent evaluation circularity and validate generalization to human ground truth.
4. **Controlled Own Mini-DAPT Decision (Locked for Phases 8–9):**
   - User wants hands-on domain adaptation (not just quick off-the-shelf fine-tuning).
   - **Architectural decision:** **`distilroberta-base` (82M)** selected as the Own Mini-DAPT backbone (Masked Language Modeling strictly on the **`3,292` unlabeled `body` paragraphs / `195,648` words** from the **8 Train companies ONLY** — zero Val/Test company leakage!).
   - **Why `distilroberta-base` instead of `DeBERTa-v3-base` for MLM:** `microsoft/deberta-v3-base` was pretrained with ELECTRA-style RTD (no pretrained MLM head in HF weights), so it is fine-tuned directly for classification (**E4**). Using `distilroberta-base` enables a textbook **controlled 82M ablation** on identical architecture:
     - **E5a:** `distilroberta-base` (No DAPT -> direct fine-tune)
     - **E5b:** `distilroberta-base` + **Own Mini-DAPT** (`3,292` train-only paragraphs, MLM) -> fine-tune
     - **E3:** `climatebert/distilroberta-base-climate-f` (48h public DAPT -> fine-tune)
   - Compared alongside **E1** (`TF-IDF + LogReg`), **E2** (`Zero-Shot ClimateBERT`), and **E4** (`DeBERTa-v3-base`).
5. **Compute & Environment:**
   - Local machine: **Windows, Python 3.11.4, no local GPU** (`torch 2.14.0+cpu`, `torchvision 0.29.2` [upgraded in Session 2 to fix `torchvision::nms` mismatch], `transformers 4.57.0`, `datasets`, `openai`, `python-dotenv`, `pydantic`, `pymupdf`, `pdfplumber`, `datasketch`, `scikit-learn`, `pytest`). Local `.env` holds `GROQ_API_KEY` (gitignored).
   - Primary GPU training environment: **Kaggle Notebook (GPU T4 x2)**. Backup: Google Colab. AMD Developer Cloud (ROCm) optional only.
   - Training defaults: **FP32 default** (`fp16: false`, `bf16: false`), `max_length=512` + dynamic padding, `batch_size=8` (4 if OOM) × `grad_accum=4` (effective 32), independent single-GPU processes (`CUDA_VISIBLE_DEVICES=0` and `=1`, no DDP).
6. **Language & Hygiene Rules:**
   - Code, comments, commit messages, and repo docs in **English**; user communication in **Turkish** (technical terms in English).
   - Remote repo: `https://github.com/canakbs/environment-lm` (`main` branch).
   - Never commit `.env`, `data/raw/`, `data/processed/`, `data/annotations/`, `artifacts/`, or model checkpoints.

---

## 2. Work Completed in Sessions 1–2 (Phases 0–7 — All Verified, `43/43` Tests Passing)

### Phases 0–3 (Session 1 — Commits `1284600`, `6291be5`, `73141ef`)
- **Phase 0:** Repo skeleton, `pyproject.toml`, `requirements.txt`, `.gitignore`, YAML configs, `utils/{config,seed,logging}.py`, smoke tests.
- **Phase 1 & 2:** `ingestion/register_reports.py` + `processing/diagnostics.py`. Caught 2 low-text PDFs (`metro_ag_2022`, `tesla_2022`), replaced with 3 clean PDFs (`shell_2022`, `woodside_energy_2022`, `rwe_2024`) -> **12 unique companies**, **7 sectors**, **816 pages**, **0 flagged PDFs**.
- **Phase 3 (v2 verified):** `processing/{pdf_extractor,paragraph_splitter,cleaner,build_corpus}.py` -> `data/processed/paragraphs.parquet` (**4,681 rows × 10 cols**, `4,528 body`, `49 index`, `43 footnote`, `42 disclaimer`, `19 quote`; exact + MinHash near-dedup `Jaccard >= 0.90`; 15,034-token lexicon dehyphenation; `paragraph_counts.csv` + `spot_check.md`).

### Phase 4 — Annotation Preparation (`Done`, Commits `d2f80ef`, `eb4f436`)
- **`docs/annotation_guideline.md`:** Strictly climate-only (`1` vs `0`) guideline, 18 sector-grounded edge cases, 5 tie-breaker rules, blind QA protocol.
- **`src/climatescope/annotation/sampler.py`:** Water-filling company-stratified `body`-only sampler (`seed=42`, `target_total=750`, Option A: 100% `unbiased_random` `90`/company on `Shell plc` & `Sims Limited` [`180`], 65/35 `hybrid` on remaining 10 companies [`570`]). Splits cleanly into `gold_val_test_pool.csv` (`298`) & `silver_train_pool.csv` (`452`). Diagnostics committed in `reports/diagnostics/sampling_summary.{csv,md}`.
- **`src/climatescope/annotation/labeler_cli.py`:** Strictly blind terminal CLI with atomic writes & resume (retained as reusable QA tool).
- **`src/climatescope/annotation/llm_labeler.py`:** Micro-batched (`batch_size=8`) Groq OpenAI-compatible labeler with Pydantic validation, adaptive `x-ratelimit-*` TPM pacing, `429` retry/backoff, single-item fallback, and atomic resume.

### Phase 5 — Annotation & Dual-LLM Cross-Family QA (`Done`, Commit `d7e4acd`)
- **Train (`452` paragraphs, 8 companies, 6 sectors):** Labeled with Groq `openai/gpt-oss-120b` (`0` errors/fallbacks; `131` positive [`29.0%`], `321` negative; `446` high / `6` medium / `0` low confidence; `reports/diagnostics/silver_train_summary.json`).
- **Val + Test (`298` paragraphs, 4 companies):** Independently cross-labeled by `openai/gpt-oss-120b` (`90` pos) and `qwen/qwen3.8-27b` (`94` pos) via `annotation/agreement.py`:
  - **Inter-LLM Cohen's $\kappa = 0.9057$** (*Almost Perfect Agreement*; `286/298` [`96.0%`] unanimous; `Sims Limited` `90/90` 100% unanimous).
  - **12 disagreements** adjudicated strictly against `docs/annotation_guideline.md` and logged transparently in `configs/val_test_adjudications.json`.
- **Unified Dataset:** Built via `src/climatescope/annotation/build_labels.py` -> `data/annotations/labels.csv` (gitignored, **750 rows**: `223` positive [`29.7%`], `527` negative [`70.3%`]). Commit-safe summaries: `reports/diagnostics/annotation_summary.{json,md}` & `dual_llm_val_test_agreement.json`.

### Phase 6 — Company-Based Split (`Done`, Commit `666efb1`)
- **`src/climatescope/data/splits.py`** + **`tests/test_splits.py`** -> committed **`data/splits/splits.json`**:
  - **`train` (8 companies, 6 sectors):** `Bayer AG`, `Danone`, `Google (Alphabet)`, `Lanthanein Resources`, `Northern Oil and Gas`, `RWE AG`, `Whitehaven Coal`, `Woodside Energy` -> **`452` paragraphs (`131` pos, `29.0%`)**.
  - **`val` (2 companies, 2 sectors):** `Phillips 66` (Energy), `Triple Flag Precious Metals` (Materials) -> **`118` paragraphs (`49` pos, `41.5%`)**.
  - **`test` (2 companies, 2 sectors — SACRED, 100% `unbiased_random`):** `Shell plc` (Energy), `Sims Limited` (Industrials) -> **`180` paragraphs (`43` pos, `23.9%`)**.
- **Exhaustive Cross-Split Leakage Audit (`155,936` pairs):** `0` company overlap, `0` ID overlap, `0` exact-text overlap, `0` near-duplicate overlap (**`max_cross_split_jaccard = 0.0851`** vs `0.90` threshold).

### Phase 7 — CPU Baselines (`Done`, Commit `bb00975`)
- Implemented `evaluation/metrics.py`, `training/baseline.py` (**E1**), `evaluation/zero_shot_climatebert.py` (**E2**), `tests/test_metrics.py` (**`43/43` unit tests passing**). Sacred test split remains completely untouched for Phase 10.
- **Verified Results (`reports/benchmark_results.csv` & `reports/runs/`):**

| Experiment | Split | Macro F1 (`95% CI`) | Recall (`1`) | Precision (`1`) | PR-AUC | Throughput (para/s) |
|---|---|---:|---:|---:|---:|---:|
| **E1: TF-IDF + LogReg** | `val` (`n=118`) | **0.8106** `[0.735, 0.879]` | **0.6939** (`15` FN) | **0.8500** (`6` FP) | **0.8958** | `20,784.5` |
| **E2: Zero-Shot ClimateBERT** | `val` (`n=118`) | **0.6007** `[0.508, 0.687]` | **1.0000** (`0` FN) | **0.5213** (`45` FP) | **0.8108** | `11.98` |
| **E1: TF-IDF + LogReg** | `external_climatebert_test` (`n=400`) | **0.5057** `[0.455, 0.553]` | 0.3937 | 0.9921 | 0.9482 | `20,784.5` |
| **E2: Zero-Shot ClimateBERT** | `external_climatebert_test` (`n=400`) | **0.9572** `[0.931, 0.979]` | 0.9812 | 0.9843 | 0.9982 | `6.46` |

- **Key Scientific Takeaways Already Established:**
  1. **E1 (TF-IDF)** misses `30.6%` of climate disclosures (`recall=0.6939`) and tries to memorize train company tokens (`woodside`, `narrabri`, `rwe`) — empirically validating our company-based split!
  2. **E2 (Zero-Shot ClimateBERT)** achieves `0.9572` F1 on its own external human test set (confirming zero pipeline bugs) but collapses to `0.6007` F1 (`45/69` false positives!) on full corporate ESG reports due to its ~80% positive prior / broad-ESG drift — proving why domain-specific fine-tuning for Stage 1 is essential.

---

## 3. Exact Next Steps (Session 3: Phase 8 -> Phase 13)

### Phase 8 — Kaggle GPU T4 x2 Training & Mini-DAPT Setup (CODE READY; HUMAN GATE PENDING)

The Phase 8 repository deliverables are implemented: `export_dapt_corpus.py` exports only train-company `body` paragraphs and enforces the expected `3,292` paragraph / `195,648` word counts; both trainers are FP32, dynamically padded, device-agnostic, checkpointed each epoch, and resumable. `train_transformer.py` loads only the train/validation IDs, selects checkpoints by validation Macro F1, and never evaluates the sacred test split. The Kaggle notebook is a thin runner pinned to an explicit commit SHA. Unit tests cover leakage guards, dynamic padding/CPU training, and checkpoint-state restoration.

**Remaining human setup before Phase 9:** run the corpus exporter after making the private local Phase 3/5 files available; upload the resulting parquet plus `labels.csv` and `splits.json` as a private Kaggle Dataset; configure GPU T4 x2, Internet, and the `HF_TOKEN` secret; set the verified commit SHA in the notebook; then run the notebook smoke test and inspect its output. No GPU training results exist yet.
1. **Export Train-Only Unlabeled DAPT Corpus (Leakage-Free!):**
   - Helper script or step exporting strictly the **`3,292` `body` paragraphs (`195,648` words)** from the **8 Train companies** (`data/processed/train_unlabeled_dapt.parquet`, gitignored) — physically excluding Val & Test companies so unsupervised MLM has zero data leakage.
2. **Configs:**
   - Add **`configs/dapt_distilroberta.yaml`**:
     - MLM Mini-DAPT settings (`base_model: distilroberta-base`, `mlm_probability: 0.15`, `max_length: 512`, `epochs: 5–10`, `lr: 5e-5`, `batch_size: 8`, `grad_accum: 4`, `fp16: false`, 90/10 train-internal MLM validation split for perplexity logging).
     - Fine-tuning settings for **E5a** (`distilroberta-base`, no DAPT control) & **E5b** (`distilroberta-base` initialized from our Mini-DAPT checkpoint).
3. **Training Modules (Device-Agnostic `cuda`/`cpu`, FP32 Default, Dynamic Padding, Epoch Checkpoints + `--resume_from_checkpoint`):**
   - **`src/climatescope/training/train_dapt_mlm.py`**: Runs MLM Mini-DAPT on `distilroberta-base`, logs initial vs final MLM perplexity (`reports/runs/E5_dapt_mlm/seed_42/mlm_metrics.json`), and saves adapted model/tokenizer to `artifacts/E5_dapt_mlm/seed_42/best_model/`.
   - **`src/climatescope/training/train_transformer.py`**: Unified classifier trainer for **E3** (`ClimateBERT-F`), **E4** (`DeBERTa-v3-base`), **E5a** (`distilroberta-base` control), **E5b** (`distilroberta-base` + Own Mini-DAPT), and optional **E6** (`ModernBERT-base`). Early stopping on `val` Macro F1, saves best checkpoint + trainer state every epoch, evaluates on `val` (plus optional `--eval-external` on `climatebert/climate_detection` test — NEVER touches sacred test split during training!), logs `reports/runs/<experiment>/<seed>/val_metrics.json` + upserts `reports/benchmark_results.csv`.
4. **Kaggle Execution Helpers & Thin Notebook:**
   - **`scripts/check_gpu.py`**: prints `torch.cuda.is_available()`, GPU count/names, VRAM, `torch.__version__`, `transformers.__version__`.
   - **`scripts/smoke_test.sh`**: runs a fast 20–30 sample smoke test of both `train_dapt_mlm.py` (1 short step) and `train_transformer.py` (1 short epoch/step) — must pass before full training!
   - **`scripts/run_experiments.sh`**: orchestrates Mini-DAPT + parallel single-GPU (`CUDA_VISIBLE_DEVICES=0` & `=1`) training runs cleanly (no DDP).
   - **`notebooks/kaggle_runner.ipynb`**: thin runner ONLY (no training logic): `git clone` + pinned commit checkout, `pip install -e .`, link private Kaggle Dataset (`/kaggle/input/climatescope-data/{labels.csv,splits.json,train_unlabeled_dapt.parquet}`), run `check_gpu.py`, run `smoke_test.sh`, run `run_experiments.sh`, zip/persist `reports/runs/` and best model checkpoints in `/kaggle/working/`.
5. **Unit Tests:** `tests/test_training.py` (tiny CPU smoke test / collator / checkpoint resume / DAPT zero-Val/Test-leakage check).
6. **Human One-Time Kaggle Gate (Stop & Guide User):**
   - Phone-verified Kaggle account -> create Private Kaggle Dataset containing `labels.csv`, `splits.json`, `train_unlabeled_dapt.parquet` -> Kaggle Notebook with `Accelerator = GPU T4 x2`, `Internet = On`, `HF_TOKEN` secret -> run `kaggle_runner.ipynb`!

### Phase 9 — Mini-DAPT & Fine-Tuning Runs on Kaggle T4 x2
- Order of execution:
  1. `smoke_test.sh` (verify GPU, VRAM, runtime).
  2. **Mini-DAPT (`train_dapt_mlm.py`)** on `distilroberta-base` (`3,292` train-only paragraphs) -> verify MLM perplexity drop.
  3. Single-seed (`seed=42`) runs of **E3** (`ClimateBERT-F`), **E4** (`DeBERTa-v3-base`), **E5a** (`distilroberta-base` no-DAPT), **E5b** (`distilroberta-base` + Own Mini-DAPT) — running 2 models in parallel across `CUDA_VISIBLE_DEVICES=0` and `=1`.
  4. Validation LR sweep (`1e-5, 2e-5, 3e-5`) on top architecture(s).
  5. **3 seeds (`42, 123, 2025`)** for the best model(s) (`mean +/- std`) + optional `max_length=256 vs 512` ablation.
- Export `reports/runs/<experiment>/<seed>/val_metrics.json` back to git (never commit checkpoints!).

### Phase 10 — Final Single-Shot Test Evaluation & Error Analysis
- `evaluation/benchmark.py`: evaluate **E1, E2, E3, E4, E5a, E5b** **ONCE** on our sacred 180-paragraph unbiased test set (`Shell plc` + `Sims Limited`) + external human `climatebert/climate_detection` test (`n=400`) -> `reports/benchmark_results.csv` with Macro F1, positive Recall, Precision, Accuracy, PR-AUC, Confusion Matrix, **bootstrap 95% CI**, and per-company/per-sector breakdown.
- `evaluation/latency.py`: CPU & GPU latency and throughput (`paragraphs/sec`).
- `evaluation/error_analysis.py` + `notebooks/03_error_analysis.ipynb`: categorize misclassifications.
- `reports/evaluation_report.md`: every number generated programmatically from CSVs/JSONs.

### Phases 11–13 — Productization, Packaging & Stage 2 Hybrid LLM Pipeline
- **Phase 11:** Stage 1 CLI inference (`python -m climatescope.inference.predict --pdf <path> --model <path> --out output/`) -> `climate_analysis.json`, `climate_paragraphs.csv`, optional FastAPI.
- **Phase 12:** CPU `Dockerfile`, full `pytest` suite, portfolio-grade `README.md`, `docs/data_card.md`, `docs/model_card.md`, final human public-release gate.
- **Phase 13:** Stage 2 LLM API pipeline (Groq / OpenAI-compatible) running strictly on Stage 1 climate-positive paragraphs **plus** selectively extracted Markdown tables (`find_tables()`/`pdfplumber`) from those climate-positive pages only -> Pydantic-validated structured climate JSON, source-paragraph evidence verification, evidence-grounded Executive Summary, measured token-reduction statistics, and 20–30 item manual accuracy audit.

---

## 4. Suggested Prompt to Start Session 3

```text
Bu repo ClimateScope projesi. Önce HANDOFF.md, AGENTS.md ve PROJECT_GOALS.md dosyalarını oku.
Faz 0–7 tamamlandı (43/43 pytest geçiyor; 750 paragraflık dual-LLM consensus etiketleri, leakage-free 8/2/2 splits.json ve E1/E2 CPU baseline'ları hazır).
Şimdi Faz 8 (Kaggle GPU T4 x2 kurulumu: train-only 3,292 paragraflık distilroberta-base Mini-DAPT MLM scripti train_dapt_mlm.py, train_transformer.py, configs/dapt_distilroberta.yaml, scripts/check_gpu.py, smoke_test.sh, run_experiments.sh, ince notebooks/kaggle_runner.ipynb ve testleri) ile devam edelim.
```
