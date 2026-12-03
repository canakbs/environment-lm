# ClimateScope — Session Handoff & Continuation Guide

> **Purpose:** Complete context transfer from Sessions 1–2 (Phases 0–7 complete + Phase 8 code & local export complete on `main`, `48/48` tests passing) to **Session 3 (Kaggle Private Dataset setup, Kaggle T4 x2 smoke test, and Phase 9 Mini-DAPT + Fine-Tuning runs)**. Read this file together with `AGENTS.md` and `PROJECT_GOALS.md` before taking action.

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

## 2. Work Completed in Sessions 1–2 (Phases 0–8 Code — All Verified on `main`, `48/48` Tests Passing)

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

### Phase 8 — Kaggle T4 x2 Training & Mini-DAPT Infrastructure (`Code & Local Export Done`, Commit `b67edec` merged to `main`)
- Implemented and verified (`48/48` pytest passing; `+5` new tests in `tests/test_training.py`):
  - `src/climatescope/training/export_dapt_corpus.py`: already executed locally -> generated **`data/processed/train_unlabeled_dapt.parquet`** (gitignored, strictly `3,292` `body` paragraphs / `195,648` words across the 8 Train companies only; Val/Test leakage hard-rejected).
  - `src/climatescope/training/train_dapt_mlm.py`: FP32 Masked Language Modeling (MLM) Mini-DAPT on `distilroberta-base`, dynamic padding, epoch checkpoints + `--resume_from_checkpoint`, train/eval perplexity logging.
  - `src/climatescope/training/train_transformer.py` & `_transformer_utils.py`: device-agnostic (`cuda`/`cpu`) FP32 classifier fine-tuning for `E3`, `E4`, `E5a`, `E5b`, dynamic padding, batch `8 x grad_accum 4`, early stopping on val Macro F1, epoch resume, strict sacred test exclusion, standardized `reports/runs/<experiment>/<seed>/val_metrics.json` output, and `benchmark_results.csv` upsert.
  - `configs/dapt_distilroberta.yaml`, `scripts/check_gpu.py`, `scripts/smoke_test.sh`, `scripts/run_experiments.sh` (`dapt | models | all`, parallel single-GPU `CUDA_VISIBLE_DEVICES=0/1`), thin `notebooks/kaggle_runner.ipynb` (pinned commit SHA, copies private dataset from `/kaggle/input/climatescope-data`, archives `reports/runs/` + `artifacts/**/best_model` to `/kaggle/working/climatescope_phase8_outputs.zip`).
- **All 3 private files are already generated locally and ready for Kaggle Private Dataset upload:**
  1. `data/annotations/labels.csv` (`750` rows)
  2. `data/splits/splits.json` (`8/2/2` split)
  3. `data/processed/train_unlabeled_dapt.parquet` (`3,292` train-only `body` paragraphs)

---

## 3. Exact Next Steps (Session 3: Kaggle Setup -> Phase 9 -> Phase 13)

### Immediate First Action in Session 3 — Complete Phase 8 Kaggle Human Gate
1. **Guide the user step-by-step through the one-time Kaggle setup:**
   - Create a **Private Kaggle Dataset** named `climatescope-data` containing the 3 local files above (`labels.csv`, `splits.json`, `train_unlabeled_dapt.parquet`).
   - Create/import `notebooks/kaggle_runner.ipynb` on Kaggle with:
     - `Accelerator = GPU T4 x2`
     - `Internet = On`
     - Kaggle Secret: `HF_TOKEN` (optional `WANDB_API_KEY`)
     - Environment variable: `CLIMATESCOPE_COMMIT=<latest pushed main SHA>` (or edit `COMMIT_SHA` directly in Cell 1).
   - *(Note to check during Kaggle run: if `microsoft/deberta-v3-base` requires `sentencepiece` or `protobuf` on Kaggle, add them cleanly; and verify `pip install -e .[ml,data]` does not downgrade/break Kaggle's CUDA PyTorch — if needed switch to `pip install -e . --no-deps` + missing packages only.)*
2. **Run `scripts/check_gpu.py` & `scripts/smoke_test.sh` on Kaggle T4 x2** and verify 1-step MLM + classifier smoke tests pass before launching full training.

### Phase 9 — Mini-DAPT & Fine-Tuning Runs on Kaggle T4 x2
- Order of execution:
  1. **Mini-DAPT (`bash scripts/run_experiments.sh dapt`)** on `distilroberta-base` (`3,292` train-only paragraphs, 8 epochs) -> verify MLM perplexity drop and save `artifacts/E5_dapt_mlm/seed_42/best_model`.
  2. **Single-seed (`seed=42`) matrix (`bash scripts/run_experiments.sh models`)**: runs `E3` (`ClimateBERT-F`) + `E4` (`DeBERTa-v3-base`) in parallel across `CUDA_VISIBLE_DEVICES=0/1`, then `E5a` (`distilroberta-base` no-DAPT) + `E5b` (`distilroberta-base` + Own Mini-DAPT) in parallel.
  3. **Validation LR sweep (`1e-5, 2e-5, 3e-5`)** on top model(s).
  4. **3 seeds (`42, 123, 2025`)** for the best model(s) (`mean +/- std`) + optional `max_length=256 vs 512` ablation.
  5. Download `climatescope_phase8_outputs.zip` from `/kaggle/working/`, unpack `reports/runs/` into the local repo (commit ONLY metrics/logs + updated `reports/benchmark_results.csv`; keep `artifacts/**/best_model` strictly gitignored locally for Phase 10 evaluation!).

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

## 4. Session 3 Actual Status and Continuation Plan

The Kaggle human gate and the first Phase 9 single-seed matrix have now been executed.

### Kaggle setup and smoke verification

- Private Kaggle dataset `climatescope-data` was attached with the required data files plus a source snapshot because the GitHub repository is private and cannot be cloned anonymously from Kaggle.
- Kaggle was configured with GPU T4 x2 and Internet enabled.
- The notebook used the pinned source commit `19ea7530a1b9a6db8b7db539d6d8fae44705e6b7`.
- The uploaded source directory was discovered under `/kaggle/input`; the runner copied it into `/kaggle/working/environment-lm`. Shell scripts were normalized from CRLF to LF before Bash execution.
- The CUDA smoke test passed.

### Phase 9 executed results (seed 42, validation only)

| Experiment | Result | Macro F1 | Positive Recall | Positive Precision |
|---|---|---:|---:|---:|
| E3 ClimateBERT-F | completed | `0.8137` | `0.7347` | `0.8182` |
| E4 DeBERTa-v3-base | failed on Kaggle T4 | — | — | — |
| E5a DistilRoBERTa, no DAPT | completed | `0.8708` | `0.8980` | `0.8148` |
| E5b DistilRoBERTa + own Mini-DAPT | completed | `0.8969` | `0.9388` | `0.8364` |

Mini-DAPT completed on the train-only corpus. Validation perplexity decreased from `9.3839` to `5.2692` over 8 epochs. E5a and E5b were resumed after Kaggle working-disk exhaustion and then completed successfully. No test paragraph was accessed.

E4 was attempted in the matrix and again as a single-GPU run. Both attempts stopped at epoch 1 with `RuntimeError: Non-finite classifier loss`. The model-loading `UNEXPECTED`/`MISSING` head report was expected and was not the failure cause. No E4 benchmark result is claimed.

### What remains before Phase 10

Phase 9 code & Kaggle runner upgrades are now complete (`53/53` pytest passing):
- **Root-cause fix for E4 (`microsoft/deberta-v3-base`):** `ensure_fp32_model()` explicitly casts loaded models/configs to `torch.float32`, preventing silent FP16 Hub loading under `transformers 5.x` that caused batch-1 non-finite loss on T4.
- **Permanent fix for Kaggle 20 GB working-disk exhaustion:** Rolling epoch-checkpoint pruning (`keep_last_checkpoint: true`) + automatic post-run checkpoint cleanup (`cleanup_checkpoints_on_finish: true`) in both `train_dapt_mlm.py` and `train_transformer.py`.
- **Reproducible sweep/multi-seed/ablation CLI & aggregation:** Added `--learning-rate`, `--max-length`, `--init-model-path`, `--run-tag`, `--skip-if-exists`, `--no-benchmark-update`, val bootstrap 95% CI, val threshold analysis, `CLIMATESCOPE_COMMIT`/`COMMIT_SHA.txt` fallback, `summarize_phase9.py` (`reports/diagnostics/phase9_sweep_summary.{json,md}`), `scripts/run_experiments.sh` stages (`dapt | models | e4 | lr_sweep | multiseed | ablation | summarize`), `scripts/build_kaggle_bundle.py`, and sequential restartable `notebooks/kaggle_runner.ipynb`.

**Phase 9 COMPLETE (2026-11-30, commit `365d610`, zero test access):**
- Full LR sweep (`1e-5`, `2e-5`, `3e-5`), 3-seed confirmation (`42`, `123`, `2025`), and `max_length` ablation (`256` vs `512`) completed on Kaggle T4 x2; metrics unpacked to `reports/runs/`, `reports/benchmark_results.csv`, and `reports/diagnostics/phase9_sweep_summary.{json,md}`.
- **3-Seed Validation Leaderboard (`n=118`, `mean ± std`):**
  1. **`E3` (`ClimateBERT-F`, `lr=3e-5`, `max_len=256`):** **`Macro F1 = 0.9287 ± 0.0048`**, **`Recall = 1.0000 ± 0.0000`**, `Precision = 0.8547 ± 0.0085`, `PR-AUC = 0.9589 ± 0.0092`
  2. **`E3` (`ClimateBERT-F`, `lr=3e-5`, `max_len=512`):** **`Macro F1 = 0.9230 ± 0.0085`**, **`Recall = 0.9932 ± 0.0118`**, `Precision = 0.8491 ± 0.0161`, `PR-AUC = 0.9540 ± 0.0038`
  3. **`E5a` (`distilroberta-base` No-DAPT, `lr=3e-5`, `max_len=512`):** `Macro F1 = 0.9045 ± 0.0010`, `Recall = 0.9116 ± 0.0425`, `PR-AUC = 0.9562 ± 0.0035`
  4. **`E5b` (`distilroberta-base` + Own Mini-DAPT, `lr=3e-5`, `max_len=512`):** `Macro F1 = 0.9020 ± 0.0101`, `Recall = 0.9184 ± 0.0204`, **`PR-AUC = 0.9611 ± 0.0081`**
  5. **`E4` (`DeBERTa-v3-base`, `lr=2e-5`, `max_len=512`):** `Macro F1 = 0.8811 ± 0.0051`, `Recall = 0.8708 ± 0.0118`, `PR-AUC = 0.8735 ± 0.0659`
- **Phase 10 COMPLETE (2026-12-02, single-shot sacred test evaluated ONCE, `57/57` pytest passing):**
  - **Sacred Test Leaderboard (`Shell plc` + `Sims Limited`, `n=180` unbiased random, fixed threshold `0.50`):**
    1. **`E3` (`ClimateBERT-F`, `lr=3e-5`, `max_len=256`, 3 seeds):** **`Macro F1 = 0.9275 ± 0.0045`**, `Recall = 0.8682 ± 0.0134`, `Precision = 0.9107 ± 0.0124`, **`PR-AUC = 0.9633 ± 0.0014`**, **`77.6 ± 0.4%` Stage 1 word reduction** (`237.19 para/s` on T4 GPU / `12.72 para/s` on local CPU).
    2. **`E3` (`ClimateBERT-F`, `lr=3e-5`, `max_len=512`, seed 42):** `Macro F1 = 0.9236 [0.8711, 0.9643]`, `PR-AUC = 0.9599` (confirms `max_len=256` wins on both val and test).
    3. **`E5b` (`distilroberta-base` + Own Mini-DAPT, `lr=3e-5`, seed 42):** `Macro F1 = 0.9018 [0.8441, 0.9509]`, `PR-AUC = 0.9520` (beats No-DAPT `E5a`).
    4. **`E5a` (`distilroberta-base` No-DAPT, `lr=3e-5`, seed 42):** `Macro F1 = 0.8946 [0.8333, 0.9461]`, `PR-AUC = 0.9471`.
    5. **`E4` (`DeBERTa-v3-base`, `lr=2e-5`, seed 42):** `Macro F1 = 0.8704 [0.8074, 0.9214]`, `PR-AUC = 0.9040` (`88.41 para/s` on T4 GPU).
    6. **`E1` (`TF-IDF + LogReg`, seed 42):** `Macro F1 = 0.8438`, `Recall = 0.6279` (`16` FN), `23,297 para/s` CPU.
    7. **`E2` (`Zero-Shot ClimateBERT`, seed 42):** `Macro F1 = 0.6242`, `Precision = 0.3945` (`66` FP).
  - **Error Analysis (`10/180` = `5.56%` on winning `E3@256 seed_42`):** `6` FNs (all Shell implicit clean-energy/transition mentions without explicit GHG terms; `0` truncation errors) and `4` FPs (`2` US/IL EPA metal shredder local emissions controls + `2` circular-economy plastic/ASR recycling).
  - **Local Winning Checkpoint Ready (gitignored):** `artifacts/E3_climatebert_f/lr_3e-5_maxlen_256/seed_42/best_model/` (`317.4 MB`).
  - **Programmatic Report:** `reports/evaluation_report.md` (zero hard-coded numbers, GPU + CPU latency + sacred test + external human test + error analysis).
- **Next Phases (Updated for HF Spaces Demo):**
  - **Phase 11 (Done):** Reusable Stage 1 inference engine & CLI (`src/climatescope/inference/predict.py`, supporting local checkpoint dir or HF Model Hub ID) -> `climate_analysis.json`, `climate_paragraphs.csv`, and positive page numbers for Stage 2.
  - **Phase 12 (Done — `67/67` pytest passing):** Stage 2 Hybrid LLM API layer (`configs/extraction.yaml`, `extraction/table_extractor.py` on climate-positive pages only + `extraction/structured_extraction.py` via Groq OpenAI-compatible `openai/gpt-oss-120b`, Pydantic validation, deterministic evidence verification, executive summary, token-reduction stats, CLI + reusable Python API). Verified live on unseen `ASX_SGM_2023.pdf`: `79.73%` net hybrid word reduction (`13/32` pages scanned, `2/20` climate tables kept), `27/28` (`96.43%`) claims fully verified, `36/36` (`100%`) exact ID+page citations, `0` fabricated numbers; 28-item manual audit committed in `reports/diagnostics/phase12_stage2_audit.md` & `phase12_stage2_summary.json`.
  - **Phase 13 (Done — Live on Hugging Face Hub & ZeroGPU Spaces, `70/70` pytest passing):** Published winning `E3@256` checkpoint to [`canakbs0/climatescope-climatebert-f-256`](https://huggingface.co/canakbs0/climatescope-climatebert-f-256) and deployed live ZeroGPU Gradio Space at [`https://huggingface.co/spaces/canakbs0/climatescope`](https://huggingface.co/spaces/canakbs0/climatescope) (`hf_space/`, `sdk=gradio 6.33.0`, `zero-a10g`, `GROQ_API_KEY` secret, `CLIMATESCOPE_MODEL_ID` variable, MCP server enabled). Live end-to-end smoke verification confirmed `0.3–0.6s` ZeroGPU Stage 1 inference and `19/19` (`100%`) verified Stage 2 claims (`21/21` exact citations) across all 6 sections. Local Streamlit `app.py`, CPU `Dockerfile`, `README.md`, `docs/data_card.md`, and `docs/model_card.md` are all in sync on `main`.

## 5. Suggested Prompt to Start Session 3

```text
Bu repo ClimateScope projesi. Önce HANDOFF.md, AGENTS.md ve PROJECT_GOALS.md dosyalarını oku.
Faz 0–7 tamamlandı ve Faz 8'in tüm eğitim/Mini-DAPT kodları + train_unlabeled_dapt.parquet (3,292 train-only paragraf) main dalında hazır (48/48 pytest geçiyor), ancak henüz Kaggle'a geçmedik.
Şimdi adım adım Kaggle Private Dataset (`labels.csv`, `splits.json`, `train_unlabeled_dapt.parquet`) kurulumu, Kaggle Notebook (GPU T4 x2 + HF_TOKEN + pinned commit) smoke testi ve Faz 9 (distilroberta-base Mini-DAPT + E3/E4/E5a/E5b fine-tuning) koşuları ile devam edelim.
```
