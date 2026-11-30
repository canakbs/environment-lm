# ClimateScope — Project Goals & Living Roadmap

> Living document tracking the scientific goals, end-to-end architecture, scope boundaries, and phase-by-phase progress of **ClimateScope**. Updated as phases complete or decisions evolve.

---

## 1. Mission & Problem Statement

Corporate sustainability, ESG, and responsibility reports routinely span **80–250+ pages**, covering governance, workforce safety, community programs, financial summaries, general environmental topics, and climate disclosures. In practice, only a fraction (~10–25%) of paragraphs directly address **climate change** (GHG emissions, Scope 1/2/3 inventories, net-zero transition plans, physical/transition climate risks, climate adaptation and mitigation).

**ClimateScope** solves this with a reproducible, **two-stage coarse-to-fine NLP pipeline**:

```mermaid
flowchart LR
    A["Corporate ESG PDF (80-250 pages)"] --> B["Multi-Column Extraction & Cleaning"]
    B --> C["Traceable Paragraphs (page + paragraph_id)"]
    C --> D["Stage 1: Fine-Tuned Classifier (High-Recall Climate Gatekeeper)"]
    D -->|Not Climate-Related (0)| E["Filtered Out (~75-85% token reduction)"]
    D -->|Climate-Related (1)| F["Climate Paragraphs + Positive Page IDs"]
    F --> T["Selective Table Extractor (Markdown tables on climate pages only)"]
    F --> G["Stage 2: LLM API Synthesizer & Extractor"]
    T --> G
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
- **Data Engineering:** Diagnostic-driven PDF extraction, multi-column reading order, header/footer removal, deduplication, and traceable paragraph datasets across **12 distinct companies**.
- **Rigorous Annotation (LLM Knowledge Distillation + Dual-LLM Cross-Family Consensus):** Clear English annotation guidelines (`docs/annotation_guideline.md`) distinguishing **climate-related (1)** from **non-climate / general environmental (0)**; Train (`8` companies, `452` paragraphs) labeled via Groq `openai/gpt-oss-120b`; Validation (`Phillips 66`, `Triple Flag Precious Metals`: `118`) and Test (`Shell plc`, `Sims Limited`: `180` unbiased random) cross-labeled independently by **two distinct model families** (`openai/gpt-oss-120b` + `qwen/qwen3.8-27b`, **Cohen's $\kappa = 0.9057$**, `286/298` unanimous, `12` guideline-adjudicated in `configs/val_test_adjudications.json`). Complemented by external evaluation on the 100% human-labeled public `climatebert/climate_detection` test benchmark in Phases 7 & 10 to prevent circularity.
- **Leakage-Free Experimental Design:** Strict **company-based split** (target: 8 train / 2 validation / 2 test companies), ensuring zero text or company leakage into validation/test.
- **Model Benchmarking & Controlled DAPT Study:** Comparing TF-IDF + Logistic Regression (`E1`), zero-shot ClimateBERT detector (`E2`), fine-tuned ClimateBERT-F (`E3`, 48h public DAPT), fine-tuned DeBERTa-v3-base (`E4`, 184M RTD backbone), and a controlled 82M `distilroberta-base` ablation comparing **no-DAPT (`E5a`)** vs **Own Mini-DAPT MLM (`E5b`)** trained strictly on the `3,292` unlabeled `body` paragraphs (`195,648` words) from our 8 training companies (zero Val/Test leakage), plus bootstrap 95% confidence intervals, multi-seed variance, ablation (256 vs 512 tokens), external 100% human-labeled evaluation (`climatebert/climate_detection`), and manual error analysis.
- **End-to-End Product Value (Option 2 Hybrid):** CLI inference pipeline (`PDF -> climate paragraphs`) extended with a Stage 2 LLM API layer consuming Stage 1 climate-positive paragraphs **plus** selectively extracted Markdown tables (`find_tables()`/`pdfplumber`) from those climate-positive pages, producing **structured climate target JSON**, an **evidence-grounded executive summary**, and measured **token reduction** statistics.

### Out of Scope
- Web frontend / UI dashboard
- OCR for scanned/outlined-text PDFs (flagged and excluded/replaced during diagnostics)
- Table extraction inside Stage 1 classifier training/evaluation (narrative paragraphs only; selective table extraction is reserved strictly for Stage 2 LLM context)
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
| **1** | Report Registration | `register_reports.py`, verified `data/metadata/reports.csv` (12 companies, SHA-256 hashes, pages, URLs) | Done |
| **2** | PDF Diagnostics | `diagnostics.py`, `reports/diagnostics/pdf_diagnostics.csv`, flagging low-text/outlined PDFs | Done |
| **3** | Extraction & Segmentation | `pdf_extractor.py`, `paragraph_splitter.py`, `cleaner.py`, `paragraphs.parquet`, exact & near-dedup, spot-check report | Done |
| **4** | Annotation Preparation | `docs/annotation_guideline.md`, `sampler.py`, blind `labeler_cli.py` | Done |
| **5** | Annotation & Dual-LLM QA | `750` labeled paragraphs (`452` GPT-OSS-120B Train + `298` Dual-LLM Consensus Val/Test: `gpt-oss-120b` & `qwen3.8-27b`, $\kappa = 0.9057$, `12` adjudicated), `build_labels.py`, `agreement.py`, diagnostics | Done |
| **6** | Company-Based Split | `splits.py`, committed `data/splits/splits.json` (8 train / 2 val / 2 test; `0` company/exact/near-dup leakage, max Jaccard `0.0851`), `tests/test_splits.py` | Done |
| **7** | CPU Baselines | `metrics.py` + `tests/test_metrics.py`, E1 (`TF-IDF + LogReg`, val `macro_f1=0.8106`, `R=0.6939`), E2 (`Zero-Shot ClimateBERT`, val `macro_f1=0.6007`, `R=1.0000`, `P=0.5213`; external human `macro_f1=0.9572`), `benchmark_results.csv` | Done |
| **8** | Kaggle GPU & Mini-DAPT Setup | `export_dapt_corpus.py` (`train_unlabeled_dapt.parquet` exported: `3,292` train-only body paragraphs), `train_dapt_mlm.py`, `train_transformer.py`, `configs/dapt_distilroberta.yaml`, `scripts/{check_gpu.py,smoke_test.sh,run_experiments.sh}`, thin `notebooks/kaggle_runner.ipynb`, `tests/test_training.py` (`48/48` passing); Kaggle Private Dataset + GPU smoke run | Complete: private dataset attached, T4 x2 configured, pinned checkout verified, CUDA smoke test passed |
| **9** | Mini-DAPT & Fine-Tuning (Kaggle T4 x2) | FP32 default, dynamic padding, batch 8 x accum 4, sequential/restartable runner; **E3** (`ClimateBERT-F`), **E4** (`DeBERTa-v3-base`), **E5a** (`distilroberta-base` no-DAPT), **E5b** (`distilroberta-base` + Own Mini-DAPT); LR sweep (`1e-5/2e-5/3e-5`), 3 seeds (`42/123/2025`), `max_length` 256 vs 512 | **Done** — E3 (`ClimateBERT-F` @ `3e-5`) leads val (`0.9230 ± 0.0085` @512, `0.9287 ± 0.0048` / `R=1.0000` @256) > E5a (`0.9045 ± 0.0010`) ≈ E5b (`0.9020 ± 0.0101`, `PR-AUC=0.9611`) > E4 (`0.8811 ± 0.0051`); sacred test untouched |
| **10** | Evaluation & Error Analysis | Single-run test benchmark, bootstrap 95% CI, latency/throughput, ablation (256 vs 512), manual error analysis | Pending |
| **11** | Stage 1 Inference CLI | `python -m climatescope.inference.predict` outputting `climate_analysis.json` & `climate_paragraphs.csv` | Pending |
| **12** | Packaging & Documentation | `Dockerfile` (CPU inference; Kaggle CUDA training note in README), full `pytest` suite, `README.md`, `data_card.md`, `model_card.md`, `evaluation_report.md` | Pending |
| **13** | Stage 2 LLM Extraction & Summary | Structured climate JSON (Pydantic + evidence verification), selective Markdown table context from Stage-1 climate pages, evidence-grounded executive summary, token reduction report, 20–30 item manual eval | Pending |

---

## 5. Change Log

- **2026-11-30 (Phase 9 Complete — LR Sweep, 3-Seed Confirmation & 256 vs 512 Ablation):** Executed the full Phase 9 validation matrix on Kaggle T4 x2 (commit `365d610`, FP32, 8 epochs, `min_epochs=5`, `patience=3`, zero test access). All 4 model families (`E3`, `E4`, `E5a`, `E5b`) completed LR sweep (`1e-5`, `2e-5`, `3e-5`) and 3-seed confirmation (`42`, `123`, `2025`): **E3 (`ClimateBERT-F`, 82M, 48h public DAPT, `lr=3e-5`)** won validation decisively with **`Macro F1 = 0.9230 ± 0.0085`**, **`Recall = 0.9932 ± 0.0118`**, `Precision = 0.8491 ± 0.0161` at `max_length=512` — and **`Macro F1 = 0.9287 ± 0.0048`**, **`Recall = 1.0000 ± 0.0000`**, `PR-AUC = 0.9589 ± 0.0092` in the `max_length=256` ablation — outperforming **E5a (`distilroberta-base` No-DAPT, `lr=3e-5`: `0.9045 ± 0.0010`)**, **E5b (`distilroberta-base` + Own Mini-DAPT, `lr=3e-5`: `0.9020 ± 0.0101`, highest `PR-AUC = 0.9611 ± 0.0081`, 2x tighter Recall variance)**, and **E4 (`DeBERTa-v3-base`, 184M, `lr=2e-5`: `0.8811 ± 0.0051`)**. Metrics unpacked into `reports/runs/`, `reports/benchmark_results.csv`, and `reports/diagnostics/phase9_sweep_summary.{json,md}`. Ready for Phase 10 final single-shot test evaluation.
- **2026-11-30 (Phase 9 Sweep, Multi-Seed, Disk-Safe & E4 FP32 Fix Ready):** Upgraded `train_transformer.py`, `train_dapt_mlm.py`, `_transformer_utils.py`, `configs/dapt_distilroberta.yaml`, `scripts/run_experiments.sh`, and `notebooks/kaggle_runner.ipynb` for the remaining Phase 9 Kaggle runs (`53/53` pytest passing): (1) explicit FP32 `.float()` weight casting (`ensure_fp32_model`) to fix `microsoft/deberta-v3-base` silent FP16 loading under `transformers 5.x`, (2) rolling epoch-checkpoint pruning + post-run checkpoint cleanup (`keep_last_checkpoint`, `cleanup_checkpoints_on_finish`) to prevent Kaggle 20 GB disk exhaustion, (3) `--learning-rate`, `--max-length`, `--run-tag`, `--init-model-path`, `--skip-if-exists`, `--no-benchmark-update`, val bootstrap 95% CI, val threshold analysis, and `CLIMATESCOPE_COMMIT`/`COMMIT_SHA.txt` git hash tracking, (4) `summarize_phase9.py` (`reports/diagnostics/phase9_sweep_summary.{json,md}`), and (5) `scripts/build_kaggle_bundle.py` for secret-free Kaggle Dataset upload packaging. Ready for Kaggle LR sweep (`1e-5`, `2e-5`, `3e-5`), E4 FP32 verification, 3-seed confirmation (`42`, `123`, `2025`), and `max_length=256` vs `512` ablation.
- **2026-11-30 (Kaggle Phase 8 gate and Phase 9 single-seed results):** Completed the private Kaggle dataset setup with a source snapshot for the private GitHub repository, configured GPU T4 x2 and Internet, and verified the pinned checkout at `19ea7530a1b9a6db8b7db539d6d8fae44705e6b7`. CUDA smoke tests passed. Mini-DAPT on the `3,292` train-only paragraphs completed for 8 epochs; validation perplexity decreased from `9.3839` to `5.2692`. Seed-42 validation runs completed for E3 (`macro_f1=0.8137`, `recall=0.7347`, `precision=0.8182`), E5a (`macro_f1=0.8708`, `recall=0.8980`, `precision=0.8148`), and E5b (`macro_f1=0.8969`, `recall=0.9388`, `precision=0.8364`). E4 was attempted in parallel and independently on one GPU but stopped at epoch 1 with a non-finite classifier loss; no E4 result is claimed. E5a/E5b completed after resuming from checkpoints following Kaggle working-disk exhaustion. Metrics/logs were exported locally; checkpoints remain untracked. Sacred test data remains untouched. Remaining Phase 9 work: LR sweep (`1e-5`, `2e-5`, `3e-5`) and three-seed confirmation (`42`, `123`, `2025`) for the selected top model(s).

- **2026-11-30 (Phase 8 — Training Code Ready; Kaggle Gate Pending):** Added a strict exporter for the `3,292` train-company `body` paragraphs (`195,648` words), with exact-count/word-count guards and validation/test-company leakage checks; added FP32 Mini-DAPT MLM and train/validation-only Transformer fine-tuning modules with dynamic padding, epoch checkpoints, resume support, early stopping, validation metrics, and optional external ClimateBERT test evaluation; added the shared config, GPU/smoke/matrix scripts, thin pinned-commit Kaggle runner, and focused training tests. The private Kaggle dataset/Secrets setup and GPU smoke test remain a human gate; no Kaggle training results have been produced.
- **2026-11-30 (Phase 8 Plan — Own Mini-DAPT Added):** Locked in controlled 82M `distilroberta-base` Domain-Adaptive Pretraining (Mini-DAPT via Masked Language Modeling strictly on the `3,292` unlabeled `body` paragraphs / `195,648` words from our 8 training companies — zero Val/Test leakage) as **E5b**, paired with a **no-DAPT `distilroberta-base` control (`E5a`)** for a clean apples-to-apples ablation against 48h public DAPT **`ClimateBERT-F` (`E3`)**, direct fine-tuned **`DeBERTa-v3-base` (`E4`)** (RTD backbone without pretrained MLM head), **`TF-IDF + LogReg` (`E1`)**, and **Zero-Shot ClimateBERT (`E2`)**.
- **2026-11-30 (Phase 7 — CPU Baselines Complete):** Implemented `evaluation/metrics.py`, `training/baseline.py` (E1), `evaluation/zero_shot_climatebert.py` (E2), and `tests/test_metrics.py` (`43/43` unit tests passing). Key finding on unseen-company validation (`n=118`): **E1 (TF-IDF + LogReg)** achieves `macro_f1=0.8106`, `precision=0.8500`, `pr_auc=0.8958`, but misses `30.6%` of climate paragraphs (`recall=0.6939`) and memorizes train company names (`woodside`, `narrabri`, `rwe`); **E2 (Zero-Shot ClimateBERT)** achieves `recall=1.0000` but suffers `45/69` false positives (`precision=0.5213`, `macro_f1=0.6007`, `pr_auc=0.8108`) on full corporate ESG reports despite `macro_f1=0.9572` / `pr_auc=0.9982` on external human-labeled `climatebert/climate_detection` (`n=400`). Sacred test split remains untouched for Phase 10.
- **2026-11-30 (Phase 6 — Complete):** Implemented `src/climatescope/data/splits.py` and generated committed `data/splits/splits.json` (`8 train` [`452`, `131` pos, 6 sectors] / `2 val` [`118`, `49` pos, 2 sectors] / `2 test` [`180`, `43` pos, 2 sectors, 100% unbiased random]). Exhaustive cross-split leakage audit confirmed `0` company overlap, `0` ID overlap, `0` exact-text overlap, and `0` near-duplicate overlap (`max_cross_split_jaccard = 0.0851` vs `0.90` threshold); added `tests/test_splits.py` (`38/38` unit tests passing).
- **2026-11-30 (Phase 5 — Complete, Dual-LLM Cross-Family Consensus):** Transitioned to a fully reproducible LLM-to-Encoder Knowledge Distillation annotation workflow across all `750` paragraphs (`452` Train via `openai/gpt-oss-120b`; `298` Val+Test cross-labeled independently by `openai/gpt-oss-120b` and `qwen/qwen3.8-27b` with **Cohen's $\kappa = 0.9057$**, `286/298` [96.0%] unanimous, and `12` disagreements transparently adjudicated per `docs/annotation_guideline.md` in `configs/val_test_adjudications.json`). Built `build_labels.py` generating unified `data/annotations/labels.csv` (`223` climate [29.7%], `527` non-climate [70.3%]; Val `49/118`, Test `43/180` unbiased random) plus `reports/diagnostics/annotation_summary.{json,md}` and `dual_llm_val_test_agreement.json`. External 100% human-labeled benchmark (`climatebert/climate_detection` test split) locked in for Phases 7 & 10 to prevent evaluation circularity.
- **2026-11-30 (Phase 5 — Silver Train Complete):** Adopted Option 1 Gold+Silver annotation architecture (LLM-to-Encoder Knowledge Distillation). Separated the 750-paragraph pool into `gold_val_test_pool.csv` (`298` paragraphs: `Phillips 66` + `Triple Flag` Val [118], `Shell plc` + `Sims Limited` unbiased Test [180]) and `silver_train_pool.csv` (`452` paragraphs across 8 companies / 6 sectors). Built `llm_labeler.py` (micro-batched Groq API `openai/gpt-oss-120b`, Pydantic-validated, adaptive header TPM pacing, gold-overwrite guardrail) and `agreement.py` (Cohen's kappa + 10% blind re-label QA); `32/32` unit tests passing. Completed `452/452` Silver Train labeling with 0 errors/fallbacks (`131` positive [29.0%], `321` negative; `446` high / `6` medium / `0` low confidence; `reports/diagnostics/silver_train_summary.json`). Ready for blind human Gold labeling (`298` paragraphs).
- **2026-11-30 (Phase 4):** Finalized and approved `docs/annotation_guideline.md` (strictly climate-only rules + 18 sector-grounded edge cases). Implemented company-stratified `sampler.py` and blind `labeler_cli.py` with atomic persistence and 28/28 passing unit tests. Generated `750`-paragraph `body`-only annotation pool (`seed=42`) using Option A: 100% unbiased random sampling (`90`/company = `180` total) for designated holdout test companies (`Shell plc`, `Sims Limited`) and 65/35 hybrid sampling across the remaining 10 companies (`602` random, `148` keyword-enriched).
- **2026-11-30:** Completed Phase 3 v2 extraction & cleaning pipeline (`4,681` paragraphs across 12 companies with `para_type` column: `4,528 body`, `49 index`, `43 footnote`, `42 disclaimer`, `19 quote`; cross-column/page merge, span-level bold heading split, superscript footnote stripping, 15,034-token corpus lexicon dehyphenation; `23/23` unit tests passing). Switched primary training environment to **Kaggle Notebook (GPU T4 x2)** with FP32 default, dynamic padding, batch 8 x grad_accum 4, thin `kaggle_runner.ipynb`, and parallel single-GPU runs (`CUDA_VISIBLE_DEVICES=0/1`); AMD Developer Cloud moved to optional.
- **2026-11-29:** Replaced the 2 flagged PDFs (`metro_ag_2022`, `tesla_2022`) with 3 text-rich corporate reports (`shell_2022`, `woodside_energy_2022`, `rwe_2024`) -> **12 unique companies** (target split restored to **8 train / 2 val / 2 test**). Adopted **Option 2 Hybrid Architecture**: Stage 1 strictly uses clean narrative paragraphs; Stage 2 LLM layer adds selective Markdown table extraction on Stage-1 climate-positive pages only.
- **2026-11-28:** Initialized `PROJECT_GOALS.md`. Confirmed **11 unique companies** (target split: 7 train / 2 val / 2 test) and formally adopted the **two-stage architecture** (High-Recall Fine-Tuned Classifier Filter -> LLM API Structured Extraction & Evidence-Grounded Summary).
