# ClimateScope — Stage 1 Evaluation Report

> Programmatically generated on `2026-11-30 21:30 UTC` strictly from verified CSV/JSON experiment artifacts. No numbers are manually edited or fabricated.

---

## 1. Dataset, Annotation QA & Leakage-Free Split

- **Labeled Corpus:** `750` `body` paragraphs (`223` climate-positive [`29.7%`], `527` non-climate).
- **Dual-LLM Cross-Family QA (`val` + `test`, `n=298`):** `286/298` (`96.0%`) unanimous agreement; `12` guideline-adjudicated; **Cohen's $\kappa = 0.9057$**.

| Split | Companies | Sectors | Paragraphs | Positives | Positive Rate | Sampling |
|---|---:|---:|---:|---:|---:|---|
| **Train** | 8 | 6 | 452 | 131 | 29.0% | 65/35 hybrid |
| **Validation** | 2 (`Phillips 66, Triple Flag Precious Metals`) | 2 | 118 | 49 | 41.5% | 65/35 hybrid |
| **Test (Sacred)** | 2 (`Shell plc, Sims Limited`) | 2 | 180 | 43 | 23.9% | 100% unbiased random |

## 2. Validation Model Selection (Phase 7 & Phase 9)

- **Train-Only Mini-DAPT MLM (`E5_dapt_mlm`):** `3292` unlabeled train-company paragraphs (`195648` words); eval perplexity `9.3839` → **`5.2692`**.

| Experiment | LR | Max Len | Seeds | Macro F1 | Recall (1) | Precision (1) | PR-AUC |
|---|---:|---:|---|---:|---:|---:|---:|
| `E3` (`E3_climatebert_f`) | `3e-5` | 256 | 42, 123, 2025 | **0.9287 ± 0.0048** | 1.0000 ± 0.0000 | 0.8547 ± 0.0085 | 0.9589 ± 0.0092 |
| `E3` (`E3_climatebert_f`) | `3e-5` | 512 | 42, 123, 2025 | **0.9230 ± 0.0085** | 0.9932 ± 0.0118 | 0.8491 ± 0.0161 | 0.9540 ± 0.0038 |
| `E5a` (`E5a_distilroberta_no_dapt`) | `3e-5` | 512 | 42, 123, 2025 | **0.9045 ± 0.0010** | 0.9116 ± 0.0425 | 0.8717 ± 0.0292 | 0.9562 ± 0.0035 |
| `E5b` (`E5b_distilroberta_own_dapt`) | `3e-5` | 512 | 42, 123, 2025 | **0.9020 ± 0.0101** | 0.9184 ± 0.0204 | 0.8599 ± 0.0097 | 0.9611 ± 0.0081 |
| `E4` (`E4_deberta_v3_base`) | `2e-5` | 512 | 42, 123, 2025 | **0.8811 ± 0.0051** | 0.8708 ± 0.0118 | 0.8534 ± 0.0090 | 0.8735 ± 0.0659 |
| `E1_tfidf_logreg` | — | — | 42 | **0.8106** | 0.6939 | 0.8500 | 0.8958 |
| `E2_climatebert_zeroshot` | — | — | 42 | **0.6007** | 1.0000 | 0.5213 | 0.8108 |

## 3. Final Single-Shot Sacred Test Results (`n=180`, Unbiased Random)

- `TODO`: Sacred test evaluation has not been executed yet.

## 4. External Human-Labeled Benchmark (`climatebert/climate_detection` test, `n=400`)

| Experiment | Seed | Macro F1 | 95% CI | Recall (1) | Precision (1) | PR-AUC |
|---|---:|---:|---|---:|---:|---:|
| `E2_climatebert_zeroshot` | 42 | **0.9572** | `[0.9310, 0.9790]` | 0.9812 | 0.9843 | 0.9982 |
| `E1_tfidf_logreg` | 42 | **0.5057** | `[0.4551, 0.5533]` | 0.3937 | 0.9921 | 0.9482 |

## 5. Inference Latency & Throughput (GPU vs CPU)

- `TODO`: Latency benchmarks (`latency_cuda.json` / `latency_cpu.json`) not yet recorded.

## 6. Error Analysis Summary (Sacred Test)

- `TODO`: Error analysis (`error_analysis_summary.json`) not yet executed.
