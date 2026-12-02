# ClimateScope — Stage 1 Evaluation Report

> Programmatically generated on `2026-12-02 15:44 UTC` strictly from verified CSV/JSON experiment artifacts. No numbers are manually edited or fabricated.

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

### 3.1 Overall Test Leaderboard (Threshold = `0.50`, Fixed)

| Experiment | Max Len | Seeds | Macro F1 (95% CI / mean±std) | Recall (1) | Precision (1) | PR-AUC | TP / FP / FN / TN | Word Reduction |
|---|---:|---|---:|---:|---:|---:|---|---:|
| `E3_climatebert_f__lr_3e-5_maxlen_256` | 256 | 42, 123, 2025 | **0.9275 ± 0.0045** | 0.8682 ± 0.0134 | 0.9107 ± 0.0124 | 0.9633 ± 0.0014 | seed 42: 37/4/6/133 | 77.6 ± 0.4% |
| `E3_climatebert_f__lr_3e-5` | 512 | 42 | **0.9236** `[0.8711, 0.9643]` | 0.8837 | 0.8837 | 0.9599 | 38 / 5 / 5 / 132 | 76.7% |
| `E5b_distilroberta_own_dapt__lr_3e-5` | 512 | 42 | **0.9018** `[0.8441, 0.9509]` | 0.7674 | 0.9429 | 0.9520 | 33 / 2 / 10 / 135 | 80.3% |
| `E5a_distilroberta_no_dapt__lr_3e-5` | 512 | 42 | **0.8946** `[0.8333, 0.9461]` | 0.7674 | 0.9167 | 0.9471 | 33 / 3 / 10 / 134 | 78.8% |
| `E4_deberta_v3_base__lr_2e-5` | 512 | 42 | **0.8704** `[0.8074, 0.9214]` | 0.8837 | 0.7451 | 0.9040 | 38 / 13 / 5 / 124 | 72.9% |
| `E1_tfidf_logreg` | — | 42 | **0.8438** `[0.7690, 0.9044]` | 0.6279 | 0.9310 | 0.8686 | 27 / 2 / 16 / 135 | 83.7% |
| `E2_climatebert_zeroshot` | 512 | 42 | **0.6242** `[0.5525, 0.6953]` | 1.0000 | 0.3945 | 0.7135 | 43 / 66 / 0 / 71 | 42.3% |

### 3.2 Per-Company Breakdown — Top Model (`E3_climatebert_f__lr_3e-5_maxlen_256`, seed `42`)

| Company | N | Positives | Macro F1 | Recall (1) | Precision (1) | PR-AUC | TP / FP / FN / TN |
|---|---:|---:|---:|---:|---:|---:|---|
| Shell plc | 90 | 30 | **0.9084** | 0.8000 | 0.9600 | 0.9831 | 24 / 1 / 6 / 59 |
| Sims Limited | 90 | 13 | **0.9383** | 1.0000 | 0.8125 | 0.9886 | 13 / 3 / 0 / 74 |

## 4. External Human-Labeled Benchmark (`climatebert/climate_detection` test, `n=400`)

| Experiment | Seed | Macro F1 | 95% CI | Recall (1) | Precision (1) | PR-AUC |
|---|---:|---:|---|---:|---:|---:|
| `E2_climatebert_zeroshot` | 42 | **0.9572** | `[0.9310, 0.9790]` | 0.9812 | 0.9843 | 0.9982 |
| `E3_climatebert_f__lr_3e-5_maxlen_256` | 42 | **0.6202** | `[0.5701, 0.6693]` | 0.5531 | 1.0000 | 0.9625 |
| `E3_climatebert_f__lr_3e-5` | 42 | **0.6180** | `[0.5659, 0.6671]` | 0.5500 | 1.0000 | 0.9597 |
| `E4_deberta_v3_base__lr_2e-5` | 42 | **0.5976** | `[0.5428, 0.6507]` | 0.5250 | 0.9941 | 0.9560 |
| `E5b_distilroberta_own_dapt__lr_3e-5` | 42 | **0.5942** | `[0.5428, 0.6427]` | 0.5156 | 1.0000 | 0.9628 |
| `E5a_distilroberta_no_dapt__lr_3e-5` | 42 | **0.5725** | `[0.5206, 0.6221]` | 0.4844 | 1.0000 | 0.9681 |
| `E1_tfidf_logreg` | 42 | **0.5057** | `[0.4551, 0.5533]` | 0.3937 | 0.9921 | 0.9482 |

## 5. Inference Latency & Throughput (GPU vs CPU)

| Model | Device | Max Len | Batch | Params (M) | Size (MB) | Throughput (para/s) | ms/para | Est. 500-Para Report |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `E3_climatebert_f__lr_3e-5_maxlen_256` | `cuda` | 256 | 16 | 82.3 | 317.4 | **237.19** | 4.22 | 2.1s |
| `E3_climatebert_f__lr_3e-5` | `cuda` | 512 | 16 | 82.3 | 317.4 | **236.24** | 4.23 | 2.1s |
| `E5a_distilroberta_no_dapt__lr_3e-5` | `cuda` | 512 | 16 | 82.1 | 316.7 | **254.15** | 3.94 | 2.0s |
| `E5b_distilroberta_own_dapt__lr_3e-5` | `cuda` | 512 | 16 | 82.1 | 316.7 | **253.38** | 3.95 | 2.0s |
| `E4_deberta_v3_base__lr_2e-5` | `cuda` | 512 | 16 | 184.4 | 711.5 | **88.41** | 11.31 | 5.7s |
| `E2_climatebert_zeroshot` | `cuda` | 512 | 16 | 82.3 | — | **226.35** | 4.42 | 2.2s |
| `E1_tfidf_logreg` | `cpu` | — | 180 | — | 0.1 | **23297.05** | 0.04 | 0.0s |
| `E3_climatebert_f__lr_3e-5_maxlen_256` | `cpu` | 256 | 16 | 82.3 | 317.4 | **12.72** | 78.64 | 39.3s |
| `E2_climatebert_zeroshot` | `cpu` | 512 | 16 | 82.3 | — | **12.25** | 81.60 | 40.8s |

## 6. Error Analysis Summary (Sacred Test)

- **Primary Model:** `E3_climatebert_f__lr_3e-5_maxlen_256_seed_42` (`10/180` errors = `5.56%`; `FP=4`, `FN=6`).
- **FP Categories:** `{'general_env_non_climate': 2, 'borderline_climate_keyword': 2}`
- **FN Categories:** `{'implicit_climate_cue': 6}`
- Detailed anonymized case registry: `reports/diagnostics/error_analysis_summary.md`.
