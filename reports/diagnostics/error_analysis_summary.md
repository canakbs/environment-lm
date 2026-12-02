# ClimateScope — Phase 10 Test Error Analysis

> Primary model: **`E3_climatebert_f__lr_3e-5_maxlen_256_seed_42`** on sacred unbiased test set (`n=180`, Shell plc + Sims Limited). Raw copyrighted paragraph text is omitted from this commit-safe report; full texts are exported locally to gitignored `artifacts/predictions/`.

## 1. Overall Error Overview

- **Macro F1:** `0.9224` | **Recall (1):** `0.8605` | **Precision (1):** `0.9024` | **PR-AUC:** `0.9649`
- **Confusion Matrix:** `TP=37`, `FP=4`, `FN=6`, `TN=133`
- **Total Errors:** `10/180` (`5.56%`) — `4` False Positives, `6` False Negatives
- **High-Confidence Errors:** `FP (prob >= 0.80) = 3`, `FN (prob <= 0.20) = 3`

## 2. Error Categorization

### False Positives (`true=0, pred=1`)

| Category | Count |
|---|---:|
| `general_env_non_climate` | 2 |
| `borderline_climate_keyword` | 2 |

### False Negatives (`true=1, pred=0`)

| Category | Count |
|---|---:|
| `implicit_climate_cue` | 6 |

## 3. Per-Company Error Breakdown

| Company | N | Positives | FP | FN | Total Errors | Error Rate |
|---|---:|---:|---:|---:|---:|---:|
| Shell plc | 90 | 30 | 1 | 6 | 7 | 7.78% |
| Sims Limited | 90 | 13 | 3 | 0 | 3 | 3.33% |

## 4. Cross-Model Error Comparison (Sacred Test)

| Model | Macro F1 | Recall (1) | Precision (1) | FP | FN | Total Errors |
|---|---:|---:|---:|---:|---:|---:|
| `E3_climatebert_f__lr_3e-5_maxlen_256_seed_123` | 0.9307 | 0.8837 | 0.9048 | 4 | 5 | 9 |
| `E3_climatebert_f__lr_3e-5_maxlen_256_seed_2025` | 0.9295 | 0.8605 | 0.9250 | 3 | 6 | 9 |
| `E3_climatebert_f__lr_3e-5_seed_42` | 0.9236 | 0.8837 | 0.8837 | 5 | 5 | 10 |
| `E3_climatebert_f__lr_3e-5_maxlen_256_seed_42` | 0.9224 | 0.8605 | 0.9024 | 4 | 6 | 10 |
| `E5b_distilroberta_own_dapt__lr_3e-5_seed_42` | 0.9018 | 0.7674 | 0.9429 | 2 | 10 | 12 |
| `E5a_distilroberta_no_dapt__lr_3e-5_seed_42` | 0.8946 | 0.7674 | 0.9167 | 3 | 10 | 13 |
| `E4_deberta_v3_base__lr_2e-5_seed_42` | 0.8704 | 0.8837 | 0.7451 | 13 | 5 | 18 |
| `E1_tfidf_logreg_seed_42` | 0.8438 | 0.6279 | 0.9310 | 2 | 16 | 18 |
| `E2_climatebert_zeroshot_seed_42` | 0.6242 | 1.0000 | 0.3945 | 66 | 0 | 66 |

## 5. Anonymized Error Case Registry (Primary Model)

| Paragraph ID | Company | Page | Words | Type | True | Pred | Prob | Category |
|---|---|---:|---:|---|---:|---:|---:|---|
| `shell_2022_P_00195` | Shell plc | 36 | 44 | **FN** | 1 | 0 | 0.4735 | `implicit_climate_cue` |
| `shell_2022_P_00149` | Shell plc | 29 | 33 | **FN** | 1 | 0 | 0.2786 | `implicit_climate_cue` |
| `shell_2022_P_00280` | Shell plc | 50 | 52 | **FN** | 1 | 0 | 0.2485 | `implicit_climate_cue` |
| `shell_2022_P_00200` | Shell plc | 37 | 90 | **FN** | 1 | 0 | 0.1430 | `implicit_climate_cue` |
| `shell_2022_P_00181` | Shell plc | 34 | 36 | **FN** | 1 | 0 | 0.0245 | `implicit_climate_cue` |
| `shell_2022_P_00190` | Shell plc | 36 | 59 | **FN** | 1 | 0 | 0.0144 | `implicit_climate_cue` |
| `sims_limited_2023_P_00087` | Sims Limited | 15 | 56 | **FP** | 0 | 1 | 0.9908 | `general_env_non_climate` |
| `sims_limited_2023_P_00075` | Sims Limited | 14 | 97 | **FP** | 0 | 1 | 0.9666 | `borderline_climate_keyword` |
| `sims_limited_2023_P_00079` | Sims Limited | 15 | 58 | **FP** | 0 | 1 | 0.9507 | `borderline_climate_keyword` |
| `shell_2022_P_00015` | Shell plc | 5 | 43 | **FP** | 0 | 1 | 0.6717 | `general_env_non_climate` |
