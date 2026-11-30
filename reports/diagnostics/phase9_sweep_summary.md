# ClimateScope — Phase 9 Validation Sweep & Multi-Seed Summary

> Strictly validation-only (`n=118`, `Phillips 66` + `Triple Flag Precious Metals`). Sacred test split was **not** accessed (`test_split_accessed: false`).

## 1. Train-Only Mini-DAPT (MLM)
- Corpus: `3292` paragraphs (`195648` words, 8 train companies only)
- Eval Perplexity: `9.3839` → **`5.2692`**

## 2. Validation Learning-Rate Sweep (`seed=42`, `max_length=512`)

| Experiment | LR | Epochs | Best Ep | Macro F1 | Recall (1) | Precision (1) | PR-AUC | Val Loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `E3` (E3_climatebert_f) | `1e-5` | 8 | 7 | **0.7988** | 0.6531 | 0.8649 | 0.8928 | 0.4118 |
| `E3` (E3_climatebert_f) | `2e-5` | 5 | 5 | **0.8137** | 0.7347 | 0.8182 | 0.9091 | 0.3707 |
| `E3` (E3_climatebert_f) | `2e-5` | 8 | 6 | **0.9132** | 0.9184 | 0.8824 | 0.9646 | 0.2291 |
| `E3` (E3_climatebert_f) | `3e-5` | 8 | 6 | **0.9228** | 0.9796 | 0.8571 | 0.9501 | 0.3249 |
| `E4` (E4_deberta_v3_base) | `1e-5` | 8 | 1 | **0.3690** | 0.0000 | 0.0000 | 0.5343 | 0.6708 |
| `E4` (E4_deberta_v3_base) | `2e-5` | 8 | 6 | **0.8785** | 0.8776 | 0.8431 | 0.7975 | 0.4028 |
| `E4` (E4_deberta_v3_base) | `3e-5` | 8 | 7 | **0.8687** | 0.8367 | 0.8542 | 0.9418 | 0.6049 |
| `E5a` (E5a_distilroberta_no_dapt) | `1e-5` | 8 | 6 | **0.8713** | 0.9184 | 0.8036 | 0.9221 | 0.3038 |
| `E5a` (E5a_distilroberta_no_dapt) | `2e-5` | 5 | 5 | **0.8708** | 0.8980 | 0.8148 | 0.9369 | 0.2879 |
| `E5a` (E5a_distilroberta_no_dapt) | `2e-5` | 8 | 4 | **0.9037** | 0.8776 | 0.8958 | 0.9428 | 0.2899 |
| `E5a` (E5a_distilroberta_no_dapt) | `3e-5` | 8 | 5 | **0.9043** | 0.8980 | 0.8800 | 0.9529 | 0.3203 |
| `E5b` (E5b_distilroberta_own_dapt) | `1e-5` | 8 | 6 | **0.8885** | 0.9388 | 0.8214 | 0.9353 | 0.2663 |
| `E5b` (E5b_distilroberta_own_dapt) | `2e-5` | 5 | 5 | **0.8969** | 0.9388 | 0.8364 | 0.9482 | 0.2444 |
| `E5b` (E5b_distilroberta_own_dapt) | `2e-5` | 8 | 4 | **0.8946** | 0.8571 | 0.8936 | 0.9549 | 0.2379 |
| `E5b` (E5b_distilroberta_own_dapt) | `3e-5` | 8 | 5 | **0.9137** | 0.9388 | 0.8679 | 0.9645 | 0.2431 |

### Best Validation LR per Model

- **`E3`** (`E3_climatebert_f`): best LR = **`3e-5`** (`macro_f1=0.9228`, `recall=0.9796`, `precision=0.8571`, `pr_auc=0.9501`, tested `3` LR values)
- **`E4`** (`E4_deberta_v3_base`): best LR = **`2e-5`** (`macro_f1=0.8785`, `recall=0.8776`, `precision=0.8431`, `pr_auc=0.7975`, tested `3` LR values)
- **`E5a`** (`E5a_distilroberta_no_dapt`): best LR = **`3e-5`** (`macro_f1=0.9043`, `recall=0.8980`, `precision=0.8800`, `pr_auc=0.9529`, tested `3` LR values)
- **`E5b`** (`E5b_distilroberta_own_dapt`): best LR = **`3e-5`** (`macro_f1=0.9137`, `recall=0.9388`, `precision=0.8679`, `pr_auc=0.9645`, tested `3` LR values)

## 3. Multi-Seed Validation Confirmation (`mean ± std`)

| Experiment | LR | Max Len | Seeds | Macro F1 | Recall (1) | Precision (1) | PR-AUC |
|---|---:|---:|---|---:|---:|---:|---:|
| `E3` | `3e-5` | 256 | 42, 123, 2025 | **0.9287 ± 0.0048** | 1.0000 ± 0.0000 | 0.8547 ± 0.0085 | 0.9589 ± 0.0092 |
| `E3` | `3e-5` | 512 | 42, 123, 2025 | **0.9230 ± 0.0085** | 0.9932 ± 0.0118 | 0.8491 ± 0.0161 | 0.9540 ± 0.0038 |
| `E5a` | `3e-5` | 512 | 42, 123, 2025 | **0.9045 ± 0.0010** | 0.9116 ± 0.0425 | 0.8717 ± 0.0292 | 0.9562 ± 0.0035 |
| `E5b` | `3e-5` | 512 | 42, 123, 2025 | **0.9020 ± 0.0101** | 0.9184 ± 0.0204 | 0.8599 ± 0.0097 | 0.9611 ± 0.0081 |
| `E4` | `2e-5` | 512 | 42, 123, 2025 | **0.8811 ± 0.0051** | 0.8708 ± 0.0118 | 0.8534 ± 0.0090 | 0.8735 ± 0.0659 |

## 4. Context Length Ablation (`max_length`: 256 vs 512)

| Experiment | LR | Max Len | Seeds | Macro F1 | Recall (1) | Precision (1) | PR-AUC |
|---|---:|---:|---|---:|---:|---:|---:|
| `E3` | `3e-5` | 256 | 42, 123, 2025 | 0.9287 ± 0.0048 | 1.0000 ± 0.0000 | 0.8547 ± 0.0085 | 0.9589 ± 0.0092 |
| `E3` | `3e-5` | 512 | 42, 123, 2025 | 0.9230 ± 0.0085 | 0.9932 ± 0.0118 | 0.8491 ± 0.0161 | 0.9540 ± 0.0038 |
