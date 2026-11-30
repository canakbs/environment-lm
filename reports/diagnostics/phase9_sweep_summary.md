# ClimateScope — Phase 9 Validation Sweep & Multi-Seed Summary

> Strictly validation-only (`n=118`, `Phillips 66` + `Triple Flag Precious Metals`). Sacred test split was **not** accessed (`test_split_accessed: false`).

## 1. Train-Only Mini-DAPT (MLM)
- Corpus: `3292` paragraphs (`195648` words, 8 train companies only)
- Eval Perplexity: `9.3839` → **`5.2692`**

## 2. Validation Learning-Rate Sweep (`seed=42`, `max_length=512`)

| Experiment | LR | Epochs | Best Ep | Macro F1 | Recall (1) | Precision (1) | PR-AUC | Val Loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `E3` (E3_climatebert_f) | `2e-5` | 5 | 5 | **0.8137** | 0.7347 | 0.8182 | 0.9091 | 0.3707 |
| `E5a` (E5a_distilroberta_no_dapt) | `2e-5` | 5 | 5 | **0.8708** | 0.8980 | 0.8148 | 0.9369 | 0.2879 |
| `E5b` (E5b_distilroberta_own_dapt) | `2e-5` | 5 | 5 | **0.8969** | 0.9388 | 0.8364 | 0.9482 | 0.2444 |

### Best Validation LR per Model

- **`E3`** (`E3_climatebert_f`): best LR = **`2e-5`** (`macro_f1=0.8137`, `recall=0.7347`, `precision=0.8182`, `pr_auc=0.9091`, tested `1` LR values)
- **`E5a`** (`E5a_distilroberta_no_dapt`): best LR = **`2e-5`** (`macro_f1=0.8708`, `recall=0.8980`, `precision=0.8148`, `pr_auc=0.9369`, tested `1` LR values)
- **`E5b`** (`E5b_distilroberta_own_dapt`): best LR = **`2e-5`** (`macro_f1=0.8969`, `recall=0.9388`, `precision=0.8364`, `pr_auc=0.9482`, tested `1` LR values)

## 3. Multi-Seed Validation Confirmation (`mean ± std`)

_No multi-seed runs (>=2 seeds) recorded yet._
