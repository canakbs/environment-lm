# ClimateScope — Model Card (`E3@256`: Fine-Tuned ClimateBERT-F)

> **Model Name:** `ClimateScope-ClimateBERT-F-256` (`E3_climatebert_f__lr_3e-5_maxlen_256`)  
> **Base Backbone:** [`climatebert/distilroberta-base-climate-f`](https://huggingface.co/climatebert/distilroberta-base-climate-f) (82.3M parameters, DistilRoBERTa + 48h public climate DAPT)  
> **Task:** Binary Climate-Related Paragraph Classification (`0 = Not Climate-Related`, `1 = Climate-Related`)  
> **Precision / Format:** FP32 (`safetensors`, `317.4 MB`)

---

## 1. Model Overview & Intended Use

`ClimateScope-ClimateBERT-F-256` serves as the **Stage 1 High-Recall Climate Gatekeeper** inside the ClimateScope two-stage ESG analysis pipeline. Given clean narrative (`body`) paragraphs extracted from English corporate sustainability/ESG reports, it predicts whether each paragraph contains substantive climate disclosures (GHG emissions, Scope 1/2/3, net-zero targets, physical/transition climate risks, TCFD/ISSB governance, or climate-linked energy transition) vs. non-climate/general ESG text (safety, governance, HR, water, waste, local air pollutants).

### Intended Uses
- Pre-filtering long corporate ESG/sustainability PDFs locally (GPU or CPU) to achieve **~78–82% token/word reduction** before downstream Stage 2 LLM structured extraction and summarization.
- Identifying exact `positive_pages` for selective Stage 2 Markdown table extraction (Option 2 Hybrid Architecture).

### Out-of-Scope Uses
- Automated ESG company scoring, investment advice, greenwashing adjudication, or regulatory compliance sign-off without human review.
- Non-English text, scanned/OCR-corrupted text, or raw uncleaned PDF table rows (the model was trained strictly on clean narrative `body` paragraphs).

---

## 2. Training Details & Controlled Ablations

Trained on Kaggle GPU T4 x2 (FP32, dynamic padding, single-GPU deterministic runs, sacred test completely untouched during model selection):
- **Training Data:** `452` `body` paragraphs across 8 companies / 6 sectors (`131` positive, `321` negative).
- **Validation Data:** `118` `body` paragraphs across 2 unseen companies (`Phillips 66`, `Triple Flag Precious Metals`; `49` positive).
- **Hyperparameters (Selected via Validation LR Sweep `1e-5 / 2e-5 / 3e-5` & `256` vs `512` Ablation):**
  - `learning_rate`: `3e-5` (linear decay, `warmup_ratio=0.06`)
  - `max_length`: `256` with dynamic batch padding
  - `batch_size`: `8` × `gradient_accumulation_steps=4` (effective batch size `32`)
  - `epochs`: up to `8` (`min_epochs=5`, early stopping patience `3` on validation Macro F1)
  - `weight_decay`: `0.01`, `optimizer`: `AdamW`, **FP32** (`fp16=False`, `bf16=False`)
  - **Multi-Seed Confirmation:** `seeds = [42, 123, 2025]` (`seed_42` checkpoint published)

---

## 3. Evaluation Results

### 3.1 Sacred Unseen Test Split (`Shell plc` + `Sims Limited`, `n=180`, 100% Unbiased Random, Threshold = `0.50`)

| Model | Max Len | Seeds | Macro F1 | Recall (`1`) | Precision (`1`) | PR-AUC | Word Reduction |
|---|---:|---|---:|---:|---:|---:|---:|
| **`E3` ClimateBERT-F (This Model)** | **256** | **42, 123, 2025** | **0.9275 ± 0.0045** | **0.8682 ± 0.0134** | **0.9107 ± 0.0124** | **0.9633 ± 0.0014** | **77.6 ± 0.4%** |
| `E3` ClimateBERT-F @512 | 512 | 42 | 0.9236 | 0.8837 | 0.8837 | 0.9599 | 76.7% |
| `E5b` DistilRoBERTa + Own Mini-DAPT | 512 | 42 | 0.9018 | 0.7674 | 0.9429 | 0.9520 | 80.3% |
| `E5a` DistilRoBERTa (No DAPT) | 512 | 42 | 0.8946 | 0.7674 | 0.9167 | 0.9471 | 78.8% |
| `E4` DeBERTa-v3-base (184M) | 512 | 42 | 0.8704 | 0.8837 | 0.7451 | 0.9040 | 72.9% |
| `E1` TF-IDF + LogReg | — | 42 | 0.8438 | 0.6279 | 0.9310 | 0.8686 | 83.7% |
| `E2` Zero-Shot ClimateBERT | 512 | 42 | 0.6242 | 1.0000 | 0.3945 | 0.7135 | 42.3% |

**Per-Company Breakdown (`seed_42`):**
- **Shell plc** (`n=90`, `30` pos): `Macro F1 = 0.9084`, `Recall = 0.8000`, `Precision = 0.9600`, `PR-AUC = 0.9831` (`TP=24, FP=1, FN=6, TN=59`).
- **Sims Limited** (`n=90`, `13` pos): `Macro F1 = 0.9383`, `Recall = 1.0000`, `Precision = 0.8125`, `PR-AUC = 0.9886` (`TP=13, FP=3, FN=0, TN=74`).

### 3.2 External 100% Human-Labeled Benchmark (`climatebert/climate_detection` test, `n=400`)
- **`Precision = 1.0000`**, **`PR-AUC = 0.9625`**, `Recall = 0.5531`, `Macro F1 = 0.6202` (lower recall reflects ClimateScope's stricter climate-only boundary vs. ClimateBERT's broader sustainability positive prior, while `1.0000` precision and `0.9625` PR-AUC confirm calibrated ranking on human ground truth).

### 3.3 Latency & Footprint
- **Parameters / Size:** `82.3M` parameters / `317.4 MB` (`safetensors`, FP32)
- **Tesla T4 GPU (`batch=16`):** **`237.19 para/s`** (`4.22 ms/para` → `~2.1s` for a 500-paragraph report)
- **Laptop CPU (`batch=16`):** **`12.72 para/s`** (`78.64 ms/para` → `~39.3s` for a 500-paragraph report)

---

## 4. Error Analysis & Limitations

Manual audit of all `10/180` (`5.56%`) sacred test errors (`seed_42`):
- **6 False Negatives (all Shell plc):** Implicit clean-energy / transition mentions (e.g., EV charging stations or renewable project milestones) lacking explicit GHG/climate keywords. **`0` truncation errors** at `max_length=256`.
- **4 False Positives:** `2` local air-pollutant control paragraphs (US/IL EPA metal shredder VOC controls where the word *"emissions"* triggered positive prediction) and `2` circular-economy plastic/ASR recycling paragraphs.
- **Stage 2 Implication:** As verified in the Phase 12 live audit (`ASX_SGM_2023.pdf`), local EPA air-pollutant FPs can propagate into Stage 2 mitigation lists; lowering the Stage 1 threshold below `0.50` increases recall at the cost of extra non-climate context.

---

## 5. Usage

```python
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

model_id = "<your-hf-username>/climatescope-climatebert-f-256"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForSequenceClassification.from_pretrained(model_id).float().eval()

text = "We reduced Scope 1 and 2 GHG emissions by 32% vs. FY20 and target net zero by 2050."
inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
with torch.no_grad():
    prob_climate = torch.softmax(model(**inputs).logits, dim=-1)[0, 1].item()
print(f"P(climate-related) = {prob_climate:.4f}")
```
