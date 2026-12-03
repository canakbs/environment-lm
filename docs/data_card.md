# ClimateScope — Data Card

> **Dataset:** ClimateScope Corporate ESG Paragraph Corpus & Dual-LLM Consensus Benchmark  
> **Task:** Binary Climate-Related Paragraph Classification (`1 = Climate-Related`, `0 = Not Climate-Related`)  
> **Language:** English  
> **Scope:** 12 unique publicly traded companies across 7 GICS-aligned sectors (`816` total PDF pages)

---

## 1. Corpus Composition & Report Provenance

All source documents are publicly published English corporate sustainability, ESG, or annual reports. During Phase 2 PDF diagnostics (`src/climatescope/processing/diagnostics.py`), 2 initial low-text/outlined PDFs (`metro_ag_2022`, `tesla_2022`) were flagged and replaced with 3 text-rich corporate reports (`shell_2022`, `woodside_energy_2022`, `rwe_2024`), achieving **12/12 passing PDFs (`0` OCR-flagged)**.

| Company | Sector | Year | Report Type | Pages | Split Assignment | Sampling Regime | Labeled `n` | Positives (`1`) | Positive Rate |
|---|---|---:|---|---:|---|---|---:|---:|---:|
| Bayer AG | Healthcare | 2025 | Sustainability | 157 | `train` | 65/35 hybrid | 59 | 14 | 23.7% |
| Danone | Consumer Staples | 2022 | Annual | 31 | `train` | 65/35 hybrid | 59 | 15 | 25.4% |
| Google (Alphabet) | Technology | 2024 | Sustainability | 86 | `train` | 65/35 hybrid | 59 | 38 | 64.4% |
| Lanthanein Resources | Materials | 2022 | ESG | 16 | `train` | 65/35 hybrid | 39 | 3 | 7.7% |
| Northern Oil and Gas | Energy | 2023 | ESG | 32 | `train` | 65/35 hybrid | 59 | 12 | 20.3% |
| RWE AG | Utilities | 2024 | Sustainability | 20 | `train` | 65/35 hybrid | 59 | 1 | 1.7% |
| Whitehaven Coal | Energy | 2023 | Sustainability | 58 | `train` | 65/35 hybrid | 59 | 23 | 39.0% |
| Woodside Energy | Energy | 2022 | Sustainability | 128 | `train` | 65/35 hybrid | 59 | 25 | 42.4% |
| **Phillips 66** | Energy | 2023 | Sustainability | 88 | **`val`** | 65/35 hybrid | 59 | 25 | 42.4% |
| **Triple Flag Precious Metals** | Materials | 2022 | Sustainability | 77 | **`val`** | 65/35 hybrid | 59 | 24 | 40.7% |
| **Shell plc** | Energy | 2022 | Sustainability | 91 | **`test` (Sacred)** | **100% unbiased random** | 90 | 30 | 33.3% |
| **Sims Limited** | Industrials | 2023 | Sustainability | 32 | **`test` (Sacred)** | **100% unbiased random** | 90 | 13 | 14.4% |
| **Total** | **7 sectors** | 2022–2025 | — | **816** | **8 / 2 / 2** | — | **750** | **223** | **29.7%** |

Tracked metadata (including SHA-256 hashes): [data/metadata/reports.csv](../data/metadata/reports.csv).

---

## 2. Extraction, Cleaning & Deduplication (Phase 3)

Processed via `src/climatescope/processing/{pdf_extractor,paragraph_splitter,cleaner,build_corpus}.py`:
- **Layout-Aware Extraction:** PyMuPDF `get_text("dict")` with full-width band slicing + recursive XY-cut multi-column reading order, repeating margin header/footer removal, bold/font-size heading separation, and span-level superscript footnote stripping (preserving `CO2`, `CH4`, `m2`, `Scope 1`).
- **Lexicon Dehyphenation & Quality Filtering:** 15,034-token corpus lexicon dehyphenation, `25–250` word window, digit/symbol ratio cap (`<= 0.35`), English stopword floor (`>= 0.05`).
- **Deduplication:** Exact SHA-256 + MinHash LSH near-deduplication (`Jaccard >= 0.90`, `128` permutations).
- **Resulting Corpus (`data/processed/paragraphs.parquet`, gitignored):** **`4,681` total clean paragraphs** tagged by `para_type`: `4,528 body`, `49 index`, `43 footnote`, `42 disclaimer`, `19 quote`. Only `para_type == "body"` paragraphs enter Stage 1 training, DAPT, and evaluation.
- **Train-Only Unlabeled Mini-DAPT Corpus (`data/processed/train_unlabeled_dapt.parquet`, gitignored):** Strictly **`3,292` `body` paragraphs (`195,648` words)** exclusively from the **8 `train` companies** (`0` Val/Test company paragraphs).

---

## 3. Label Boundary & Annotation Methodology (Phases 4–5)

### Strict Climate-Only Boundary (`docs/annotation_guideline.md`)
- **`1` (Climate-Related):** Directly addresses climate change, GHG/CO2/methane emissions, Scope 1/2/3 accounting, net-zero/decarbonization targets, carbon pricing/offsets, CCS/CCUS, physical/transition climate risks (TCFD/ISSB S2), or clean energy transition explicitly tied to emissions/climate goals.
- **`0` (Not Climate-Related):** Social/safety/governance/financial text, generic sustainability boilerplate, and **non-climate environmental topics** (water stewardship, waste/plastics recycling, biodiversity, tailings, local `NOx/SOx/PM/VOC` air pollutants) unless explicitly linked to climate change or GHG emissions.

### Sampling & Dual-LLM Cross-Family Consensus
- **Option A Unbiased Test Design:** Holdout test companies (`Shell plc`, `Sims Limited`, `n=180`) were sampled **100% uniformly at random** without keyword enrichment, ensuring unbiased real-world recall/precision and Stage 1 word-reduction estimates. The remaining 10 companies (`train` + `val`) used 65% random / 35% climate-keyword stratified sampling.
- **Train Silver Labels (`n=452`):** Labeled via Groq `openai/gpt-oss-120b` (`reasoning_effort="low"`, `temperature=0.0`, Pydantic-validated, `0` errors/fallbacks; `446` high / `6` medium / `0` low confidence).
- **Val + Test Dual-LLM Cross-Family QA (`n=298`):** Independently labeled by two distinct model families — `openai/gpt-oss-120b` and `qwen/qwen3.8-27b`:
  - **Inter-LLM Agreement:** **`286 / 298` (`96.0%`) unanimous**, **Cohen's $\kappa = 0.9057$** (*Almost Perfect Agreement*; `Sims Limited` `90/90` 100% unanimous).
  - **Adjudication:** All `12` disagreements were transparently adjudicated strictly against `docs/annotation_guideline.md` and version-controlled in [configs/val_test_adjudications.json](../configs/val_test_adjudications.json).
- **Anti-Circularity Safeguard:** All Stage 1 models were additionally benchmarked on the **100% human-labeled public `climatebert/climate_detection` test set (`n=400`)** in Phases 7 & 10.

---

## 4. Company-Based Split & Zero-Leakage Audit (Phase 6)

Committed split IDs: [data/splits/splits.json](../data/splits/splits.json).

| Split | Companies | Sectors | Paragraphs | Positives (`1`) | Positive Rate |
|---|---:|---:|---:|---:|---:|
| **Train** | 8 | 6 | 452 | 131 | 29.0% |
| **Validation** | 2 | 2 | 118 | 49 | 41.5% |
| **Test (Sacred)** | 2 | 2 | 180 | 43 | 23.9% |

Exhaustive cross-split leakage audit across `155,936` paragraph pairs (`src/climatescope/data/splits.py`):
- Company overlap: **`0`**
- Paragraph ID overlap: **`0`**
- Exact text overlap: **`0`**
- Near-duplicate overlap (`Jaccard >= 0.90`): **`0`** (**`max_cross_split_jaccard = 0.0851`**)

---

## 5. Licensing, Privacy & Known Limitations

- **Copyright & Redistribution:** Raw third-party corporate PDFs (`data/raw/`), extracted text corpora (`data/processed/`), and labeled paragraph text (`data/annotations/`) are **excluded from this public repository** via `.gitignore`. Only SHA-256 report metadata (`reports.csv`), split IDs (`splits.json`), guidelines, adjudication IDs, and aggregate diagnostics are distributed.
- **Known Limitations:**
  1. **English-only** corporate disclosures from 2022–2025; non-English or scanned/OCR-only reports are out of scope.
  2. **Sector Skew:** Energy & Materials represent 6 of 12 companies (reflecting climate-intensive reporting density); financial services/insurance reports are not yet represented.
  3. **LLM-Assisted Ground Truth:** Although Dual-LLM cross-family consensus ($\kappa = 0.9057$) plus manual adjudication and external human-labeled validation mitigate bias, subtle implicit energy-transition mentions without explicit GHG terms remain the primary borderline failure mode.
