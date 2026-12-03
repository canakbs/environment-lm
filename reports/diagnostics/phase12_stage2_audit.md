# ClimateScope — Phase 12 Stage 2 Hybrid Extraction & 28-Item Manual Accuracy Audit

> **Audited Run:** `ASX_SGM_2023.pdf` (**Sims Limited**, FY23 Sustainability Overview, `32` pages — unseen sacred test company)
> **Pipeline:** Stage 1 `E3@256` (`ClimateBERT-F`, FP32, CPU) → Selective Positive-Page Markdown Tables (`PyMuPDF`) → Stage 2 Groq API (`openai/gpt-oss-120b`, `reasoning_effort="low"`, `temperature=0.0`) → Deterministic Evidence Verifier

---

## 1. End-to-End Efficiency & Token Reduction Summary

| Stage / Metric | Measured Value |
|---|---:|
| Full Document Scored Body Paragraphs | `229` paragraphs (`14,069` words) |
| Stage 1 Climate-Positive Paragraphs | `39` paragraphs (`2,553` words) |
| **Stage 1 Narrative Word Reduction** | **`81.85%`** (`82.97%` paragraphs removed) |
| Selective Table Scan Scope | `13 / 32` positive pages (**`59.38%`** pages skipped) |
| Raw vs Kept Positive-Page Markdown Tables | `2 / 20` kept (`299` words; dropped `13` tiny boxes, `2` low-alnum, `3` non-climate safety/HR tables) |
| **Net Stage 2 Hybrid Word Reduction vs Full Body** | **`79.73%`** (`2,852` vs `14,069` words; est. `14,919` content tokens saved) |
| Actual Groq API Usage (`2` chunks + `1` synthesis) | `11,625` prompt / `5,890` completion / `17,515` total tokens (`0` errors) |
| Deterministic Evidence Verification | **`27 / 28` claims fully verified (`96.43%`)**, **`36 / 36` exact ID+page citations (`100.0%`)**, `0` unverified |

---

## 2. 28-Item Manual Accuracy Audit (Claim-by-Claim Ground Truth Check)

Every extracted item across all 5 structured sections plus all 7 Executive Summary takeaways was manually cross-checked against its cited Stage 1 paragraph or extracted Markdown table.

### Audit Scorecard

| Category | Count | Share |
|---|---:|---:|
| **Exact & Factually Accurate** | **24 / 28** | **85.7%** |
| **Partially Accurate / Minor Issue** (citation split, minor acronym slip, or duplicate) | **3 / 28** | **10.7%** |
| **Stage 1 FP Cascade / Scope Drift** (grounded to text, but non-GHG local air pollutant) | **1 / 28** | **3.6%** |
| **Fabricated Numbers / Ungrounded Hallucinations** | **0 / 28** | **0.0%** |

### Item-by-Item Audit Registry

| # | Section | Extracted Claim (Condensed) | Cited Evidence | Verifier | Manual Verdict | Audit Note |
|---:|---|---|---|---|---|---|
| 1 | `emissions_metrics` | Scope 1 & 2 market-based emissions: `101.2kt` (FY23; FY20 baseline `147.9kt`) | `P010_T01` (p.10), `P_00044` (p.11) | Verified | **Exact** | Matches both Page 10 table (`101.2kt`) and Page 11 exact figure (`101,211 tCO2e`). Minor unit string mix (`kt` vs `tCO2e`). |
| 2 | `emissions_metrics` | Renewable electricity share: `84%` (FY23) | `P010_T01` (p.10), `P_00041` (p.11) | Verified | **Exact** | Confirmed in Page 10 & Page 11 tables. |
| 3 | `emissions_metrics` | Avoided emissions enabled by Sims products: `12.4 million tonnes CO2e` (FY23) | `P_00052` (p.12) | Verified | **Exact** | Exact match to narrative ("more than 12.4 million tonnes"). |
| 4 | `emissions_metrics` | Avoided emissions from SLS ITAD: `0.8 million tonnes CO2e` (FY23) | `P_00052` (p.12) | Verified | **Exact** | Exact match to `P_00052`. |
| 5 | `climate_targets` | Reduce Scope 1 & 2 by `23%` by FY25 vs FY20 (met early at `32%`) | `P010_T01` (p.10), `P_00044` (p.11) | Verified | **Exact** | Exact match across table and text. |
| 6 | `climate_targets` | Achieve `100%` renewable electricity by `2025` (`84%` achieved FY23) | `P010_T01` (p.10), `P_00041` (p.11) | **Partial** | **Partial (citation split)** | Factually accurate; verifier caught that the second half of the `P_00041` quote actually continued in `P_00042` after a column break. |
| 7 | `climate_targets` | Sims Lifecycle Services carbon neutral by `2025` (`3,938t` CO2e, `45%` cut) | `P010_T01` (p.10) | Verified | **Exact** | Matches `P010_T01` row 5.3 and `P011_T01`. |
| 8 | `climate_targets` | Sims Limited carbon neutral by `2025` (`101.2kt` vs `147.9kt`) | `P010_T01` (p.10) | Verified | **Exact (source PDF typo)** | Faithfully extracted from Sims's own Page 10 row 5.4, which printed `2025` (Sims's Page 11 table clarifies `2030`). |
| 9 | `climate_targets` | All Sims Limited businesses carbon neutral by `2030` | `P011_T01` (p.11) | Verified | **Exact** | Exact match to Page 11 medium-term target row. |
| 10 | `climate_targets` | Achieve net zero emissions by `2050` | `P_00042` (p.11) | Verified | **Exact** | Exact match to `P_00042`. |
| 11 | `climate_targets` | Become carbon neutral by `2030` | `P_00024` (p.7) | Verified | **Partial (duplicate)** | Factually exact, but semantically duplicates item #9 across chunks due to different wording. |
| 12 | `climate_targets` | Scope 1 & 2 targets modeled with SBTi Tool v1.2 aligned to `1.5°C` | `P_00228` (p.30) | Verified | **Exact** | Exact match to Apex assurance statement. |
| 13 | `climate_risks` | Physical & transition climate risks over `2030 / 2050 / 2070` horizons | `P_00060` (p.13) | Verified | **Exact** | Exact match to `P_00060`. |
| 14 | `climate_risks` | Site-level risk dashboard: water stress, sea-level rise, temperature rise | `P_00061` (p.13) | Verified | **Exact** | Exact match to `P_00061`. |
| 15 | `governance` | CEO & ELT climate performance metrics and remuneration incentives | `P_00059` (p.13) | Verified | **Exact** | Exact match to `P_00059`. |
| 16 | `governance` | TCFD-aligned scenario analysis | `P_00060` (p.13) | Verified | **Exact** | Exact match to `P_00060`. |
| 17 | `governance` | Board engagement on climate topics during FY23 | `P_00059` (p.13) | Verified | **Exact** | Exact match to `P_00059`. |
| 18 | `governance` | Independent GHG & ESG assurance by Apex | `P_00234`, `P_00237` (p.31) | Verified | **Exact** | Exact match to assurance opinion. |
| 19 | `mitigation_actions` | Installation of advanced emissions controls on US shredders (`carbon_offsets`) | `P_00075` (p.14), `P_00079` (p.15) | Verified | **Stage 1 FP Cascade** | Grounded in text, but refers to local US/IL EPA VOC shredder controls (non-GHG) — a Stage 1 FP previously identified in Phase 10 error analysis, mis-tagged as `carbon_offsets`. |
| 20 | `mitigation_actions` | Circular economy use of ASR to produce olefins, hydrogen, industrial CO2 | `P_00087` (p.15) | Verified | **Partial (acronym slip)** | Substantive claim is exact, but LLM expanded `ASR` as "alternative steel scrap" instead of "automotive shredder residue" (ASR was not spelled out in `P_00087`). |
| 21 | `mitigation_actions` | Educational demonstration of renewable electricity & CO2 to students | `P_00190` (p.26) | Verified | **Exact (low materiality)** | Factually accurate summary of `P_00190`, though community education rather than operational decarbonization. |
| 22 | `summary.takeaway` | Scope 1 & 2 fell to `101.2 kt CO2e` (`32%` drop vs `147.9 kt` FY20) | `P010_T01`, `P_00044` | Verified | **Exact** | Fully verified numeric synthesis. |
| 23 | `summary.takeaway` | Renewable electricity reached `84%` in FY23 toward `100%` by 2025 | `P010_T01`, `P_00041` | Verified | **Exact** | Fully verified numeric synthesis. |
| 24 | `summary.takeaway` | Sims products avoided `>12.4 Mt CO2e` in FY23 | `P_00052` | Verified | **Exact** | Exact match. |
| 25 | `summary.takeaway` | SLS cut emissions `45%` to `3,938 t CO2e` toward 2025 carbon neutrality | `P010_T01` | Verified | **Exact** | Exact match (`45%` confirmed on p.11 `P011_T01`). |
| 26 | `summary.takeaway` | Interim Scope 1 & 2 targets align with `1.5°C` SBTi pathway | `P_00228` | Verified | **Exact** | Exact match. |
| 27 | `summary.takeaway` | New site-level climate risk dashboard covers water/sea-level/temp | `P_00061` | Verified | **Exact** | Exact match. |
| 28 | `summary.takeaway` | CEO & ELT remuneration includes climate performance metrics | `P_00059` | Verified | **Exact** | Exact match. |

---

## 3. Key Architectural Insights from Live Verification

1. **Why Hybrid Option 2 (Paragraphs + Positive-Page Tables) Matters:** Core quantitative disclosures (`101.2kt` FY23 Scope 1 & 2, `147.9kt` FY20 baseline, `84%` renewable electricity, `3,938t` SLS emissions, `2030` medium-term target) lived primarily inside **Page 10 & Page 11 tables** (`asx_sgm_2023_P010_T01`, `asx_sgm_2023_P011_T01`), while governance, TCFD scenarios, SBTi assurance, and avoided emissions lived in narrative paragraphs. Combining both while scanning only `13/32` climate-positive pages achieved **`79.73%` net word reduction** with **zero missed headline metrics**.
2. **Value of Climate-Signal Filtering on Mixed ESG Pages:** Page 10 contained 3 parallel KPI tables (Climate/Circular Economy, Safety/DEI/Ethics, Community/EBIT). Tightening `min_climate_signal_hits=1` with climate-only keywords pruned all 3 non-climate tables (`511` words of safety/HR/empty-label noise) before the LLM call.
3. **Value of Deterministic Evidence Verification:** The verifier achieved `100%` exact `(source_id, page)` validation with `0` fabricated numbers and successfully surfaced the single cross-paragraph split (`P_00041` → `P_00042`) for human review.
4. **Honest Error Propagation Finding:** Stage 1 false positives on local EPA air-pollutant controls (`P_00075`, `P_00079`) propagated cleanly into Stage 2 item #19, confirming why Stage 1 precision on local-vs-GHG pollutants matters in a two-stage pipeline.
