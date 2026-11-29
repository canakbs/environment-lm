# ClimateScope Annotation Guideline

> **Version:** 1.0 (Phase 4)  
> **Task:** Binary paragraph-level classification of English corporate sustainability, ESG, and annual reports.  
> **Labels:** `1` = **Climate-Related** | `0` = **Not Climate-Related** | `skip` = **Unresolvable / Corrupted / Ambiguous (for later review)**

---

## 1. Task Purpose & Scope Alignment

ClimateScope uses a two-stage pipeline:
1. **Stage 1 (Classifier):** Identifies paragraphs that contain substantive **climate-related** information.
2. **Stage 2 (LLM Extraction):** Consumes only Stage 1 climate-positive paragraphs (plus selective tables from those pages) to extract structured emissions targets, transition plans, and climate risks.

To ensure high annotator consistency (intra-annotator Cohen's $\kappa$) and an apples-to-apples benchmark against **ClimateBERT** (`climatebert/distilroberta-base-climate-detector`) and **TCFD / ISSB IFRS S2** climate disclosure frameworks, our label boundary is **strictly climate-only** — **not** general sustainability or broad environmental protection.

---

## 2. Core Decision Rule

Ask one primary question for every paragraph:

> **Does this paragraph directly discuss climate change, greenhouse gas (GHG) emissions, climate mitigation/adaptation, decarbonization, energy transition tied to emissions/climate goals, or physical/transition climate risks?**

- If **YES** $\rightarrow$ Label **`1` (Climate-Related)**.
- If **NO** (even if it discusses general environmental topics, ESG governance, or broad "sustainability") $\rightarrow$ Label **`0` (Not Climate-Related)**.

**Context rule:** Judge each paragraph **strictly on the text shown**. Do not assume a paragraph is climate-related solely because it comes from an energy company or a sustainability report.

---

## 3. Label `1` — Climate-Related (Include)

Assign **`1`** when the paragraph contains substantive discussion of any of the following:

1. **Greenhouse Gas (GHG) Emissions & Accounting**
   - $\text{CO}_2$, $\text{CO}_2\text{e}$, methane ($\text{CH}_4$), nitrous oxide ($\text{N}_2\text{O}$), fluorinated gases (HFCs, PFCs, $\text{SF}_6$).
   - Scope 1, Scope 2 (location- or market-based), Scope 3 (value chain) emissions, carbon footprint, carbon intensity, GHG inventories, emissions verification/assurance.
   - Methane leak detection/repair (LDAR), routine flaring/venting reduction explicitly tied to GHG/methane emissions.
2. **Net-Zero, Decarbonization & Climate Targets**
   - Net-zero commitments, carbon neutrality, science-based targets (SBTi), Paris Agreement alignment ($1.5^\circ\text{C}$ / well-below $2^\circ\text{C}$ pathways), interim emissions reduction targets, decarbonization roadmaps.
   - Carbon capture, utilization, and storage (CCS/CCUS), direct air capture (DAC), carbon credits, carbon offsets, nature-based carbon removal/sequestration, internal carbon pricing, carbon taxes, emissions trading systems (ETS).
3. **Energy Transition & Low-Carbon Technologies (Climate-Linked)**
   - Renewable energy procurement (PPAs, solar, wind, geothermal, 24/7 carbon-free energy), electrification of fleets/operations, green hydrogen, biofuels/sustainable aviation fuel (SAF), energy efficiency programs **when linked to emissions reduction, carbon intensity, clean/carbon-free energy transition, or climate goals**.
4. **Physical & Transition Climate Risks and Resilience**
   - Physical climate risks: extreme weather events, sea-level rise, heatwaves, wildfires, floods, droughts, water stress **explicitly linked to climate change**.
   - Transition climate risks & opportunities: climate policy/regulation, carbon border adjustments (CBAM), stranded asset risk, climate scenario analysis (IEA NZE, IPCC SSP/RCP), climate adaptation/resilience planning.
5. **Climate Governance, Strategy & Reporting Frameworks**
   - Board or executive oversight **specifically of climate risks/targets**, executive pay linked to GHG/climate KPIs, TCFD, ISSB IFRS S2, CDP Climate Change disclosures, climate lobbying/policy advocacy.

---

## 4. Label `0` — Not Climate-Related (Exclude)

Assign **`0`** when the paragraph discusses any of the following **without** an explicit link to climate change or GHG emissions:

1. **Non-Climate Environmental Topics**
   - **Water stewardship & wastewater:** Freshwater consumption, water replenishment, watershed restoration, effluent discharge (unless explicitly linked to *climate-induced* water stress/drought).
   - **Waste, circular economy & packaging:** Recycling programs, plastic packaging reduction, landfill diversion, metal scrap/shredder residue (ASR), mining tailings management (unless explicitly quantifying GHG/methane reduction or embodied carbon).
   - **Biodiversity, land & nature:** Habitat restoration, deforestation-free sourcing, flora/fauna surveys, soil health, mine rehabilitation (unless explicitly framed as carbon sequestration, carbon credits, or climate mitigation/adaptation).
   - **Local air, noise & chemical pollutants:** Criteria air pollutants ($\text{NO}_x$, $\text{SO}_x$, particulate matter $\text{PM}_{2.5}/\text{PM}_{10}$, VOCs), oil/chemical spills, hazardous materials, dust, noise — **these are local pollution, NOT greenhouse gases**, unless the paragraph also discusses GHG/methane/climate.
2. **Generic Sustainability / ESG Boilerplate**
   - Broad mission statements ("ESG performance is integral to our strategy", "This report summarizes our 2023 sustainability approach") that do not mention climate, emissions, decarbonization, or energy transition.
   - General Health, Safety & Environment (HSE) audit summaries mentioning "emissions into the air, wastewater, and waste handling" generically without GHG/climate specificity.
3. **Routine Fossil Fuel / Industrial / Utility Operations**
   - Standard operational descriptions of oil, gas, LNG, coal, mining, refining, or power generation (reserves, production volumes, thermal coal calorific value, pipeline transport, glossary definitions of "upstream/downstream") that do **not** mention climate, GHG emissions, or energy transition.
4. **Social, Governance & Financial Content**
   - Diversity/equity/inclusion (DEI), workplace safety (TRIR/LTIF), human rights, Indigenous/community relations, supply-chain labor audits, ethics/anti-corruption, cybersecurity, data privacy, general board composition, financial results, dividends, or tax reporting.

---

## 5. Edge-Case Decision Table (Grounded in Our 7 Sectors)

| # | Sector | Scenario / Representative Example | Label | Rationale |
|---|---|---|:---:|---|
| 1 | **Energy** | *"Since 2018, we reduced our criteria air pollutants ($\text{NO}_x$, $\text{SO}_x$, particulate matter, and VOCs) by 27% across our refining assets."* | **`0`** | Local air pollutants, not greenhouse gases or climate change. |
| 2 | **Energy** | *"We deployed optical gas imaging across our upstream basins to cut routine flaring and reduce Scope 1 methane intensity by 40%."* | **`1`** | Methane ($\text{CH}_4$) and Scope 1 emissions are core GHG mitigation. |
| 3 | **Energy** | *"Our thermal coal has high calorific value, low ash, and low sulfur, improving power plant combustion efficiency and lowering particulate output."* | **`0`** | Mentions coal quality and particulates, not $\text{CO}_2$/GHG or climate. *(If it explicitly states "lower $\text{CO}_2$ emissions per MWh", label **`1`**.)* |
| 4 | **Energy** | *"Upstream refers to exploring for, developing, producing, and transporting crude oil and natural gas by pipeline or marine vessel."* | **`0`** | Neutral industry/operational description with no climate framing. |
| 5 | **Energy** | *"We target net-zero Scope 1 and 2 emissions by 2050 and a 20% reduction in the net carbon intensity of energy products sold by 2030."* | **`1`** | Explicit net-zero, Scope 1/2, and carbon intensity targets. |
| 6 | **Technology** | *"Our water stewardship projects replenished 18% of freshwater consumed across our data centers and offices in 2023."* | **`0`** | Freshwater management without an explicit link to climate change. |
| 7 | **Technology** | *"We signed a 500 MW solar PPA adding clean electricity to the regional grid as part of our 24/7 carbon-free energy goal."* | **`1`** | Clean/renewable energy transition explicitly tied to carbon-free energy. |
| 8 | **Technology** | *"We expect all suppliers to calculate their product carbon footprint and set public GHG reduction targets."* | **`1`** | Supply-chain (Scope 3) carbon footprint and GHG targets. |
| 9 | **Healthcare** | *"We signed agreements to purchase high-integrity carbon credits supporting the protection of standing rainforests."* | **`1`** | Explicitly framed around carbon credits / climate mitigation (not just forest conservation). |
| 10 | **Healthcare** | *"Global HSE audits cover environmental compliance including emissions to air, wastewater discharge, and hazardous waste handling."* | **`0`** | Generic HSE regulatory compliance boilerplate; "emissions to air" is not specified as GHG/climate. |
| 11 | **Industrials** | *"Shredding operations generated 1.1M tonnes of automotive shredder residue (ASR) sent to landfill; we invest in sorting tech to reduce disposal costs."* | **`0`** | Solid waste and landfill cost reduction with no GHG/methane/climate claim. |
| 12 | **Industrials** | *"Recycling scrap metal avoids virgin steelmaking and prevented 12.4 million tonnes of $\text{CO}_2\text{e}$ emissions across our customer value chain."* | **`1`** | Circularity explicitly linked to avoided $\text{CO}_2\text{e}$ emissions. |
| 13 | **Materials** | *"Tailings management is essential to safe metal production and preventing negative environmental impacts on local waterways and communities."* | **`0`** | Mining waste and local environmental protection, not climate change. |
| 14 | **Materials** | *"We conducted physical climate risk modeling under IPCC RCP 4.5 and 8.5 scenarios to assess drought and flood exposure at our mine sites."* | **`1`** | Physical climate risk and IPCC scenario analysis. |
| 15 | **Consumer Staples** | *"We are transitioning to 100% recyclable or reusable plastic packaging across our dairy and beverage portfolio by 2025."* | **`0`** | Packaging/plastic waste without mention of carbon footprint or GHG emissions. |
| 16 | **Consumer Staples** | *"Regenerative agriculture practices with partner farms aim to sequester soil carbon and lower Scope 3 FLAG emissions from milk production."* | **`1`** | Soil carbon sequestration and Scope 3 GHG reduction. |
| 17 | **Utilities** | *"We are expanding offshore wind and battery storage capacity while phasing out coal-fired generation by 2030 to support our decarbonization pathway."* | **`1`** | Renewable expansion, coal phase-out, and decarbonization. |
| 18 | **Any Sector** | *"This report provides an annual overview of our sustainability approach and ESG governance for FY2023."* | **`0`** | Generic ESG boilerplate with zero climate substance. |

---

## 6. Tricky Boundary Rules (Tie-Breakers)

When a paragraph feels borderline, apply these tie-breakers consistently:

1. **Energy efficiency / renewable energy without explicit "climate" words:**
   - Mentioning **solar, wind, geothermal, green hydrogen, clean energy, renewable electricity, or grid decarbonization** $\rightarrow$ **`1`** (core energy-transition mitigation even if the literal word "climate" is absent).
   - Mentioning generic **"energy savings" or "fuel efficiency"** strictly as a financial/cost-cutting or operational engineering metric with zero mention of clean energy, renewables, emissions, or climate $\rightarrow$ **`0`**.
2. **Mixed-topic paragraphs (Climate + Other ESG):**
   - If a paragraph lists multiple ESG topics (e.g., safety, diversity, and a concrete sentence on reducing Scope 1/2 emissions by 30% or aligning with TCFD), label **`1`** — Stage 1 is a **high-recall gatekeeper**, so substantive climate content should not be dropped just because it shares a paragraph with other topics.
   - Exception: A bare topic list with zero substance (e.g., *"Our material topics include climate, biodiversity, ethics, and employee well-being"*) $\rightarrow$ **`0`** (mention-only TOC/boilerplate without substantive climate disclosure).
3. **Nature, water, and agriculture:**
   - Default to **`0`** unless the paragraph explicitly connects the activity to **GHG emissions, carbon sequestration/credits, methane, global warming, or climate change/adaptation/resilience**.
4. **Urban heat / extreme weather:**
   - Extreme weather or heat mitigation framed around **climate change, climate resilience, or rising global temperatures** $\rightarrow$ **`1`**.
   - Generic building insulation, cooling equipment maintenance, or routine weather disruptions without climate framing $\rightarrow$ **`0`**.
5. **When to use `skip`:**
   - Use `skip` **sparingly** (< 2% of items): only for severely garbled/truncated extraction artifacts or genuinely unresolvable sentences where context is completely missing. Review all `skip` items at the end of annotation; resolved items become `1` or `0`, and unresolvable artifacts are documented and excluded from training/evaluation.

---

## 7. Blind Annotation Protocol & Quality Assurance

- **Blind labeling:** Annotations are collected with `climatescope.annotation.labeler_cli`, which hides model predictions, keyword-match metadata, and (by default) company names to prevent confirmation bias and company-level stereotyping.
- **Checkpoint audit:** After labeling the first ~300 paragraphs, review any edge-case notes (`note` field) to verify rule consistency before finishing the remaining batch.
- **Intra-annotator agreement (Phase 5):** After a cooling-off period of at least 2–3 days, re-label a random **10% subset** blindly (without viewing prior labels) and compute **Cohen's $\kappa$** via `climatescope.annotation.agreement`.
  - Target: $\kappa \ge 0.80$ (substantial-to-almost-perfect agreement).
  - If $\kappa < 0.75$: inspect disagreements, refine the ambiguous tie-breaker rules in this document (incrementing version), and reconcile inconsistent labels before locking splits.
