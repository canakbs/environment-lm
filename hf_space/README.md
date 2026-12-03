---
title: ClimateScope
emoji: 🌍
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
short_description: Two-stage ESG climate classifier & verified LLM extractor
pinned: false
---

# ClimateScope — Two-Stage Corporate ESG Climate Analyzer

- **Stage 1 (ZeroGPU):** Fine-tuned FP32 [`canakbs0/climatescope-climatebert-f-256`](https://huggingface.co/canakbs0/climatescope-climatebert-f-256) (`E3@256`, `Macro F1 = 0.9275 ± 0.0045` on unseen companies, ~78–82% word reduction).
- **Stage 2 (CPU + Groq API):** Selective Markdown table extraction on Stage 1 climate-positive pages only + Pydantic-validated structured climate extraction (`openai/gpt-oss-120b`) + deterministic `(source_id, page, quote)` verification.
- **Source Repository:** [github.com/canakbs/environment-lm](https://github.com/canakbs/environment-lm)
