# Phase 5 Unified Annotation Summary

- **Total Labeled Paragraphs:** `750` (`12` companies across `7` sectors, 100% `para_type == body`)
- **Overall Class Balance:** `223` Climate (`29.7%`) | `527` Not Climate (`70.3%`)
- **Labeling Architecture:** Flagship Groq LLM distillation (`openai/gpt-oss-120b`) on Train (`452`) + Dual-LLM cross-family consensus (`openai/gpt-oss-120b` + `qwen/qwen3.8-27b`) on Val/Test (`286/298` unanimous = `96.0%`, `12` guideline-adjudicated).

## Split Overview

| Split | Companies | Sectors | Total | Positives (1) | Negatives (0) | Positive Rate |
|---|---:|---:|---:|---:|---:|---:|
| `train` | 8 | 6 | **452** | **131** | 321 | 29.0% |
| `val` | 2 | 2 | **118** | **49** | 69 | 41.5% |
| `test` | 2 | 2 | **180** | **43** | 137 | 23.9% |

## Per-Company Breakdown

| Split | Company | Sector | Stratum | Total | Positives (1) | Positive Rate |
|---|---|---|---|---:|---:|---:|
| `train` | Google (Alphabet) | Technology | `hybrid` | 59 | 38 | 64.4% |
| `train` | Woodside Energy | Energy | `hybrid` | 59 | 25 | 42.4% |
| `train` | Whitehaven Coal | Energy | `hybrid` | 59 | 23 | 39.0% |
| `train` | Danone | Consumer Staples | `hybrid` | 59 | 15 | 25.4% |
| `train` | Bayer AG | Healthcare | `hybrid` | 59 | 14 | 23.7% |
| `train` | Northern Oil and Gas | Energy | `hybrid` | 59 | 12 | 20.3% |
| `train` | Lanthanein Resources | Materials | `hybrid` | 39 | 3 | 7.7% |
| `train` | RWE AG | Utilities | `hybrid` | 59 | 1 | 1.7% |
| `val` | Phillips 66 | Energy | `hybrid` | 59 | 25 | 42.4% |
| `val` | Triple Flag Precious Metals | Materials | `hybrid` | 59 | 24 | 40.7% |
| `test` | Shell plc | Energy | `unbiased_random` | 90 | 30 | 33.3% |
| `test` | Sims Limited | Industrials | `unbiased_random` | 90 | 13 | 14.4% |
