#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CONFIG="${CONFIG_FILE:-configs/dapt_distilroberta.yaml}"
LABELS="${LABELS_CSV:-data/annotations/labels.csv}"
SPLITS="${SPLITS_JSON:-data/splits/splits.json}"
CORPUS="${DAPT_CORPUS:-data/processed/train_unlabeled_dapt.parquet}"
DAPT_BEST_MODEL="${DAPT_BEST_MODEL:-artifacts/E5_dapt_mlm/seed_42/best_model}"
GPU_ID="${CUDA_VISIBLE_DEVICES:-0}"
STAGE="${1:-all}"

case "$STAGE" in
  train_final|eval_test|latency_gpu|error_and_report|all) ;;
  *)
    echo "Usage: $0 [train_final|eval_test|latency_gpu|error_and_report|all]" >&2
    exit 2
    ;;
esac

for input_file in "$LABELS" "$SPLITS"; do
  if [[ ! -f "$input_file" ]]; then
    echo "Required private dataset input is missing: $input_file" >&2
    exit 1
  fi
done

exp_id_for() {
  case "$1" in
    E3)  echo "E3_climatebert_f" ;;
    E4)  echo "E4_deberta_v3_base" ;;
    E5a) echo "E5a_distilroberta_no_dapt" ;;
    E5b) echo "E5b_distilroberta_own_dapt" ;;
    *)   echo "Unknown experiment: $1" >&2; exit 2 ;;
  esac
}

train_one() {
  local exp="$1"
  local seed="$2"
  local lr="$3"
  local tag="$4"
  local max_len="$5"
  local exp_id
  exp_id="$(exp_id_for "$exp")"
  local best_model_dir="artifacts/${exp_id}/${tag}/seed_${seed}/best_model"

  if [[ -d "$best_model_dir" ]]; then
    echo ">>> Skipping $exp (tag=$tag, seed=$seed): best_model already exists at $best_model_dir"
    return 0
  fi

  local cmd=(
    python -m climatescope.training.train_transformer
    --config "$CONFIG"
    --experiment "$exp"
    --seed "$seed"
    --labels "$LABELS"
    --splits "$SPLITS"
    --learning-rate "$lr"
    --run-tag "$tag"
    --num-train-epochs 8
    --max-length "$max_len"
    --metrics-path "artifacts/phase10_retrain_logs/${exp_id}/${tag}/seed_${seed}/val_metrics.json"
    --no-benchmark-update
  )
  if [[ "$exp" == "E5b" ]]; then
    cmd+=(--init-model-path "$DAPT_BEST_MODEL")
  fi
  echo ">>> Training locked Phase 9 config: ${cmd[*]}"
  CUDA_VISIBLE_DEVICES="$GPU_ID" "${cmd[@]}"
}

run_train_final() {
  echo "=== [Phase 10 | Stage 1] Re-training locked Phase 9 winning configs (no test access) ==="
  if [[ ! -f "$CORPUS" ]]; then
    echo "Train-only DAPT corpus is missing: $CORPUS" >&2
    exit 1
  fi

  # 1. Train-only Mini-DAPT MLM (needed to initialize E5b)
  if [[ -d "$DAPT_BEST_MODEL" ]]; then
    echo ">>> Skipping Mini-DAPT: best_model already exists at $DAPT_BEST_MODEL"
  else
    CUDA_VISIBLE_DEVICES="$GPU_ID" python -m climatescope.training.train_dapt_mlm \
      --config "$CONFIG" \
      --corpus "$CORPUS" \
      --metrics-path "artifacts/phase10_retrain_logs/E5_dapt_mlm/seed_42/mlm_metrics.json"
  fi

  # 2. Winning model: E3 ClimateBERT-F @ lr=3e-5, max_length=256 (3 seeds: 42, 123, 2025)
  for seed in 42 123 2025; do
    train_one E3 "$seed" 3e-5 "lr_3e-5_maxlen_256" 256
  done

  # 3. Comparison models (seed=42, locked Phase 9 best validation LR, max_length=512)
  train_one E3  42 3e-5 "lr_3e-5" 512
  train_one E5a 42 3e-5 "lr_3e-5" 512
  train_one E5b 42 3e-5 "lr_3e-5" 512
  train_one E4  42 2e-5 "lr_2e-5" 512
}

run_eval_test() {
  echo "=== [Phase 10 | Stage 2] Single-shot sacred test (n=180) + external human test (n=400) ==="

  # E1: TF-IDF + LogReg (deterministic train/val fit if artifact not present)
  python -m climatescope.evaluation.benchmark \
    --model-type sklearn \
    --seed 42 \
    --train-e1-if-missing \
    --eval-external

  # E2: Zero-Shot ClimateBERT detector
  CUDA_VISIBLE_DEVICES="$GPU_ID" python -m climatescope.evaluation.benchmark \
    --model-type hf_zeroshot \
    --seed 42 \
    --max-length 512 \
    --eval-external

  # E3 winning model (max_length=256): 3 seeds on sacred test (+ external human test on seed 42)
  CUDA_VISIBLE_DEVICES="$GPU_ID" python -m climatescope.evaluation.benchmark \
    --model-type hf_checkpoint \
    --experiment-key E3 \
    --run-tag lr_3e-5_maxlen_256 \
    --seed 42 \
    --model-path artifacts/E3_climatebert_f/lr_3e-5_maxlen_256/seed_42/best_model \
    --max-length 256 \
    --eval-external

  for seed in 123 2025; do
    CUDA_VISIBLE_DEVICES="$GPU_ID" python -m climatescope.evaluation.benchmark \
      --model-type hf_checkpoint \
      --experiment-key E3 \
      --run-tag lr_3e-5_maxlen_256 \
      --seed "$seed" \
      --model-path "artifacts/E3_climatebert_f/lr_3e-5_maxlen_256/seed_${seed}/best_model" \
      --max-length 256
  done

  # E3 @ max_length=512 (context length ablation on test)
  CUDA_VISIBLE_DEVICES="$GPU_ID" python -m climatescope.evaluation.benchmark \
    --model-type hf_checkpoint \
    --experiment-key E3 \
    --run-tag lr_3e-5 \
    --seed 42 \
    --model-path artifacts/E3_climatebert_f/lr_3e-5/seed_42/best_model \
    --max-length 512 \
    --eval-external

  # E5a (distilroberta-base No-DAPT)
  CUDA_VISIBLE_DEVICES="$GPU_ID" python -m climatescope.evaluation.benchmark \
    --model-type hf_checkpoint \
    --experiment-key E5a \
    --run-tag lr_3e-5 \
    --seed 42 \
    --model-path artifacts/E5a_distilroberta_no_dapt/lr_3e-5/seed_42/best_model \
    --max-length 512 \
    --eval-external

  # E5b (distilroberta-base + Own Mini-DAPT)
  CUDA_VISIBLE_DEVICES="$GPU_ID" python -m climatescope.evaluation.benchmark \
    --model-type hf_checkpoint \
    --experiment-key E5b \
    --run-tag lr_3e-5 \
    --seed 42 \
    --model-path artifacts/E5b_distilroberta_own_dapt/lr_3e-5/seed_42/best_model \
    --max-length 512 \
    --eval-external

  # E4 (DeBERTa-v3-base)
  CUDA_VISIBLE_DEVICES="$GPU_ID" python -m climatescope.evaluation.benchmark \
    --model-type hf_checkpoint \
    --experiment-key E4 \
    --run-tag lr_2e-5 \
    --seed 42 \
    --model-path artifacts/E4_deberta_v3_base/lr_2e-5/seed_42/best_model \
    --max-length 512 \
    --eval-external

  python -m climatescope.evaluation.benchmark --summarize-only
}

run_latency_gpu() {
  echo "=== [Phase 10 | Stage 3] GPU Latency & Throughput Benchmark (CUDA) ==="

  CUDA_VISIBLE_DEVICES="$GPU_ID" python -m climatescope.evaluation.latency \
    --model-type hf_checkpoint --experiment-key E3 --run-tag lr_3e-5_maxlen_256 \
    --model-path artifacts/E3_climatebert_f/lr_3e-5_maxlen_256/seed_42/best_model \
    --max-length 256 --batch-size 16 --device cuda

  CUDA_VISIBLE_DEVICES="$GPU_ID" python -m climatescope.evaluation.latency \
    --model-type hf_checkpoint --experiment-key E3 --run-tag lr_3e-5 \
    --model-path artifacts/E3_climatebert_f/lr_3e-5/seed_42/best_model \
    --max-length 512 --batch-size 16 --device cuda

  CUDA_VISIBLE_DEVICES="$GPU_ID" python -m climatescope.evaluation.latency \
    --model-type hf_checkpoint --experiment-key E5a --run-tag lr_3e-5 \
    --model-path artifacts/E5a_distilroberta_no_dapt/lr_3e-5/seed_42/best_model \
    --max-length 512 --batch-size 16 --device cuda

  CUDA_VISIBLE_DEVICES="$GPU_ID" python -m climatescope.evaluation.latency \
    --model-type hf_checkpoint --experiment-key E5b --run-tag lr_3e-5 \
    --model-path artifacts/E5b_distilroberta_own_dapt/lr_3e-5/seed_42/best_model \
    --max-length 512 --batch-size 16 --device cuda

  CUDA_VISIBLE_DEVICES="$GPU_ID" python -m climatescope.evaluation.latency \
    --model-type hf_checkpoint --experiment-key E4 --run-tag lr_2e-5 \
    --model-path artifacts/E4_deberta_v3_base/lr_2e-5/seed_42/best_model \
    --max-length 512 --batch-size 16 --device cuda

  CUDA_VISIBLE_DEVICES="$GPU_ID" python -m climatescope.evaluation.latency \
    --model-type hf_zeroshot --max-length 512 --batch-size 16 --device cuda
}

run_error_and_report() {
  echo "=== [Phase 10 | Stage 4] Error Analysis & Programmatic Evaluation Report ==="

  python -m climatescope.evaluation.error_analysis \
    --primary-preds artifacts/predictions/E3_climatebert_f__lr_3e-5_maxlen_256_seed_42_test_preds.csv \
    --preds-dir artifacts/predictions \
    --max-length-hint 256

  python -m climatescope.evaluation.report
}

case "$STAGE" in
  train_final)
    run_train_final
    ;;
  eval_test)
    run_eval_test
    ;;
  latency_gpu)
    run_latency_gpu
    ;;
  error_and_report)
    run_error_and_report
    ;;
  all)
    run_train_final
    run_eval_test
    run_latency_gpu
    run_error_and_report
    ;;
esac
