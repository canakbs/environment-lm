#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CONFIG="${CONFIG_FILE:-configs/dapt_distilroberta.yaml}"
LABELS="${LABELS_CSV:-data/annotations/labels.csv}"
SPLITS="${SPLITS_JSON:-data/splits/splits.json}"
CORPUS="${DAPT_CORPUS:-data/processed/train_unlabeled_dapt.parquet}"
STAGE="${1:-all}"
GPU_ID="${CUDA_VISIBLE_DEVICES:-0}"
DAPT_BEST_MODEL="${DAPT_BEST_MODEL:-artifacts/E5_dapt_mlm/seed_42/best_model}"

# Configurable sweep / multi-seed / ablation knobs
SWEEP_EXPERIMENTS="${SWEEP_EXPERIMENTS:-E5b E5a E3 E4}"
SWEEP_LRS="${SWEEP_LRS:-1e-5 2e-5 3e-5}"
SWEEP_EPOCHS="${SWEEP_EPOCHS:-5}"
ALLOW_E4_FAILURE="${ALLOW_E4_FAILURE:-1}"

# Space-separated EXPERIMENT:LR specs for 3-seed confirmation, e.g. "E5b:3e-5 E5a:2e-5 E3:3e-5"
FINAL_SPECS="${FINAL_SPECS:-E5b:2e-5 E5a:2e-5 E3:2e-5}"
FINAL_SEEDS="${FINAL_SEEDS:-42 123 2025}"
FINAL_EPOCHS="${FINAL_EPOCHS:-5}"

ABLATION_EXPERIMENT="${ABLATION_EXPERIMENT:-E5b}"
ABLATION_LR="${ABLATION_LR:-2e-5}"
ABLATION_MAX_LENGTH="${ABLATION_MAX_LENGTH:-256}"
ABLATION_SEEDS="${ABLATION_SEEDS:-42 123 2025}"
ABLATION_EPOCHS="${ABLATION_EPOCHS:-5}"

case "$STAGE" in
  dapt|models|e4|lr_sweep|multiseed|ablation|summarize|all) ;;
  *)
    echo "Usage: $0 [dapt|models|e4|lr_sweep|multiseed|ablation|summarize|all]" >&2
    exit 2
    ;;
esac

if [[ "$STAGE" != "summarize" ]]; then
  for input_file in "$LABELS" "$SPLITS"; do
    if [[ ! -f "$input_file" ]]; then
      echo "Required private training input is missing: $input_file" >&2
      exit 1
    fi
  done
fi

if [[ "$STAGE" == "dapt" || "$STAGE" == "all" ]]; then
  if [[ ! -f "$CORPUS" ]]; then
    echo "Train-only DAPT corpus is missing: $CORPUS" >&2
    exit 1
  fi
fi

run_dapt() {
  echo "=== [Stage: dapt] Train-only Mini-DAPT MLM (distilroberta-base) ==="
  CUDA_VISIBLE_DEVICES="$GPU_ID" python -m climatescope.training.train_dapt_mlm \
    --config "$CONFIG" \
    --corpus "$CORPUS" \
    --skip-if-exists
}

run_one_classifier() {
  local experiment="$1"
  local seed="$2"
  local lr="${3:-}"
  local run_tag="${4:-}"
  local epochs="${5:-}"
  local max_len="${6:-}"

  local cmd=(
    python -m climatescope.training.train_transformer
    --config "$CONFIG"
    --experiment "$experiment"
    --seed "$seed"
    --labels "$LABELS"
    --splits "$SPLITS"
    --skip-if-exists
  )
  if [[ "$experiment" == "E5b" && -d "$DAPT_BEST_MODEL" ]]; then
    cmd+=(--init-model-path "$DAPT_BEST_MODEL")
  fi
  if [[ -n "$lr" ]]; then
    cmd+=(--learning-rate "$lr")
  fi
  if [[ -n "$run_tag" ]]; then
    cmd+=(--run-tag "$run_tag")
  fi
  if [[ -n "$epochs" ]]; then
    cmd+=(--num-train-epochs "$epochs")
  fi
  if [[ -n "$max_len" ]]; then
    cmd+=(--max-length "$max_len")
  fi

  echo ">>> Running: ${cmd[*]}"
  if CUDA_VISIBLE_DEVICES="$GPU_ID" "${cmd[@]}"; then
    return 0
  else
    local status=$?
    if [[ "$experiment" == "E4" && "$ALLOW_E4_FAILURE" == "1" ]]; then
      echo "WARNING: E4 (DeBERTa-v3-base) exited with status $status; continuing because ALLOW_E4_FAILURE=1." >&2
      return 0
    fi
    return "$status"
  fi
}

require_dapt_checkpoint() {
  if [[ ! -d "$DAPT_BEST_MODEL" ]]; then
    echo "Mini-DAPT checkpoint missing at $DAPT_BEST_MODEL; run '$0 dapt' first." >&2
    return 1
  fi
}

run_models() {
  require_dapt_checkpoint
  echo "=== [Stage: models] Single-seed (42) sequential matrix (E3, E4, E5a, E5b) ==="
  for exp in E3 E4 E5a E5b; do
    run_one_classifier "$exp" 42
  done
}

run_e4() {
  echo "=== [Stage: e4] Standalone FP32 DeBERTa-v3-base (seed=42) ==="
  ALLOW_E4_FAILURE=0 run_one_classifier E4 42
}

run_lr_sweep() {
  if [[ " $SWEEP_EXPERIMENTS " == *" E5b "* ]]; then
    require_dapt_checkpoint
  fi
  echo "=== [Stage: lr_sweep] Validation LR sweep ($SWEEP_LRS) on ($SWEEP_EXPERIMENTS) ==="
  for exp in $SWEEP_EXPERIMENTS; do
    for lr in $SWEEP_LRS; do
      local tag="lr_${lr}"
      if [[ "$SWEEP_EPOCHS" != "5" ]]; then
        tag="lr_${lr}_ep${SWEEP_EPOCHS}"
      fi
      run_one_classifier "$exp" 42 "$lr" "$tag" "$SWEEP_EPOCHS" 512
    done
  done
}

run_multiseed() {
  if [[ " $FINAL_SPECS " == *" E5b:"* ]]; then
    require_dapt_checkpoint
  fi
  echo "=== [Stage: multiseed] 3-seed confirmation ($FINAL_SEEDS) for ($FINAL_SPECS) ==="
  for spec in $FINAL_SPECS; do
    local exp="${spec%%:*}"
    local lr="${spec#*:}"
    local tag="lr_${lr}"
    if [[ "$FINAL_EPOCHS" != "5" ]]; then
      tag="lr_${lr}_ep${FINAL_EPOCHS}"
    fi
    for seed in $FINAL_SEEDS; do
      run_one_classifier "$exp" "$seed" "$lr" "$tag" "$FINAL_EPOCHS" 512
    done
  done
}

run_ablation() {
  if [[ "$ABLATION_EXPERIMENT" == "E5b" ]]; then
    require_dapt_checkpoint
  fi
  echo "=== [Stage: ablation] max_length=$ABLATION_MAX_LENGTH ablation on $ABLATION_EXPERIMENT (lr=$ABLATION_LR) ==="
  local tag="lr_${ABLATION_LR}_maxlen_${ABLATION_MAX_LENGTH}"
  for seed in $ABLATION_SEEDS; do
    run_one_classifier "$ABLATION_EXPERIMENT" "$seed" "$ABLATION_LR" "$tag" "$ABLATION_EPOCHS" "$ABLATION_MAX_LENGTH"
  done
}

run_summarize() {
  echo "=== [Stage: summarize] Generating Phase 9 validation summary ==="
  python -m climatescope.training.summarize_phase9
}

case "$STAGE" in
  dapt)
    run_dapt
    ;;
  models)
    run_models
    ;;
  e4)
    run_e4
    ;;
  lr_sweep)
    run_lr_sweep
    run_summarize
    ;;
  multiseed)
    run_multiseed
    run_summarize
    ;;
  ablation)
    run_ablation
    run_summarize
    ;;
  summarize)
    run_summarize
    ;;
  all)
    run_dapt
    run_models
    run_lr_sweep
    run_summarize
    ;;
esac
