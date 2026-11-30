#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
CONFIG="${CONFIG_FILE:-configs/dapt_distilroberta.yaml}"
LABELS="${LABELS_CSV:-data/annotations/labels.csv}"
SPLITS="${SPLITS_JSON:-data/splits/splits.json}"
CORPUS="${DAPT_CORPUS:-data/processed/train_unlabeled_dapt.parquet}"
STAGE="${1:-all}"
LOG_DIR="${LOG_DIR:-${TMPDIR:-/tmp}/climatescope_logs}"

if [[ "$STAGE" != "dapt" && "$STAGE" != "models" && "$STAGE" != "all" ]]; then
  echo "Usage: $0 [dapt|models|all]" >&2
  exit 2
fi

for input_file in "$LABELS" "$SPLITS"; do
  if [[ ! -f "$input_file" ]]; then
    echo "Required private training input is missing: $input_file" >&2
    exit 1
  fi
done
if [[ "$STAGE" == "dapt" || "$STAGE" == "all" ]]; then
  if [[ ! -f "$CORPUS" ]]; then
    echo "Train-only DAPT corpus is missing: $CORPUS" >&2
    exit 1
  fi
fi
mkdir -p "$LOG_DIR"

run_dapt() {
  python -m climatescope.training.train_dapt_mlm \
    --config "$CONFIG" --corpus "$CORPUS"
}

run_model() {
  local experiment="$1"
  python -m climatescope.training.train_transformer \
    --config "$CONFIG" \
    --experiment "$experiment" \
    --labels "$LABELS" \
    --splits "$SPLITS"
}

run_pair() {
  local first="$1"
  local second="$2"
  if python -c "import torch,sys; sys.exit(0 if torch.cuda.device_count() >= 2 else 1)"; then
    local first_log="$LOG_DIR/${first}.log"
    local second_log="$LOG_DIR/${second}.log"
    CUDA_VISIBLE_DEVICES=0 run_model "$first" >"$first_log" 2>&1 &
    local first_pid=$!
    CUDA_VISIBLE_DEVICES=1 run_model "$second" >"$second_log" 2>&1 &
    local second_pid=$!
    local first_status=0
    local second_status=0
    if wait "$first_pid"; then :; else first_status=$?; fi
    if wait "$second_pid"; then :; else second_status=$?; fi
    if [[ "$first_status" -ne 0 || "$second_status" -ne 0 ]]; then
      cat "$first_log" "$second_log" >&2
      return 1
    fi
    cat "$first_log" "$second_log"
  elif python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
    CUDA_VISIBLE_DEVICES=0 run_model "$first"
    CUDA_VISIBLE_DEVICES=0 run_model "$second"
  else
    run_model "$first"
    run_model "$second"
  fi
}

run_models() {
  if [[ ! -d "artifacts/E5_dapt_mlm/seed_42/best_model" ]]; then
    echo "Mini-DAPT checkpoint missing; run '$0 dapt' before the E5b model stage." >&2
    return 1
  fi
  run_pair E3 E4
  run_pair E5a E5b
}

case "$STAGE" in
  dapt)
    run_dapt
    ;;
  models)
    run_models
    ;;
  all)
    run_dapt
    run_models
    ;;
esac
