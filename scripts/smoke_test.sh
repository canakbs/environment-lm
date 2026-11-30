#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
CONFIG="${CONFIG_FILE:-configs/dapt_distilroberta.yaml}"
LABELS="${LABELS_CSV:-data/annotations/labels.csv}"
SPLITS="${SPLITS_JSON:-data/splits/splits.json}"
CORPUS="${DAPT_CORPUS:-data/processed/train_unlabeled_dapt.parquet}"
SMOKE_DIR="${SMOKE_DIR:-/kaggle/working/climatescope_smoke}"

python scripts/check_gpu.py
for input_file in "$LABELS" "$SPLITS" "$CORPUS"; do
  if [[ ! -f "$input_file" ]]; then
    echo "Required private training input is missing: $input_file" >&2
    exit 1
  fi
done

mkdir -p "$SMOKE_DIR"
echo "Running one-step CPU/GPU Mini-DAPT smoke test..."
python -m climatescope.training.train_dapt_mlm \
  --config "$CONFIG" \
  --corpus "$CORPUS" \
  --output-dir "$SMOKE_DIR/dapt" \
  --metrics-path "$SMOKE_DIR/dapt_metrics.json" \
  --max-steps 1 \
  --max-eval-batches 1 \
  --num-train-epochs 1

echo "Running one-step E5a classifier smoke test..."
python -m climatescope.training.train_transformer \
  --config "$CONFIG" \
  --experiment E5a \
  --labels "$LABELS" \
  --splits "$SPLITS" \
  --output-dir "$SMOKE_DIR/classifier" \
  --metrics-path "$SMOKE_DIR/classifier_metrics.json" \
  --max-steps 1 \
  --max-eval-batches 1 \
  --num-train-epochs 1 \
  --no-benchmark-update

echo "Phase 8 smoke tests passed."
