#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
TRAIN_DIR="${1:-$PROJECT_DIR/data/gsv_xs/train}"
OUTPUT_DIR="${2:-$PROJECT_DIR/artifacts/haversine_salad_paper_training}"
NUM_WORKERS="${3:-8}"
PYTHON="${PYTHON:-$PROJECT_DIR/.venv/bin/python}"

if ! command -v "$PYTHON" >/dev/null 2>&1; then
    echo "Python executable not found: $PYTHON" >&2
    exit 1
fi
if [[ ! "$NUM_WORKERS" =~ ^[0-9]+$ ]]; then
    echo "Number of workers must be a non-negative integer: $NUM_WORKERS" >&2
    exit 1
fi
if [[ ! -d "$TRAIN_DIR" ]]; then
    echo "Training directory does not exist: $TRAIN_DIR" >&2
    exit 1
fi
mkdir -p -- "$(dirname -- "$OUTPUT_DIR")"
if ! mkdir -- "$OUTPUT_DIR"; then
    echo "Choose a new output directory for this training run: $OUTPUT_DIR" >&2
    exit 1
fi
mkdir -p -- "$PROJECT_DIR/log"
LOG_FILE="$(mktemp "$PROJECT_DIR/log/salad_paper_training.XXXXXX.log")"

{
echo "Training the ResNet18 SALAD adaptation; this is not the full DINOv2 paper pipeline."
echo "Log file: $LOG_FILE"
"$PYTHON" -u "$PROJECT_DIR/main.py" \
    --mode train \
    --train-dir "$TRAIN_DIR" \
    --output-dir "$OUTPUT_DIR" \
    --backbone resnet18 \
    --backbone-training full \
    --aggregation salad \
    --salad-clusters 64 \
    --salad-cluster-dim 128 \
    --salad-token-dim 256 \
    --salad-dropout 0.3 \
    --optimizer adamw \
    --learning-rate 6e-5 \
    --weight-decay 9.5e-9 \
    --batch-size 60 \
    --images-per-place 4 \
    --min-images-per-place 4 \
    --epochs 6 \
    --steps-per-epoch 1000 \
    --data-augmentation \
    --loss euclidean \
    --euclidean-margin 1.25 \
    --negative-mining topk \
    --hard-negatives 1 \
    --negative-exclusion-meters 25 \
    --positive-dist-threshold 25 \
    --split-exclusion-meters 25 \
    --val-fraction 0.1 \
    --eval-batch-size 64 \
    --num-workers "$NUM_WORKERS" \
    --seed 42
} 2>&1 | tee "$OUTPUT_DIR/train.log" "$LOG_FILE"
