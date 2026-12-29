#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
TRAIN_DIR="${1:-$PROJECT_DIR/data/gsv_xs/train}"
OUTPUT_DIR="${2:-$PROJECT_DIR/artifacts/haversine_negative_mining_ablation_geographic_positives}"
PYTHON="${PYTHON:-.venv/bin/python}"

if [[ ! -d "$TRAIN_DIR" ]]; then
    echo "Training directory does not exist: $TRAIN_DIR" >&2
    exit 1
fi

if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "nvidia-smi was not found; an NVIDIA GPU must be available." >&2
    exit 1
fi

echo "GPU(s) available:"
nvidia-smi --query-gpu=name,memory.total --format=csv

mkdir -p "$OUTPUT_DIR"

COMMON_ARGS=(
    --mode train
    --train-dir "$TRAIN_DIR"
    --backbone resnet18
    --aggregation gap
    --backbone-training full
    --loss euclidean
    --learning-rate 1e-4
    --no-data-augmentation
    --hard-negatives 1
    --negative-exclusion-meters 50
    --mining-diagnostics
    --euclidean-margin 1.25
    --epochs 6
    --steps-per-epoch 1000
    --batch-size 32
    --images-per-place 4
    --min-images-per-place 4
    --val-fraction 0.1
    --eval-batch-size 64
    --num-workers 8
    --weight-decay 0.0001
    --seed 42
)

for mode in none hard distance topk; do
    run_dir="$OUTPUT_DIR/$mode"
    mkdir -p "$run_dir"
    command=(
        "$PYTHON" -u "$PROJECT_DIR/main.py"
        "${COMMON_ARGS[@]}"
        --negative-mining "$mode"
        --output-dir "$run_dir"
    )

    if [[ -f "$run_dir/last.pt" ]]; then
        command+=(--resume "$run_dir/last.pt")
        echo "=== Resuming negative mining mode: $mode ==="
    else
        echo "=== Running negative mining mode: $mode ==="
    fi

    "${command[@]}" 2>&1 | tee -a "$run_dir/train.log"
done

echo "All four experiments completed. Artifacts:"
for mode in none hard distance topk; do
    echo "  $OUTPUT_DIR/$mode"
done
