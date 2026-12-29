#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
TRAIN_DIR="${1:-$PROJECT_DIR/data/gsv_xs/train}"
DATA_ROOT="${2:-$PROJECT_DIR/data}"
OUTPUT_DIR="${3:-$PROJECT_DIR/artifacts/selected_aggregation_training}"
NUM_WORKERS="${4:-8}"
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
for dataset_dir in \
    sf_xs/test/database sf_xs/test/queries \
    tokyo_xs/test/database tokyo_xs/test/queries \
    svox/images/test/gallery svox/images/test/queries_snow \
    svox/images/test/queries_rain svox/images/test/queries_sun \
    svox/images/test/queries_night svox/images/test/queries_overcast; do
    if [[ ! -d "$DATA_ROOT/$dataset_dir" ]]; then
        echo "Benchmark directory does not exist: $DATA_ROOT/$dataset_dir" >&2
        exit 1
    fi
done

TRAIN_DIR="$(cd -- "$TRAIN_DIR" && pwd)"
DATA_ROOT="$(cd -- "$DATA_ROOT" && pwd)"
mkdir -p -- "$(dirname -- "$OUTPUT_DIR")"
if ! mkdir -- "$OUTPUT_DIR"; then
    echo "Choose a new output directory for this training run: $OUTPUT_DIR" >&2
    exit 1
fi
OUTPUT_DIR="$(cd -- "$OUTPUT_DIR" && pwd)"

COMMON_ARGS=(
    --positive-dist-threshold 25
    --eval-batch-size 64
    --num-workers "$NUM_WORKERS"
    --seed 42
)
TRAIN_ARGS=(
    --mode train
    --train-dir "$TRAIN_DIR"
    --backbone resnet18
    --backbone-training full
    --loss euclidean
    --negative-mining topk
    --hard-negatives 1
    --negative-exclusion-meters 25
    --split-exclusion-meters 25
    --epochs 20
    --steps-per-epoch 1000
    --batch-size 60
    --images-per-place 4
    --min-images-per-place 4
    --val-fraction 0.1
    --learning-rate 6e-5
    --data-augmentation
)

checkpoint_args=()
for aggregation in gap gem netvlad salad; do
    case "$aggregation" in
        gap)
            layer_args=(--optimizer adam --weight-decay 0 --euclidean-margin 0.5)
            ;;
        gem)
            layer_args=(--optimizer adam --weight-decay 0 --euclidean-margin 0.5
                --gem-p 3)
            ;;
        netvlad)
            layer_args=(--optimizer adam --weight-decay 0 --euclidean-margin 0.5
                --netvlad-clusters 64 --netvlad-init-images 128)
            ;;
        salad)
            layer_args=(--optimizer adamw --weight-decay 9.5e-9 --euclidean-margin 1.25
                --salad-clusters 64 --salad-cluster-dim 128
                --salad-token-dim 256 --salad-dropout 0.3)
            ;;
    esac

    run_dir="$OUTPUT_DIR/$aggregation"
    mkdir -- "$run_dir"
    echo "=== Training $aggregation (20 epochs) ==="
    "$PYTHON" -u "$PROJECT_DIR/main.py" \
        "${COMMON_ARGS[@]}" "${TRAIN_ARGS[@]}" \
        --aggregation "$aggregation" --output-dir "$run_dir" \
        "${layer_args[@]}" 2>&1 | tee "$run_dir/train.log"

    checkpoint="$run_dir/best.pt"
    if [[ ! -s "$checkpoint" ]]; then
        echo "Best checkpoint not found or empty: $checkpoint" >&2
        exit 1
    fi
    checkpoint_args+=(--checkpoint "$checkpoint")
done

echo "=== Evaluating validation-selected checkpoints ==="
mkdir -- "$OUTPUT_DIR/evaluation"
"$PYTHON" -u "$PROJECT_DIR/main.py" \
    "${COMMON_ARGS[@]}" \
    --mode evaluate --data-root "$DATA_ROOT" --output-dir "$OUTPUT_DIR/evaluation" \
    "${checkpoint_args[@]}" 2>&1 | tee "$OUTPUT_DIR/evaluation/evaluate.log"
