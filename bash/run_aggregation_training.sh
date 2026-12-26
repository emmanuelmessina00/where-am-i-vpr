#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
TRAIN_DIR="${1:-$PROJECT_DIR/data/gsv_xs/train}"
DATA_ROOT="${2:-$PROJECT_DIR/data}"
OUTPUT_DIR="${3:-$PROJECT_DIR/artifacts/aggregation_training}"
NUM_WORKERS="${4:-8}"
PYTHON="${PYTHON:-$PROJECT_DIR/.venv/bin/python}"
AGGREGATIONS=(avg gem netvlad salad)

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
for aggregation in "${AGGREGATIONS[@]}"; do
    if [[ -f "$OUTPUT_DIR/$aggregation/winners.json" ]]; then
        echo "Choose a separate output directory from the tuning run: $OUTPUT_DIR" >&2
        exit 1
    fi
done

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
    --euclidean-margin 1.25
    --negative-mining topk
    --hard-negatives 1
    --negative-exclusion-meters 25
    --split-exclusion-meters 25
    --epochs 20
    --steps-per-epoch 1000
    --batch-size 32
    --images-per-place 4
    --min-images-per-place 4
    --val-fraction 0.1
    --optimizer adam
)

checkpoint_args=()
for aggregation in "${AGGREGATIONS[@]}"; do
    weight_decay=1e-4
    case "$aggregation" in
        avg)
            layer_args=(--learning-rate 1e-4 --no-data-augmentation)
            ;;
        gem)
            layer_args=(--learning-rate 1e-4 --data-augmentation --gem-p 3)
            ;;
        netvlad)
            layer_args=(--learning-rate 1e-5 --no-data-augmentation
                --netvlad-clusters 32 --netvlad-init-images 256)
            ;;
        salad)
            weight_decay=9.5e-9
            layer_args=(--learning-rate 1e-4 --data-augmentation
                --salad-clusters 32 --salad-cluster-dim 256
                --salad-token-dim 128 --salad-dropout 0)
            ;;
    esac

    run_dir="$OUTPUT_DIR/$aggregation"
    mkdir -p -- "$run_dir"
    resume_args=()
    if [[ -f "$run_dir/last.pt" ]]; then
        resume_args=(--resume "$run_dir/last.pt")
        echo "=== Resuming $aggregation from $run_dir/last.pt ==="
    else
        echo "=== Training $aggregation (20 epochs) ==="
    fi

    "$PYTHON" -u "$PROJECT_DIR/main.py" \
        "${COMMON_ARGS[@]}" "${TRAIN_ARGS[@]}" \
        --aggregation "$aggregation" --weight-decay "$weight_decay" --output-dir "$run_dir" \
        "${layer_args[@]}" "${resume_args[@]}" 2>&1 | tee -a "$run_dir/train.log"

    checkpoint="$run_dir/best.pt"
    if [[ ! -s "$checkpoint" ]]; then
        echo "Best checkpoint not found or empty: $checkpoint" >&2
        exit 1
    fi
    checkpoint_args+=(--checkpoint "$checkpoint")
done

echo "=== Evaluating validation-selected checkpoints ==="
"$PYTHON" -u "$PROJECT_DIR/main.py" \
    "${COMMON_ARGS[@]}" \
    --mode evaluate --data-root "$DATA_ROOT" --output-dir "$OUTPUT_DIR/evaluation" \
    "${checkpoint_args[@]}"
