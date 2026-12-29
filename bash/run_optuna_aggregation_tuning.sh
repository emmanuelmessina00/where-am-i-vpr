#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
TRAIN_DIR="${1:-$PROJECT_DIR/data/gsv_xs/train}"
OUTPUT_DIR="${2:-$PROJECT_DIR/artifacts/haversine_optuna_aggregation_tuning_discrete}"
N_TRIALS="${3:-20}"
NUM_WORKERS="${4:-8}"
PYTHON="${PYTHON:-$PROJECT_DIR/.venv/bin/python}"
STRATEGY="${STRATEGY:-full}"

if ! command -v "$PYTHON" >/dev/null 2>&1; then
    echo "Python executable not found: $PYTHON" >&2
    exit 1
fi
if [[ ! -d "$TRAIN_DIR" ]]; then
    echo "Training directory does not exist: $TRAIN_DIR" >&2
    exit 1
fi
if [[ ! "$N_TRIALS" =~ ^[0-9]+$ || "$N_TRIALS" =~ ^0+$ ]]; then
    echo "Number of trials must be a positive integer: $N_TRIALS" >&2
    exit 1
fi
if [[ ! "$NUM_WORKERS" =~ ^[0-9]+$ ]]; then
    echo "Number of workers must be a non-negative integer: $NUM_WORKERS" >&2
    exit 1
fi
if [[ "$STRATEGY" != full && "$STRATEGY" != conv4 ]]; then
    echo "STRATEGY must be full or conv4." >&2
    exit 1
fi

TRAIN_DIR="$(cd -- "$TRAIN_DIR" && pwd)"
mkdir -p -- "$OUTPUT_DIR"
OUTPUT_DIR="$(cd -- "$OUTPUT_DIR" && pwd)"
BATCH_ID="$("$PYTHON" -c 'from uuid import uuid4; print(uuid4())')"
MAX_RETRIES=3

for aggregation in gap gem netvlad salad; do
    echo "=== Optuna random search: $aggregation ($STRATEGY, $N_TRIALS additional trials) ==="
    for ((retry = 0; retry <= MAX_RETRIES; retry++)); do
        if "$PYTHON" -u "$PROJECT_DIR/tune_optuna.py" \
            --aggregation "$aggregation" \
            --backbone-training "$STRATEGY" \
            --train-dir "$TRAIN_DIR" \
            --output-dir "$OUTPUT_DIR/$aggregation" \
            --n-trials "$N_TRIALS" \
            --num-workers "$NUM_WORKERS" \
            --batch-id "$BATCH_ID"; then
            break
        else
            status=$?
        fi

        if ((retry == MAX_RETRIES)); then
            echo "Optuna failed for $aggregation after $MAX_RETRIES retries (exit $status)." >&2
            exit "$status"
        fi
        echo "Optuna failed for $aggregation (exit $status); retry $((retry + 1))/$MAX_RETRIES." >&2
    done
done
