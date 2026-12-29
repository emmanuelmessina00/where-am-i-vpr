#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
if (($# > 3)); then
    echo "Usage: $0 [train-dir] [output-dir] [num-workers]" >&2
    exit 1
fi
TRAIN_DIR="${1:-$PROJECT_DIR/data/gsv_xs/train}"
OUTPUT_DIR="${2:-$PROJECT_DIR/artifacts/haversine_aggregation_tuning}"
NUM_WORKERS="${3:-8}"
PYTHON="${PYTHON:-$PROJECT_DIR/.venv/bin/python}"
STRATEGY="${STRATEGY:-full}"

if [[ "$STRATEGY" != full && "$STRATEGY" != conv4 ]]; then
    echo "STRATEGY must be full or conv4." >&2
    exit 1
fi
if ! command -v "$PYTHON" >/dev/null 2>&1; then
    echo "Python executable not found: $PYTHON" >&2
    exit 1
fi
if [[ ! -d "$TRAIN_DIR" ]]; then
    echo "Training directory does not exist: $TRAIN_DIR" >&2
    exit 1
fi
TRAIN_DIR="$(cd -- "$TRAIN_DIR" && pwd)"
mkdir -p "$OUTPUT_DIR"
OUTPUT_DIR="$(cd -- "$OUTPUT_DIR" && pwd)"
cd "$PROJECT_DIR"
MAX_RETRIES=3

for aggregation in gap gem netvlad salad; do
    run_dir="$OUTPUT_DIR/$aggregation"
    echo "=== Tuning $aggregation ($STRATEGY) ==="
    for ((retry = 0; retry <= MAX_RETRIES; retry++)); do
        if "$PYTHON" -u "$PROJECT_DIR/tune.py" \
            --aggregation "$aggregation" \
            --strategies "$STRATEGY" \
            --train-dir "$TRAIN_DIR" \
            --output-dir "$run_dir" \
            --num-workers "$NUM_WORKERS"; then
            break
        else
            status=$?
        fi

        if ((retry == MAX_RETRIES)); then
            echo "Tuning failed for $aggregation after $MAX_RETRIES retries (exit $status)." >&2
            exit "$status"
        fi
        echo "Tuning failed for $aggregation (exit $status); retry $((retry + 1))/$MAX_RETRIES." >&2
    done
done
