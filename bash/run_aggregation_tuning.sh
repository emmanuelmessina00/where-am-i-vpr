#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
TRAIN_DIR="${1:-$PROJECT_DIR/data/gsv_xs/train}"
DATA_ROOT="${2:-$PROJECT_DIR/data}"
OUTPUT_DIR="${3:-$PROJECT_DIR/artifacts/aggregation_tuning}"
NUM_WORKERS="${4:-8}"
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
mkdir -p "$OUTPUT_DIR"
OUTPUT_DIR="$(cd -- "$OUTPUT_DIR" && pwd)"
cd "$PROJECT_DIR"

checkpoint_args=()
for aggregation in avg gem netvlad salad; do
    run_dir="$OUTPUT_DIR/$aggregation"
    echo "=== Tuning $aggregation ($STRATEGY) ==="
    "$PYTHON" -u "$PROJECT_DIR/tune.py" \
        --aggregation "$aggregation" \
        --strategies "$STRATEGY" \
        --train-dir "$TRAIN_DIR" \
        --output-dir "$run_dir" \
        --num-workers "$NUM_WORKERS"

    checkpoint="$("$PYTHON" -c '
import json
import sys
from pathlib import Path

run_dir = Path(sys.argv[1])
winner = json.loads((run_dir / "winners.json").read_text(encoding="utf-8"))[sys.argv[2]]
checkpoint = run_dir / winner["checkpoint"]
if not checkpoint.is_file():
    raise FileNotFoundError(f"Winning checkpoint not found: {checkpoint}")
print(checkpoint)
' "$run_dir" "$STRATEGY")"
    checkpoint_args+=(--checkpoint "$checkpoint")
done

echo "=== Evaluating validation-selected checkpoints ==="
"$PYTHON" -u "$PROJECT_DIR/main.py" \
    --mode evaluate \
    --data-root "$DATA_ROOT" \
    --output-dir "$OUTPUT_DIR/evaluation" \
    --num-workers "$NUM_WORKERS" \
    "${checkpoint_args[@]}"
