#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
TRAIN_DIR="${1:-$PROJECT_DIR/data/gsv_xs/train}"
OUTPUT_DIR="${2:-$PROJECT_DIR/artifacts/haversine_salad_optimizer_ablation}"
NUM_WORKERS="${3:-8}"
PYTHON="${PYTHON:-$PROJECT_DIR/.venv/bin/python}"
EPOCHS=6
CASES=(adam:1e-4 adam:0 adamw:1e-4)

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
    echo "Choose a new output directory for the fresh ablation: $OUTPUT_DIR" >&2
    exit 1
fi

TRAIN_ARGS=(
    --mode train
    --train-dir "$TRAIN_DIR"
    --backbone resnet18
    --backbone-training full
    --aggregation salad
    --salad-clusters 32
    --salad-cluster-dim 256
    --salad-token-dim 128
    --salad-dropout 0
    --data-augmentation
    --loss euclidean
    --euclidean-margin 1.25
    --negative-mining topk
    --hard-negatives 1
    --negative-exclusion-meters 25
    --positive-dist-threshold 25
    --split-exclusion-meters 25
    --learning-rate 1e-4
    --epochs "$EPOCHS"
    --steps-per-epoch 1000
    --batch-size 32
    --images-per-place 4
    --min-images-per-place 4
    --val-fraction 0.1
    --eval-batch-size 64
    --num-workers "$NUM_WORKERS"
    --seed 42
)

for spec in "${CASES[@]}"; do
    optimizer="${spec%%:*}"
    weight_decay="${spec#*:}"
    run_dir="$OUTPUT_DIR/$optimizer-wd-$weight_decay"
    mkdir -- "$run_dir"
    echo "=== Training SALAD with $optimizer (weight_decay=$weight_decay) ==="
    "$PYTHON" -u "$PROJECT_DIR/main.py" "${TRAIN_ARGS[@]}" \
        --optimizer "$optimizer" --weight-decay "$weight_decay" --output-dir "$run_dir" \
        2>&1 | tee "$run_dir/train.log"
done

"$PYTHON" - "$OUTPUT_DIR" "$EPOCHS" "${CASES[@]}" <<'PY'
import json
import sys
from pathlib import Path

output_dir = Path(sys.argv[1])
epochs = int(sys.argv[2])
cases = [tuple(spec.split(":")) for spec in sys.argv[3:]]
lines = [
    "# SALAD optimizer and weight decay ablation",
    "",
    "| Optimizer | Weight decay | Best validation R@1 (%) | Best epoch | Final validation R@1 (%) |",
    "| --- | ---: | ---: | ---: | ---: |",
]
best_recalls = {}
split_hashes = set()
for optimizer, decay in cases:
    run_dir = output_dir / f"{optimizer}-wd-{decay}"
    history = json.loads((run_dir / "training_history.json").read_text(encoding="utf-8"))
    entries = history["history"]
    if [entry["epoch"] for entry in entries] != list(range(1, epochs + 1)):
        raise ValueError(f"{run_dir}: expected {epochs} completed epochs")
    args = history["training_args"]
    if (args["optimizer"], args["weight_decay"]) != (optimizer, float(decay)):
        raise ValueError(f"{run_dir}: unexpected optimizer or weight decay")
    split = json.loads((run_dir / "split.json").read_text(encoding="utf-8"))
    split_hashes.add(split["hash"])
    best = best_recalls[optimizer, decay] = history["best_validation_R@1"]
    lines.append(
        f"| `{optimizer}` | `{decay}` | {best:.2f} | {history['best_epoch']} "
        f"| {entries[-1]['validation_R@1']:.2f} |"
    )

if len(split_hashes) != 1:
    raise ValueError("The SALAD runs used different training/validation splits")

adam_decay, adam_zero, adamw_decay = cases
lines.extend((
    "",
    "Differences in best validation R@1:",
    f"- Effect of adding weight decay to Adam (`1e-4` minus `0`): "
    f"**{best_recalls[adam_decay] - best_recalls[adam_zero]:+.2f} pp**.",
    f"- AdamW minus Adam, both with `1e-4`: "
    f"**{best_recalls[adamw_decay] - best_recalls[adam_decay]:+.2f} pp**.",
))
summary = "\n".join(lines) + "\n"
path = output_dir / "comparison.md"
path.write_text(summary, encoding="utf-8")
print(summary, end="")
print(f"Saved comparison to {path}")
PY
