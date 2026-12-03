#!/usr/bin/env bash
#SBATCH --job-name=vpr-gap-frozen-eval
#SBATCH --partition=gpu_a40
#SBATCH --exclude=compute-5-11
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=log/%x_%j.out
#SBATCH --error=log/%x_%j.err

set -euo pipefail

PROJECT_DIR="${SLURM_SUBMIT_DIR}"
PYTHON="${PROJECT_DIR}/.venv/bin/python"

if [[ ! -f "${PROJECT_DIR}/main.py" ]]; then
  echo "Error: submit this job from the where-am-i-vpr directory." >&2
  exit 1
fi

cd "${PROJECT_DIR}"
export PYTHONUNBUFFERED=1

# Frozen GAP has no trainable parameters. This job evaluates the required
# ImageNet-pretrained ResNet18 + GAP baseline on all configured test sets.
"${PYTHON}" main.py --mode evaluate \
  --data-root data \
  --output-dir artifacts/resnet18_avg_frozen \
  --eval-batch-size 64 \
  --num-workers 8 \
  --seed 42
