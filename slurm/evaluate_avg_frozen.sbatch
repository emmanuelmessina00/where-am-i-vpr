#!/usr/bin/env bash
#SBATCH --job-name=vpr-gap-frozen-val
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

SPLIT="artifacts/resnet18_avg_conv4_cosine/split.json"
if [[ ! -f "${SPLIT}" ]]; then
  echo "Error: ${SPLIT} is missing. Run slurm/train_avg_conv4_cosine.sbatch first." >&2
  exit 1
fi

"${PYTHON}" main.py --mode validate-frozen \
  --train-dir data/gsv_xs/train \
  --split "${SPLIT}" \
  --output-dir artifacts/resnet18_avg_frozen \
  --eval-batch-size 64 \
  --num-workers 8
