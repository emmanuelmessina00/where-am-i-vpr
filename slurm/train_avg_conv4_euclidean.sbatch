#!/usr/bin/env bash
#SBATCH --job-name=vpr-gap-conv4-euclidean
#SBATCH --partition=gpu_a40
#SBATCH --exclude=compute-5-11
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=04:00:00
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

OUTPUT_DIR="artifacts/resnet18_avg_conv4_euclidean"
RESUME_ARGS=()
if [[ -f "${OUTPUT_DIR}/last.pt" ]]; then
  RESUME_ARGS=(--resume "${OUTPUT_DIR}/last.pt")
fi

"${PYTHON}" main.py --mode train \
  --loss euclidean \
  --aggregation avg \
  --backbone-training conv4 \
  --train-dir data/gsv_xs/train \
  --output-dir "${OUTPUT_DIR}" \
  --epochs 6 \
  --steps-per-epoch 1000 \
  --batch-size 32 \
  --images-per-place 4 \
  --val-fraction 0.1 \
  --num-workers 8 \
  --seed 42 \
  "${RESUME_ARGS[@]}"

"${PYTHON}" main.py --mode evaluate \
  --data-root data \
  --checkpoint "${OUTPUT_DIR}/best.pt" \
  --output-dir "${OUTPUT_DIR}" \
  --eval-batch-size 64 \
  --num-workers 8 \
  --seed 42
