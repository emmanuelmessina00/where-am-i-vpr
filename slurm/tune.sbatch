#!/usr/bin/env bash
#SBATCH --job-name=vpr-gap-tune
#SBATCH --partition=gpu_a40
#SBATCH --exclude=compute-5-11
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=4-00:00:00
#SBATCH --output=log/%x_%j.out
#SBATCH --error=log/%x_%j.err

set -euo pipefail

PROJECT_DIR="${SLURM_SUBMIT_DIR}"
PYTHON="${PROJECT_DIR}/.venv/bin/python"

if [[ ! -f "${PROJECT_DIR}/tune.py" ]]; then
  echo "Error: submit this job from the where-am-i-vpr directory." >&2
  exit 1
fi

if [[ ! -x "${PYTHON}" ]]; then
  echo "Error: Python virtual environment not found at ${PYTHON}." >&2
  exit 1
fi

cd "${PROJECT_DIR}"
if ! "${PYTHON}" -c 'import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)'; then
  echo "Error: PyTorch cannot use the allocated GPU." >&2
  exit 1
fi

exec "${PYTHON}" -u tune.py \
  --train-dir data/gsv_xs/train \
  --output-dir "artifacts/tuning_${SLURM_JOB_ID}" \
  --num-workers 8
