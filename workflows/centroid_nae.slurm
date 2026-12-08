#!/usr/bin/env bash
#SBATCH --job-name=centroid-nae
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
# Submit from the repository root with --output on shared storage.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
PYTHON="${EMBEDDING_ANALYSIS_PYTHON:?Set to the embedding-analysis interpreter}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK" PYTHONUNBUFFERED=1
"$PYTHON" workflows/centroid_nae.py "${1:?config}" compute --system "${2:?cazy or peptidase}"
