#!/usr/bin/env bash
# One system x space per job: sbatch --output=LOG workflows/coverage.slurm space --system cazy --space L0
#SBATCH --job-name=p2-coverage
#SBATCH --partition=standard
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=06:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
"${PYTHON:-/gpfs/research/rdf/zong/CAZy-Project/embedding-analysis/.venv/bin/python}" workflows/coverage.py "$@"
