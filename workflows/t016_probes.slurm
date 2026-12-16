#!/bin/bash
#SBATCH --job-name=t016-bc
#SBATCH --partition=standard
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --array=0-7
#SBATCH --output=../embedding-analysis/outputs/_versions/pilot_t016_distance_audit/scores/%A_%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export PYTHONPATH=src OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16
../embedding-analysis/.venv/bin/python -u workflows/t016_probes.py "${SLURM_ARRAY_TASK_ID}"
