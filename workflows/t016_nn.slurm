#!/bin/bash
#SBATCH --job-name=t016-nn
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --array=0-1
#SBATCH --output=../embedding-analysis/outputs/_versions/pilot_t016_distance_audit/part_a_1nn/%A_%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export PYTHONPATH=src OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
systems=(cazy peptidase)
../embedding-analysis/.venv/bin/python -u workflows/t016_nn.py "${systems[$SLURM_ARRAY_TASK_ID]}"
