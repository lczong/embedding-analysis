#!/bin/bash
#SBATCH --job-name=t018
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --array=0-9
#SBATCH --output=../embedding-analysis/outputs/_versions/t018_unit_l2_fig2_5/logs/%A_%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS MKL_NUM_THREADS=$OMP_NUM_THREADS
systems=(cazy peptidase)
jobs=(performance esm2 esm2__l0-ft-ce esm2__l1-ft-ce esm2__l2-ft-ce)
i=$SLURM_ARRAY_TASK_ID
../embedding-analysis/.venv/bin/python -u workflows/unit_l2.py "${systems[i%2]}" "${jobs[i/2]}"
