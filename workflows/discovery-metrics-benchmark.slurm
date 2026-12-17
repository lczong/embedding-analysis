#!/bin/bash
#SBATCH --job-name=t017
#SBATCH --partition=standard
#SBATCH --cpus-per-task=12
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --array=0-5
#SBATCH --output=../embedding-analysis/outputs/_versions/pilot_t017_discovery_metrics_benchmark/logs/%A_%a.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH=src OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export NUMBA_NUM_THREADS=4 MPLBACKEND=Agg
../embedding-analysis/.venv/bin/python -u workflows/discovery-metrics-benchmark.py "$1" "$SLURM_ARRAY_TASK_ID"
