#!/usr/bin/env bash
# T009a pilot step on a compute node. Submit from the repository root, e.g.
#   sbatch --output=<pilot root>/slurm-logs/%x-%j.log workflows/nie-distance-calibration-pilot.slurm \
#       knn --config configs/cazy_held_out.json --outputs <outputs> --data-root . --model esm2
#SBATCH --job-name=t009a-nie
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=08:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
printf '[%s] host=%s args=%s\n' "$(date -Is)" "$(hostname)" "$*"
"${PYTHON:-/gpfs/research/rdf/zong/CAZy-Project/embedding-analysis/.venv/bin/python}" workflows/nie-distance-calibration-pilot.py "$@"
printf '[%s] done\n' "$(date -Is)"
