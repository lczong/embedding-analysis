#!/usr/bin/env bash
#SBATCH --job-name=held-out-local
#SBATCH --partition=standard
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=2-00:00:00
#SBATCH --output=outputs/handoff/held-out-slurm/%x-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
SYSTEM="${1:?Usage: sbatch workflows/held-out.slurm cazy|peptidase}"
case "$SYSTEM" in cazy|peptidase) ;; *) echo 'Expected cazy or peptidase' >&2; exit 2;; esac
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OMP_NUM_THREADS="$OPENBLAS_NUM_THREADS"
export MKL_NUM_THREADS="$OPENBLAS_NUM_THREADS"
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1
CONFIG="configs/${SYSTEM}_held_out.json"
for STEP in local local-plots gallery; do
    printf '[%s] %s %s\n' "$(date -Is)" "$SYSTEM" "$STEP"
    bash workflows/held-out.sh "$CONFIG" "$STEP"
done
.venv/bin/python - "$SYSTEM" <<'PY'
import hashlib
import json
from pathlib import Path
import sys
import zipfile
system = sys.argv[1]
root = Path('outputs') / system / 'held-out'
records = {}
for stage in ['metric-plots', 'local-plots']:
    records.update(json.loads((root / 'artifacts/workflow' / f'{stage}.json').read_text())['files'])
figures = sorted(name for name in records if name.startswith('figures/') and name.endswith('.png'))
config = json.loads((root / 'artifacts/audit/analysis_config.json').read_text())
expected = 11 + 2 * len(config['rejection_ks']) + len(config['sensitivity_M']) + 3 + 2 * config['expected_counts']['held_out_families']
assert len(figures) == expected, (len(figures), expected)
archive = Path('outputs/handoff') / f'{system}_held_out_all_figures.zip'
temporary = archive.with_suffix('.tmp.zip')
with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED) as bundle:
    for relative in figures:
        path = root / relative
        assert hashlib.sha256(path.read_bytes()).hexdigest() == records[relative], relative
        bundle.write(path, relative)
with zipfile.ZipFile(temporary) as bundle:
    assert bundle.testzip() is None
    for relative in figures:
        assert hashlib.sha256(bundle.read(relative)).hexdigest() == records[relative], relative
temporary.replace(archive)
print(f'Completed archive: {archive} ({len(figures)} figures)', flush=True)
PY
