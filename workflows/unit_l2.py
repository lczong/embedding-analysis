"""Produce versioned 1-NN and frozen probe tables. No writes to live checkpoints."""
import argparse
import json
import os
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from embedding_analysis.artifacts import file_digest, write_json
from embedding_analysis.config import load_config

SYSTEMS = ('cazy', 'peptidase')
ROUTES = ('esm2', 'esm2__l0-ft-ce', 'esm2__l1-ft-ce', 'esm2__l2-ft-ce')


def destination(base):
    version = os.getenv('T018_VERSION', 't018_unit_l2_fig2_5')
    if not version.startswith('t018_') or not version.replace('_', '').isalnum():
        raise ValueError('Expected t018_<version>')
    output = base/'embedding-analysis/outputs/_versions'/version
    if output.is_symlink():
        raise ValueError('Refusing redirected version output')
    return output


class Verified:
    def __init__(self, expected):
        self.expected = expected
        self.inputs = {}

    def __call__(self, path):
        path = Path(path)
        resolved = str(path.resolve(strict=True))
        if str(path) not in self.inputs:
            digest = file_digest(path)
            if digest != self.expected[resolved]:
                raise ValueError(f'Input SHA256 mismatch: {path}')
            self.inputs[str(path)] = dict(resolved=resolved, sha256=digest)
        return path

    def read(self, path):
        return json.loads(self(path).read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('system', choices=SYSTEMS)
    parser.add_argument('job', choices=['performance', *ROUTES])
    parser.add_argument('--base', type=Path, default=ROOT.parent)
    parser.add_argument('--mode', choices=['both', 'unit_l2', 'raw', 'pca100'], default='both')
    args = parser.parse_args()
    modes = ('unit_l2', 'raw' if args.job == 'performance' else 'pca100')
    if args.mode != 'both':
        if args.mode not in modes:
            parser.error(f'{args.job} supports {modes}')
        modes = (args.mode,)
    start = time.monotonic()
    system = args.system
    source = args.base / 'embedding-analysis'
    versions = source / 'outputs/_versions'
    dest = destination(args.base)
    audit = versions / 'pilot_t016_distance_audit/manifest.json'
    job = f'part_a_1nn/{system}' if args.job == 'performance' else f'scores/{system}/{args.job}'
    verify = Verified(json.loads(audit.read_text())['runs'][job]['inputs'])
    data = source / 'data' / system
    if args.job == 'performance':
        from embedding_analysis.experiments.performance.nearest import compute
        exports = args.base / 'protein-embedding-resolution-dev/results/test_performance_20260929'
        provenance = verify.read(exports / f'artifacts/{system}/provenance.json')
        cfg = load_config(ROOT / f'configs/{system}.json')
        counts = compute(cfg, provenance, exports, next((data/'metadata').glob('*train.metadata.tsv')),
                         dest/'performance'/system, verify, modes)
        if counts['L2'][1] != (['CBM15', 'CBM70'] if system == 'cazy' else []):
            raise ValueError('Unexpected unknown families')
        details = dict(counts=counts)
    else:
        from unit_l2_probes import probes
        details = probes(system, args.job, source, dest, verify, modes)
    write_json(dest / 'runs' / f'{system}_{args.job}.json', dict(
        system=system, job=args.job, inputs=verify.inputs, audit_sha256=file_digest(audit),
        seconds=time.monotonic()-start, hostname=platform.node(), threads=os.getenv('OMP_NUM_THREADS'),
        slurm=os.getenv('SLURM_JOB_ID'), **details))


if __name__ == '__main__':
    main()
