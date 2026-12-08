#!/usr/bin/env python3
"""Pilot entrypoint: sample once per system, score each space, then summarize both systems."""
import argparse
import os
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import embedding_analysis
from embedding_analysis.experiments.coverage import config as settings

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=['sample', 'space', 'summary', 'diagnose'])
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/rejection_coverage_pilot.json')
    parser.add_argument('--system', choices=['cazy', 'peptidase'])
    parser.add_argument('--space')
    parser.add_argument('--threads', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 4)))
    args = parser.parse_args()
    if not Path(embedding_analysis.__file__).is_relative_to(ROOT):
        parser.error('Imported embedding_analysis from another checkout')
    config = settings.load(args.config)
    if args.step == 'summary':
        from embedding_analysis.experiments.coverage.summarize import run
        run(config)
    elif not args.system or (args.step == 'space' and args.space not in config['spaces']):
        parser.error('This step needs --system (and a configured --space)')
    elif args.step == 'sample':
        from embedding_analysis.experiments.coverage.compute import sample
        sample(config, args.system)
    elif args.step == 'diagnose':
        from embedding_analysis.experiments.coverage.diagnose import run
        run(config, args.system, args.threads)
    else:
        from embedding_analysis.experiments.coverage.compute import run
        run(config, args.system, args.space, args.threads)
