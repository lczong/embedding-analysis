#!/usr/bin/env python3
"""Family-centroid NAE pilot: `compute` one system, then `combine` both."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from embedding_analysis.experiments.centroid_nae import combine, compute


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('step', choices=['compute', 'combine'])
    parser.add_argument('--system', help='Required for compute')
    args = parser.parse_args()
    config = compute.load_config(args.config)
    if args.step == 'combine':
        combine.run(config)
    elif args.system not in config['systems']:
        parser.error(f"compute requires --system from {sorted(config['systems'])}")
    else:
        compute.run(config, args.system)


if __name__ == '__main__':
    main()
