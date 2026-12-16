"""Read-only cross-machine check. Run python t016_check_paper.py /path/to/outputs from unpacked bundle."""
import argparse
import json
from pathlib import Path

import pandas as pd


def compare(audit, paper):
    rows = []
    for system in ('cazy', 'peptidase'):
        for level in range(3):
            route = f'esm2__l{level}-ft-ce'
            for part, kind, alias, group, score in [
                ('boundary', 'boundary', 'silhouette_samples', 'dataset_role', 'silhouette'),
                ('bas', 'multilabel', 'ba_samples', 'class_label', 'ba_score')
            ]:
                root = paper/system/kind
                name = 'samples.csv' if kind == 'boundary' else 'scores.csv'
                files = [root/'tables'/route/(alias+'.csv'), root/route/'metrics'/name,
                         root/'artifacts'/route/'metrics'/name]
                file = next((p for p in files if p.is_file()), None)
                result = dict(system=system, route=route, metric=score, status='missing')
                rows.append(result)
                if file is None:
                    continue
                x = pd.read_csv(audit/'scores'/system/route/(part+'.csv.gz'), dtype={'sequence_id':str})
                y = pd.read_csv(file, dtype={'sequence_id':str}).rename(columns={group:'group'})
                keys = ['group', 'sequence_id']
                x = x.set_index(keys, verify_integrity=True).pca.sort_index()
                y = y.set_index(keys, verify_integrity=True)[score].sort_index()
                result.update(path=str(file), only_gpfs=len(x.index.difference(y.index)),
                              only_paper=len(y.index.difference(x.index)))
                if not x.index.equals(y.index):
                    result.update(status='id_mismatch')
                    continue
                delta = (x-y).abs()
                if delta.isna().any():
                    result.update(status='invalid_score')
                    continue
                result.update(max_abs=float(delta.max()), status='pass' if delta.max() < 1e-12 else 'score_mismatch')
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paper', type=Path)
    parser.add_argument('--audit', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    results = compare(args.audit, args.paper)
    print(json.dumps(results, indent=2))
    raise SystemExit(int(any(r['status'] != 'pass' for r in results)))
