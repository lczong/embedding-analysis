"""Aggregate paper schemas and require one-to-one, unrounded T016 regression checks."""
import json
import re
import shutil

import numpy as np
import pandas as pd

from unit_l2 import ROOT, ROUTES, SYSTEMS, destination, file_digest, load_config, write_json
from embedding_analysis.experiments.performance.tables import OVERALL, read_report

SOURCE = ROOT.parent / 'embedding-analysis'
VERSIONS = SOURCE / 'outputs/_versions'
AUDIT = VERSIONS / 'pilot_t016_distance_audit'
OUT = destination(ROOT.parent)
MODES = {'unit_l2': 'native', 'pca100': 'pca'}
COLUMNS = {'boundary': ('dataset_role', 'silhouette'), 'multilabel': ('class_label', 'ba_score')}
METRICS = dict(zip(OVERALL + ['AUROC', 'AUPRC (AP)'],
                   ['accuracy', 'macro_p', 'macro_r', 'macro_f1', 'weighted_f1', 'auroc', 'auprc']))
WIN = 'auc_multi_above_single'


def read(path):
    return pd.read_csv(path, float_precision='round_trip', dtype={'sequence_id': str})


def main_pairs(system):
    fig, panel = (3, 'i') if system == 'cazy' else (4, 'l')
    spec = json.loads((ROOT / f'paper/figures/figure{fig}.json').read_text())
    return spec['panels'][panel]['selection']['combinations']


def compare(actual, expected, keys, cols):
    x, y = [a.set_index(keys, verify_integrity=True).sort_index()[cols] for a in (actual, expected)]
    pd.testing.assert_index_equal(x.index, y.index)
    if not len(x) or not cols:
        raise ValueError('No anchor data')
    delta = np.abs(x.to_numpy(dtype=float)-y.to_numpy(dtype=float))
    np.testing.assert_allclose(x, y, atol=1e-12, rtol=0, equal_nan=True)
    return dict(rows=len(x), values=int(np.isfinite(delta).sum()), max_abs=float(np.nanmax(delta)))


def summarize(frame, kind):
    group, value = COLUMNS[kind]
    by = frame.groupby(['route', group])[value]
    if kind == 'boundary':
        stats = by.agg(['count', 'mean', 'median', 'std', 'min', 'max'])
    else:
        stats = by.describe()
        stats['median'] = stats['50%']
    stats['q1'], stats['q3'] = by.quantile(.25), by.quantile(.75)
    stats['iqr'] = stats.q3 - stats.q1
    stats['n'] = by.size()
    limits = {'frac_lt_neg02': -.2} if kind == 'boundary' else {'frac_lt_neg7': -7, 'frac_lt_neg07': -.7}
    for key, low in limits.items():
        stats[key] = by.apply(lambda a: (a < low).mean())
    return stats.reset_index()


def probe_tables(system, kind, checks):
    group, value = COLUMNS[kind]
    is_b = kind == 'boundary'
    folder = OUT/kind/system
    target = AUDIT / ('part_b_silhouette/boundary_silhouette_comparison.csv' if is_b
                      else 'part_c_bas/bas_pca100_vs_native_l2_summary.csv')
    ref_summary = read(target).rename(columns={'group': group})
    ref_summary = ref_summary[ref_summary.system == system]
    for mode, anchor in MODES.items():
        path = folder if mode == 'unit_l2' else folder / mode
        path.mkdir(exist_ok=True)
        frames = []
        for route in ROUTES:
            frame = read(folder/'routes'/route/mode/'samples.csv')
            audit = read(AUDIT/'scores'/system/route/('boundary.csv.gz' if is_b else 'bas.csv.gz'))
            audit = audit.rename(columns={'group': group, anchor: value})
            keys = ['sequence_id', group]
            pd.testing.assert_frame_equal(frame[keys], audit[keys])
            if not np.isfinite(frame[value]).all():
                raise ValueError('Invalid probe score')
            checks[f'{system}/{kind}/{mode}/{route}/samples'] = compare(frame, audit, keys, [value])
            frames.append(frame.assign(route=route))
        all_rows = pd.concat(frames, ignore_index=True)
        if all_rows.duplicated(['route', 'sequence_id']).any():
            raise ValueError('Duplicate paper IDs')
        all_rows.to_csv(path/'samples.csv', index=False)
        summary = summarize(read(path/'samples.csv'), kind)
        summary.to_csv(path/'summary.csv', index=False)
        cols = ['n', 'mean', 'median', 'q1', 'q3', 'iqr'] + [c for c in summary if c.startswith('frac_')]
        expected = ref_summary[ref_summary['mode'] == anchor]
        checks[f'{system}/{kind}/{mode}/summary'] = compare(read(path/'summary.csv'), expected,
                                                            ['route', group], cols)


def controls(system, checks):
    folder = OUT/'multilabel'/system
    keys = ['system', 'route', 'group', 'main', 'n', 'n_single_a', 'n_single_b']
    cols = ['median_bas_single_a', 'median_bas_single_b', 'median_bas', WIN]
    expected = read(AUDIT/'part_c_bas/bas_single_class_test_control.csv')
    main = main_pairs(system)
    result = None
    for mode, anchor in MODES.items():
        frame = pd.concat([read(folder/'routes'/r/mode/'control.csv').assign(route=r) for r in ROUTES])
        frame = frame.assign(system=system, main=frame.group.isin(main))
        ref = expected[(expected.system == system) & (expected['mode'] == anchor)]
        checks[f'{system}/multilabel/{mode}/control'] = compare(frame, ref, keys, cols)
        frame = frame.rename(columns={c: mode+'_'+c for c in cols})
        result = frame if result is None else result.merge(frame, on=keys, validate='one_to_one')
    if len(result) != len(frame):
        raise ValueError('Missing matched controls')
    result.to_csv(folder/'bas_single_class_test_control.csv', index=False)
    return result


def performance(system, checks):
    folder = OUT/'performance'/system
    cfg = load_config(ROOT/f'configs/{system}.json')
    old = SOURCE/cfg['performance']['report']
    manifest = json.loads((AUDIT/'manifest.json').read_text())
    if file_digest(old) != manifest['runs']['part_a_1nn/'+system]['inputs'][str(old.resolve())]:
        raise ValueError('Archived 1-NN report changed')
    shutil.copyfile(old, folder/old.name)
    original = read_report(old, cfg)
    original.to_csv(folder/'original_metrics.csv', index=False)
    for mode, prefix in [('unit_l2', 'unit'), ('raw', 'raw')]:
        metrics = read(folder/mode/'metrics.csv')
        if mode == 'unit_l2':
            # Keep full precision in the canonical CSV and the mode-specific report.
            report = f'{system}_unit_l2_no_head.md'
            text = (folder/mode/report).read_text()
            text = re.sub(r'([0-9.]+)%', lambda m: f'{float(m[1]):.2f}%', text)
            (folder/report).write_text(text)
            read_report(folder/report, cfg)
            for name in ('metrics.csv', 'summary.csv', 'bins.csv'):
                shutil.copyfile(folder/mode/name, folder/name)
        for name, section in [('summary', 'overall'), ('bins', 'bins')]:
            ref = read(AUDIT/f'part_a_1nn/{system}/raw_vs_l2_1nn_{name}.csv')
            rows = []
            for row in ref.to_dict('records'):
                for metric, field in METRICS.items():
                    if field in ('auroc', 'auprc') and row['level'] != 'L0':
                        continue
                    rows.append(dict(task=row['level'], method=row['method'], metric=metric,
                                     label='overall' if row['group'] == 'all' else row['group'],
                                     n=row['n'], score=row[prefix+'_'+field]))
            subset = metrics[metrics.section == section].copy()
            subset['n'] = subset.included_samples if section == 'overall' else subset.test_samples
            subset['score'] = subset.value / 100
            checks[f'{system}/performance/{mode}/{name}'] = compare(
                subset, pd.DataFrame(rows), ['task', 'method', 'label', 'metric'], ['score', 'n'])
        if mode == 'raw':
            idx = ['task', 'method', 'section', 'label', 'metric']
            pair = original.merge(metrics, on=idx, validate='one_to_one')
            error = (pair.value_x - pair.value_y).abs().max()
            if len(pair) != len(original) or error > .01:
                raise ValueError(f'Archived report deviation {error} pp')
            checks[f'{system}/original_report_pp'] = dict(rows=len(pair), max_abs=error)


def aggregate(parts=('performance', 'probes')):
    checks = {}
    singles = []
    for system in SYSTEMS:
        if 'performance' in parts:
            performance(system, checks)
        if 'probes' in parts:
            for kind in COLUMNS:
                probe_tables(system, kind, checks)
            singles.append(controls(system, checks))
    if singles:
        dest = OUT/'multilabel/bas_single_class_test_control.csv'
        pd.concat(singles, ignore_index=True).to_csv(dest, index=False)
        data = read(dest)
        l1 = data[data.main & data.route.eq(ROUTES[2])]
        if len(l1) != 12:
            raise ValueError('Expected twelve L1 pairs')
        wins = l1.groupby('system')['unit_l2_'+WIN].mean().loc[list(SYSTEMS)]
        np.testing.assert_array_equal(wins.round(4), [.8799, .7552])
        np.testing.assert_allclose(l1[l1.group == 'C|S']['unit_l2_'+WIN], [.411], atol=.0005, rtol=0)
        print(l1[['system', 'group', 'pca100_'+WIN, 'unit_l2_'+WIN]], wins)
    write_json(OUT / ('anchors.json' if len(parts) == 2 else 'probe_checks.json'), checks)
    return checks


if __name__ == '__main__':
    aggregate()
