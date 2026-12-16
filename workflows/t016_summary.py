"""Validate all four audits and aggregate only complete paired results."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from t016_centroids import FILES, SOURCE, source
from t016_probes import OUT, P3, ROUTES, SYSTEMS

MAIN = {'cazy': 'CBM|GH CBM|PL AA|CBM CBM|CE GH|GT CBM|GT'.split(),
        'peptidase': 'C|M C|N C|S N|S M|S S|T'.split()}
A = OUT/'part_a_1nn'
B = OUT/'part_b_silhouette'
C = OUT/'part_c_bas'
D = OUT/'part_d_centroid_norm'


def error(x, y):
    np.testing.assert_allclose(x, y, atol=9.999e-13, rtol=0)
    return float(np.nanmax(np.abs(np.asarray(x)-np.asarray(y))))


def summary(x, boundary):
    a, b, c = np.quantile(x, [.25, .5, .75])
    stats = dict(n=len(x), mean=x.mean(), median=b, q1=a, q3=c, iqr=c-a)
    if boundary:
        stats.update(frac_lt_neg02=(x < -.2).mean())
    else:
        stats.update(frac_lt_neg7=(x < -7).mean(), frac_lt_neg07=(x < -.7).mean())
    return stats


def correlate(x, y):
    valid = len(x) > 1 and np.ptp(x) > 0 and np.ptp(y) > 0
    return dict(pearson=pearsonr(x, y).statistic if valid else np.nan,
                spearman=spearmanr(x, y).statistic if valid else np.nan,
                max_abs_diff=np.max(abs(x-y)), median_shift=np.median(y)-np.median(x),
                mean_shift=y.mean()-x.mean())


def compare_order(table, dimension, value):
    dims = ['system', 'group' if dimension == 'route' else 'route']
    records = []
    for key, frame in table.groupby(dims):
        pivot = frame.pivot(index=dimension, columns='mode', values=value)
        if dimension == 'route':
            pivot = pivot.loc[ROUTES[1:]]
        for mode in pivot.columns.drop('pca'):
            row = dict(zip(dims, key), mode=mode)
            for col in ['pca', mode]:
                row[f'{dimension}_{value}_'+('before' if col == 'pca' else 'after')] = (
                    ' > '.join(pivot[col].sort_values(ascending=False).index))
            row[f'{dimension}_{value}_preserved'] = pivot[mode].rank().equals(pivot.pca.rank())
            records.append(row)
    return pd.DataFrame(records)


def anchors(system, route, space, boundary, scores, controls):
    root = SOURCE/f'outputs/{system}/_versions/pilot_20261208_p2'
    p2 = pd.read_csv(source(root/'tables/silhouette_summary.csv'))
    p2 = p2[p2.space == space].set_index('dataset_role').sort_index()
    p3 = pd.read_csv(source(P3/system/'bas'/route/'summary.csv')).set_index('class_label').sort_index()
    diagnostic = pd.read_csv(source(P3/system/'bas_diagnostic'/f'{route}.csv')).set_index(
        'class_combination').sort_index()
    control = controls[controls['mode']=='refit'].set_index('group').sort_index()
    columns = diagnostic.columns.intersection(control.columns)
    b = boundary.groupby('group').pca.agg(['count', 'mean', 'median'])
    c = scores.groupby('group').pca.describe()
    for left, right in [(b,p2), (c,p3), (control,diagnostic)]:
        np.testing.assert_array_equal(left.index, right.index)
    return dict(system=system, route=route,
                silhouette_samples=error(boundary.refit, boundary.pca),
                silhouette_summary=error(b, p2[b.columns]),
                bas_samples=error(scores.refit, scores.pca),
                bas_summary=error(c, p3[c.columns]),
                control=error(control[columns], diagnostic[columns]))


def aggregate():
    B.mkdir(exist_ok=True)
    C.mkdir(exist_ok=True)
    manifests = {}
    for name, size in [('raw_vs_l2_1nn_summary',16), ('raw_vs_l2_1nn_agreement',16),
                       ('raw_vs_l2_1nn_bins',24), ('norms',32)]:
        combined = pd.concat([pd.read_csv(A/s/(name+'.csv')).assign(system=s) for s in SYSTEMS])
        if len(combined) != size:
            raise ValueError(name)
        if 'max_error_pp' in combined:
            errs = combined.loc[combined.n > 0, 'max_error_pp']
            if not errs.le(.01).all():
                raise ValueError('1-NN anchor failed')
        combined.to_csv(A/(name+'.csv'), index=False)
    for folder in [D, *[A/s for s in SYSTEMS]]:
        manifests[str(folder.relative_to(OUT))] = json.loads((folder/'manifest.json').read_text())
    rows, corr, controls, checks = {B:[], C:[]}, {B:[], C:[]}, [], []
    for system in SYSTEMS:
        for route in ROUTES:
            path = OUT/'scores'/system/route
            m = json.loads((path/'manifest.json').read_text())
            manifests[str(path.relative_to(OUT))] = m
            b, c, single = [pd.read_csv(path/f, float_precision='round_trip')
                            for f in ['boundary.csv.gz', 'bas.csv.gz', 'controls.csv']]
            checks.append(anchors(system, route, m['space'], b, c, single))
            single['main'] = single.group.isin(MAIN[system])
            single['mode'] = single['mode'].replace({'refit':'pca'})
            controls.append(single.assign(system=system, route=route))
            for dest, frame, alt in [(B,b,'cosine'), (C,c,'unit_centroid')]:
                if dest == C and not set(MAIN[system]).issubset(frame.group.unique()):
                    raise ValueError('Missing main pair')
                for group, g in frame.groupby('group'):
                    key = dict(system=system, route=route, group=group, pca_variance=m['pca_variance'])
                    if dest == C:
                        key.update(main=group in MAIN[system])
                    x = g.pca.to_numpy()
                    for mode in ['pca','native',alt]:
                        y = g[mode].to_numpy()
                        if not np.isfinite(y).all():
                            raise ValueError(key)
                        rows[dest].append(dict(**key, mode=mode, **summary(y, dest == B)))
                        if mode != 'pca':
                            corr[dest].append(dict(**key, mode=mode, n=len(y), **correlate(x,y)))
    pd.concat(controls).to_csv(C/'bas_single_class_test_control.csv', index=False)
    pd.DataFrame(checks).to_csv(OUT/'anchor_checks.csv', index=False)
    for dest, stem in [(B,'boundary_silhouette'),(C,'bas_pca100_vs_native_l2')]:
        data = pd.DataFrame(rows[dest])
        comparisons = pd.DataFrame(corr[dest])
        for dim in (['route','group'] if dest == B else ['route']):
            for value in ['mean','median']:
                comparisons = comparisons.merge(compare_order(data, dim, value),
                                                how='left', validate='many_to_one')
        data.to_csv(dest/(stem+('_comparison.csv' if dest == B else '_summary.csv')), index=False)
        comparisons.to_csv(dest/(stem+'_correlation.csv'), index=False)
    for f in Path('configs').glob('*.json'):
        if f.stem in ['defaults', *SYSTEMS, *[s+'_held_out' for s in SYSTEMS]]:
            source(f)
    scripts = {str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in Path('workflows').glob('t016*')}
    result = dict(baseline='c903b9a', scripts=scripts, supplemental_inputs=FILES, anchors=checks,
                  runs=manifests, reference='GPFS P2 and P3, local paper tables not available',
                  jobs={'A':55878434,'BC':56416971})
    (OUT/'manifest.json').write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    aggregate()
