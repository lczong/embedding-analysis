"""Matched old/new estimates, order changes (including ties) and writing cautions."""
import numpy as np
import pandas as pd

from unit_l2_tables import OUT, COLUMNS, ROUTES, SYSTEMS, WIN, main_pairs, read
from unit_l2_render import REVIEW, panels
from embedding_analysis.publication.figures import selected_performance


def changed_peers(frame, dimension):
    """Distinguish reversals from ties even when changes cancel in a rank sum."""
    def relations(a):
        return np.sign(a[:, None] - a[None, :])
    before, after = [relations(frame[col].to_numpy()) for col in ('old', 'new')]
    names = frame[dimension].to_numpy()
    return [', '.join(names[change]) for change in (before != after)]


def ranks(frame, keys, name, dimension, include):
    eligible = frame.loc[include & frame.old.notna() & frame.new.notna()]
    for mode in ('old', 'new'):
        frame[name+'_'+mode] = eligible.groupby(keys)[mode].rank(ascending=False, method='min')
    frame[name+'_changed_peers'] = ''
    for _, group in eligible.groupby(keys):
        frame.loc[group.index, name+'_changed_peers'] = changed_peers(group, dimension)


def performance(system):
    base = OUT/'performance'/system
    keys = ['task', 'section', 'label', 'method', 'metric']
    new = read(base/'metrics.csv')
    old = read(base/'raw/metrics.csv')
    original = read(base/'original_metrics.csv')
    ids = {}
    for fig, letter, spec, _, _ in panels():
        if spec['kind'] == 'performance' and spec['source']['system'] == system:
            for key in selected_performance(new, spec['selection'])[keys].itertuples(index=False, name=None):
                ids.setdefault(key, []).append(fig+letter)
    def indexed(data):
        return data.set_index(keys, verify_integrity=True)
    out = indexed(new)
    out['old'] = indexed(old).value
    out['old_panel'] = indexed(original).value
    out['panel'] = [','.join(ids.get(key, [])) for key in out.index]
    out['n'] = out.test_samples.fillna(out.support).fillna(out.included_samples)
    out = out.reset_index().rename(columns={'value': 'new', 'label': 'group'})
    out['route'] = out.method
    out['domain'], out['units'] = 'performance', 'pp'
    out['main'] = out.panel.ne('')
    out['note'] = ''
    out.loc[out.n == 0, 'note'] = 'N/A (no test families in this bin).'
    if system == 'peptidase':
        body = out.group.eq('body') & out.method.str.contains('nca')
        out.loc[body & out.metric.eq('Accuracy'), 'note'] = (
            'Body accuracy reverses. Direct 94.67% > L1c 93.79%. Macro-F1 still favours L1c.')
        out.loc[body & out.metric.eq('Macro-F1'), 'note'] = 'L1c body Macro-F1 drops 2.13 pp.'
    else:
        out.loc[out.group.eq('tail') & out.metric.eq('Accuracy') & out.method.str.contains('nca'),
                'note'] = 'Only 148 test sequences. Direct +6.08 pp, L1c +4.05 pp.'
    return out


def probes(system, kind):
    base = OUT/kind/system
    group, _ = COLUMNS[kind]
    keys = ['route', group]
    old = read(base/'pca100/summary.csv').set_index(keys, verify_integrity=True)
    new = read(base/'summary.csv').set_index(keys, verify_integrity=True)
    pd.testing.assert_series_equal(old.n, new.n)
    frames = []
    for col in ['median', 'mean']:
        frames.append(pd.DataFrame(dict(old=old[col], new=new[col], n=new.n, metric=col)).reset_index())
    out = pd.concat(frames, ignore_index=True).rename(columns={group: 'group'})
    out['units'] = 'score'
    out['main'] = out.route.ne('esm2')
    if kind == 'multilabel':
        out['main'] &= out.group.isin(main_pairs(system))
        controls = read(base/'bas_single_class_test_control.csv')
        for metric in [WIN, 'median_bas_single_a', 'median_bas_single_b']:
            sub = controls[['route', 'group', 'n', 'main']].copy()
            sub['metric'] = metric
            sub['old'], sub['new'] = controls['pca100_'+metric], controls['unit_l2_'+metric]
            sub['units'] = 'probability' if metric == WIN else 'score'
            sub['main'] = False
            out = pd.concat([out, sub], ignore_index=True)
    out['old_panel'] = out.old
    out['domain'], out['section'], out['task'] = kind, 'summary', 'probe'
    out['note'] = ''
    out['panel'] = ''
    for fig, letter, spec, _, _ in panels():
        if spec['source']['system'] == system and spec['source']['workflow'] == kind:
            out.loc[out.main, 'panel'] = fig+letter
    if system == 'cazy':
        out.loc[out.route.eq('esm2') & out.group.eq('ood') & out.metric.eq('median'), 'note'] = (
            'ESM2 reference only. OOD median changes sign (+0.035 to -0.018).')
    else:
        out.loc[out.route.eq(ROUTES[2]) & out.group.eq('C|S') & out.metric.eq(WIN), 'note'] = (
            'C|S wins 41.1% against matched single classes. Five of six main L1 pairs exceed 50%.')
        out.loc[out.route.eq(ROUTES[2]) & out.group.eq('N|S') & out.metric.eq(WIN), 'note'] = (
            'N|S declines from 98.0% to 71.1%.')
        out.loc[out.route.eq(ROUTES[3]) & out.group.eq('C|M') & out.metric.eq('median'), 'note'] = (
            'C|M sample ranks can change despite stable between-level ordering.')
    return out


def differences():
    frames = []
    for system in SYSTEMS:
        for frame in [performance(system), *(probes(system, k) for k in COLUMNS)]:
            frames.append(frame.assign(system=system))
    data = pd.concat(frames, ignore_index=True)
    keys = ['system', 'domain', 'task', 'section', 'metric']
    ranks(data, keys+['group'], 'route_rank', 'route', data.route.ne('esm2'))
    ranks(data, keys+['group'], 'all_route_rank', 'route', data.route.notna())
    ranks(data, keys+['route'], 'group_rank', 'group', data.group.ne('overall'))
    data['rank_change'] = data.filter(like='_changed_peers').ne('').any(axis=1)
    data['sign_flip'] = data.old * data.new < 0
    data['cross_half'] = data.metric.eq(WIN) & ((data.old-.5)*(data.new-.5) < 0)
    data['delta'] = data.new - data.old
    data['panel_delta'] = data.new - data.old_panel
    data['n'] = data.n.astype(int)
    cols = ['panel', 'system', 'domain', 'task', 'section', 'group', 'route', 'metric', 'n',
            'units', 'old', 'new', 'delta', 'old_panel', 'panel_delta', 'rank_change',
            'sign_flip', 'cross_half', 'note']
    result = data[cols + [c for c in data if '_rank_' in c]]
    if result.loc[result.n > 0, ['old', 'new', 'old_panel']].isna().any().any():
        raise ValueError('Missing comparison')
    result.to_csv(REVIEW/'fig2_5_before_after_diff.csv', index=False)
    return result


if __name__ == '__main__':
    differences()
