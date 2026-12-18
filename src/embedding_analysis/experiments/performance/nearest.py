"""Exact train-reference, test-query classification from recorded CSV exports."""
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score

from ...data import validate_ids
from .tables import CLASS, OVERALL, METHODS_BY_TASK, read_report

TASKS = {'binary': 'L0', 'l1': 'L1', 'family': 'L2'}
RANKING = ['AUROC', 'AUPRC (AP)']


def matrix(info, verify):
    path = verify(Path(info['path']))
    if path.resolve() != Path(info['resolved_path']) or path.stat().st_size != info['size']:
        raise ValueError(f'Changed export: {path}')
    ids, blocks = [], []
    for frame in pd.read_csv(path, header=None, chunksize=4096, dtype={0: str}):
        ids.extend(frame[0])
        blocks.append(frame.iloc[:, 1:].to_numpy(dtype=np.float32))
    return validate_ids(ids, path), np.ascontiguousarray(np.concatenate(blocks))


def transform(x, mode):
    x = np.ascontiguousarray(x, dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite vector')
    if mode == 'raw':
        return x
    if mode != 'unit_l2':
        raise ValueError(mode)
    lengths = np.linalg.norm(x, axis=1, keepdims=True)
    if not (np.isfinite(lengths) & (lengths > 0)).all():
        raise ValueError('Invalid row norm')
    return x / lengths


def nearest(ids, train, query, mode):
    # FlatL2 keeps the first row for a tie at k=1. Sort before insertion.
    order = np.argsort(ids, kind='stable')
    index = faiss.IndexFlatL2(train.shape[1])
    index.add(transform(train, mode)[order])
    dist, idx = index.search(query, 1)
    if (idx < 0).any():
        raise ValueError('No finite nearest neighbour')
    return ids[order[idx[:, 0]]], np.sqrt(np.maximum(0, dist[:, 0].astype(float)))


def binary(positive, negative):
    ref, d = positive
    other, dn = negative
    choice = (d < dn) | ((d == dn) & (ref < other))
    score = np.divide(dn, d + dn, out=np.full(len(d), .5), where=d + dn > 0)
    return choice, score


def measures(y, pred, labels):
    # Retain all predictions, including false positives originating outside the bin.
    if not len(labels):
        return [np.nan] * len(OVERALL)
    p, r, f, n = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    return [np.average(r, weights=n), p.mean(), r.mean(), f.mean(), np.average(f, weights=n)]


def bins(counts):
    return {'head': counts[counts > 100], 'body': counts[counts.between(11, 100)],
            'tail': counts[counts <= 10]}


def evaluate(system, task, inputs, train, truth, verify, modes):
    ids, x = matrix(inputs['train'][0], verify)
    qids, q = matrix(inputs['test'][0], verify)
    if set(ids) != set(train.index):
        raise ValueError('Positive train ID mismatch')
    if task == 'binary':
        nids, neg = matrix(inputs['train'][1], verify)
        other, nq = matrix(inputs['test'][1], verify)
        validate_ids(np.concatenate([ids, nids]), 'binary reference')
        qids, q = np.concatenate([qids, other]), np.vstack([q, nq])
    else:
        labels = train[system + ('_class' if task == 'l1' else '_family')]
    if len(qids) != len(truth) or set(qids) != set(truth.index):
        raise ValueError('Query ID mismatch')
    truth = truth.loc[qids]
    excluded = []
    if task == 'family':
        valid = truth.ground_truth.isin(labels)
        np.testing.assert_array_equal(valid, truth.evaluation_status.eq('known'))
        excluded = sorted(truth.loc[~valid, 'ground_truth'])
        truth, q = truth[valid], q[valid.to_numpy()]
    y = truth.ground_truth.to_numpy()
    classes = np.unique(y)
    for mode in modes:
        query = transform(q, mode)
        positive = nearest(ids, x, query, mode)
        if task == 'binary':
            choice, score = binary(positive, nearest(nids, neg, query, mode))
            pred = np.where(choice, system, 'non-' + system)
        else:
            pred = labels.loc[positive[0]].to_numpy()
        overall = measures(y, pred, classes)
        if task == 'binary':
            overall += [roc_auc_score(y == system, score), average_precision_score(y == system, score)]
        rows = {'overall': [([], overall)]}
        if task == 'family':
            counts = labels.value_counts().reindex(classes)
            rows['bins'] = [([name, len(group), int(np.isin(y, group.index).sum())],
                             measures(y, pred, group.index.to_numpy()))
                            for name, group in bins(counts).items()]
        else:
            p, r, f, support = precision_recall_fscore_support(y, pred, labels=classes, zero_division=0)
            rows['classes'] = [([c, n], [a, b, v]) for c, n, a, b, v in zip(classes, support, p, r, f)]
        yield mode, rows, excluded


def write_tables(cfg, records, counts, mode, folder):
    system = cfg['system']
    folder.mkdir(parents=True, exist_ok=False)
    lines = [f'# {system} Test 1-NN ({mode})', '',
             'Exact Euclidean search against train. Ties use the smallest reference ID.',
             'L0 score = d_neg / (d_pos + d_neg), with 0.5 for two zero distances.',
             'Bins use train counts (>100, 11–100, 1–10) and all known test predictions.', '']

    def row(values):
        lines.append('| ' + ' | '.join(map(str, values)) + ' |')

    for level, methods in METHODS_BY_TASK.items():
        total, excluded = counts[level]
        lines.extend([f'## {level} classification', '',
                      f'总样本 {total:,}，纳入指标 {total-len(excluded):,}。', ''])
        if excluded:
            lines.extend(['Excluded unknown families — ' + ', '.join(excluded), ''])
        for section, info in records[level, methods[0]].items():
            if section == 'classes':
                lines.extend(['### 各类指标', ''])
            if section == 'bins':
                lines.extend(['### Head / body / tail', ''])
            fields = {'overall': [], 'classes': ['Class', 'Support'],
                      'bins': ['Bin', 'Test families', 'Test samples']}[section]
            metrics = CLASS if section == 'classes' else OVERALL + (RANKING if level == 'L0' else [])
            header = fields + ['方法'] + metrics
            row(header)
            row(['---'] * len(header))
            for i in range(len(info)):
                for method in methods:
                    key, values = records[level, method][section][i]
                    row(key + [method] + ['N/A' if np.isnan(v) else f'{100*v}%' for v in values])
            lines.append('')
    report = folder / f'{system}_{mode}_no_head.md'
    report.write_text('\n'.join(lines))
    metrics = read_report(report, cfg)
    for name, data in [('metrics', metrics), ('summary', metrics[metrics.section == 'overall']),
                       ('bins', metrics[metrics.section == 'bins'])]:
        data.to_csv(folder / f'{name}.csv', index=False)


def compute(cfg, provenance, exports, train_file, folder, verify, modes=('unit_l2', 'raw')):
    system = cfg['system']
    train = pd.read_csv(verify(train_file), sep='\t', dtype=str).set_index('sequence_id', verify_integrity=True)
    counts, records = {}, {mode: {} for mode in modes}
    for key, inputs in provenance['sources'].items():
        if not key.endswith('_1nn'):
            continue
        task, method = key.split('_', 1)
        level = TASKS[task]
        print(system, level, method, flush=True)
        truth = pd.read_csv(verify(exports / f'{system}_{task}_predictions.csv'),
                            dtype=str).set_index('id', verify_integrity=True)
        for mode, rows, excluded in evaluate(system, task, inputs, train, truth, verify, modes):
            if counts.setdefault(level, (len(truth), excluded)) != (len(truth), excluded):
                raise ValueError('Inconsistent exclusions')
            records[mode][level, method] = rows
    for mode, tables in records.items():
        write_tables(cfg, tables, counts, mode, folder / mode)
    return counts
