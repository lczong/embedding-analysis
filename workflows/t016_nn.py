"""Part A. One CPU job per system. Use exact exhaustive search throughout."""
import json
import sys
import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score

from t016_centroids import FILES, SOURCE, source, unit

PERF = SOURCE.parent / 'protein-embedding-resolution-dev/results/test_performance_20260929'
OUT = SOURCE / 'outputs/_versions/pilot_t016_distance_audit/part_a_1nn'


def read(info, stats):
    path = Path(info['path'])
    if path.stat().st_size != info['size'] or path.resolve() != Path(info['resolved_path']):
        raise ValueError(path)
    if str(path.resolve()) not in FILES:
        source(path)
    ids, blocks = [], []
    for frame in pd.read_csv(path, header=None, chunksize=4096, dtype={0: str}):
        ids.extend(frame[0])
        blocks.append(frame.iloc[:, 1:].to_numpy(dtype=np.float32))
    x = np.ascontiguousarray(np.concatenate(blocks))
    norms = np.linalg.norm(x, axis=1)
    if not np.isfinite(norms).all() or norms.min() <= 0 or len(set(ids)) != len(ids):
        raise ValueError(path)
    stats[str(path)] = dict(path=str(path), sha256=FILES[str(path.resolve())], rows=len(x),
                            dim=x.shape[1], minimum=norms.min(), median=np.median(norms),
                            p95=np.quantile(norms, .95), maximum=norms.max(), cv=norms.std()/norms.mean())
    return np.array(ids), x


def search(ids, x, q):
    # FlatL2 breaks equal distances by insertion order for k=1.
    order = np.argsort(ids, kind='stable')
    index = faiss.IndexFlatL2(x.shape[1])
    index.add(x[order])
    dist, idx = index.search(q, 1)
    return ids[order[idx[:, 0]]], np.sqrt(np.maximum(0, dist[:, 0].astype(float)))


def measures(y, pred, labels):
    p, r, f, n = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    return dict(accuracy=np.average(r, weights=n), macro_p=p.mean(), macro_r=r.mean(),
                macro_f1=f.mean(), weighted_f1=np.average(f, weights=n))


def reference(report, level, method, group):
    section = report.split('## '+level+' ')[1].split('\n## ')[0]
    for line in section.splitlines():
        cells = [s.strip() for s in line.strip('|').split('|')]
        i = 0 if group == 'all' else 3
        if len(cells) > i and cells[i] == method and (i == 0 or cells[0] == group):
            return np.array([np.nan if v == 'N/A' else float(v.rstrip('%')) for v in cells[i+1:]])
    raise ValueError((level, method, group))


def run(system):
    start = time.monotonic()
    folder = OUT / system
    folder.mkdir(parents=True, exist_ok=True)
    data = SOURCE / 'data' / system
    report = source(data / f'performance/reports/{system}_no_head.md').read_text()
    prov = json.loads(source(PERF / f'artifacts/{system}/provenance.json').read_text())
    train = pd.read_csv(source(next((data/'metadata').glob('*train.metadata.tsv'))),
                        sep='\t', dtype=str).set_index('sequence_id', verify_integrity=True)
    stats, summary, bins, agreements = {}, [], [], []
    for key, inputs in prov['sources'].items():
        if not key.endswith('_1nn'):
            continue
        task, method = key.split('_', 1)
        level = dict(binary='L0', l1='L1', family='L2')[task]
        print(system, key, 'loading', flush=True)
        truth = pd.read_csv(source(PERF / f'{system}_{task}_predictions.csv'),
                            dtype=str).set_index('id', verify_integrity=True)
        ids, x = read(inputs['train'][0], stats)
        qids, q = read(inputs['test'][0], stats)
        if set(ids) != set(train.index):
            raise ValueError('Positive training set mismatch')
        if task == 'binary':
            negids, neg = read(inputs['train'][1], stats)
            other, nq = read(inputs['test'][1], stats)
            qids, q = np.concatenate([qids, other]), np.vstack([q, nq])
        else:
            labels = train[system + ('_class' if task == 'l1' else '_family')]
        if len(set(qids)) != len(qids) or set(qids) != set(truth.index):
            raise ValueError('Query ID mismatch')
        truth = truth.loc[qids]
        if task == 'family':
            valid = truth.ground_truth.isin(labels)
            np.testing.assert_array_equal(valid, truth.evaluation_status.eq('known'))
            truth, q = truth[valid], q[valid.to_numpy()]
        y = truth.ground_truth.to_numpy()
        groups = {'all': np.unique(y)}
        if task == 'family':
            counts = labels.value_counts().reindex(groups['all'])
            for name, mask in [('head', counts > 100), ('body', counts.between(11, 100)), ('tail', counts <= 10)]:
                groups[name] = counts[mask].index.to_numpy()
        rows = {g: dict(system=system, level=level, method=method, group=g,
                        n=int(np.isin(y, lab).sum())) for g, lab in groups.items()}
        predictions = {}
        for mode in ['raw', 'unit']:
            print(system, key, mode, flush=True)
            if mode == 'unit':
                x, q = unit(x), unit(q)
                if task == 'binary':
                    neg = unit(neg)
            nearest, d = search(ids, x, q)
            if task == 'binary':
                negref, dn = search(negids, neg, q)
                positive = (d < dn) | ((d == dn) & (nearest < negref))
                pred = np.where(positive, system, 'non-'+system)
                score = np.divide(dn, d+dn, out=np.full(len(d), .5), where=d+dn > 0)
            else:
                pred = labels.loc[nearest].to_numpy()
            predictions[mode] = pred
            for group, lab in groups.items():
                if not len(lab):
                    if not np.isnan(reference(report, level, method, group)).all():
                        raise ValueError('Unexpected empty bin')
                    continue
                metrics = measures(y, pred, lab)
                if task == 'binary':
                    metrics.update(auroc=roc_auc_score(y == system, score),
                                   auprc=average_precision_score(y == system, score))
                row = rows[group]
                if mode == 'raw':
                    anchor = reference(report, level, method, group)
                    row['max_error_pp'] = np.max(np.abs(np.array(list(metrics.values()))*100-anchor))
                for metric, value in metrics.items():
                    row[mode+'_'+metric] = value
                    if mode == 'unit':
                        row['delta_pp_'+metric] = 100*(value-row['raw_'+metric])
        summary.append(rows.pop('all'))
        bins.extend(rows.values())
        agreements.append(dict(system=system, level=level, method=method, n=len(y),
                               agreement=np.mean(predictions['raw'] == predictions['unit']),
                               raw_vs_export=np.mean(predictions['raw'] == truth[method+'_label'])))
        for name, records in [('summary', summary), ('bins', bins), ('agreement', agreements)]:
            if records:
                pd.DataFrame(records).to_csv(folder/f'raw_vs_l2_1nn_{name}.csv', index=False)
        pd.DataFrame(stats.values()).to_csv(folder/'norms.csv', index=False)
        if task == 'binary':
            del neg
        del x, q
    error = max(row['max_error_pp'] for row in summary+bins if row['n'])
    manifest = dict(inputs=FILES, max_error_pp=error, seconds=time.monotonic()-start,
                    faiss=faiss.__version__, numpy=np.__version__, pandas=pd.__version__)
    (folder/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    if error > .01 or len(summary) != 8 or len(bins) != 12:
        raise ValueError(f'Check coverage or anchors: {error} pp')


if __name__ == '__main__':
    run(sys.argv[1])
