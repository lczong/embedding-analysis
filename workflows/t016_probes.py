"""Compute paired probe scores from frozen P2 IDs and P3 inputs, one route per job."""
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.preprocessing import normalize

from embedding_analysis.data import load_embedding
from embedding_analysis.experiments.boundary.metrics import target_silhouette
from embedding_analysis.experiments.multilabel.metrics import class_ba
from embedding_analysis.reduction import fit_pca
from t016_centroids import FILES, SOURCE, source, unit

OUT = SOURCE / 'outputs/_versions/pilot_t016_distance_audit'
P3 = SOURCE.parent / 'NAE/results/diagnostics/pilot_20261208_p3'
SYSTEMS = ['cazy', 'peptidase']
ROUTES = ['esm2'] + [f'esm2__l{i}-ft-ce' for i in range(3)]
ROLES = ['ood', 'shuffled', 'idr']


def read(path, expected=None):
    path = source(Path(path))
    if expected and FILES[str(path.resolve())] != expected:
        raise ValueError(f'Input checksum mismatch {path}')
    return load_embedding({'_root': '/'}, {'format': 'csv', 'path': str(path)})


def labels(path, system, ids):
    frame = pd.read_csv(source(Path(path)), sep='\t', dtype=str, keep_default_na=False)
    series = frame.set_index('sequence_id', verify_integrity=True)[system+'_class']
    return series.reindex(ids).fillna('').map(lambda x: '|'.join(sorted(set(x.split('|'))))).to_numpy()


def probability(x, y):
    if not len(x) or not len(y):
        raise ValueError('Empty comparison group')
    y = np.sort(y)
    return (np.searchsorted(y, x, 'left') + np.searchsorted(y, x, 'right')).mean() / (2*len(y))


def bas(x, centers):
    center = centers.mean(axis=0)
    radius = np.linalg.norm(centers-center, axis=1).mean()
    if not radius > 0:
        raise ValueError('Degenerate class centroids')
    return 1 - np.linalg.norm(x-center, axis=1)/radius


def score_bas(train, y, multi, groups, test, truth, renorm=False):
    centers = {c: train[y == c].mean(axis=0).astype(float) for c in np.unique(y)}
    scores = np.full(len(multi), np.nan)
    controls = []
    for group in np.unique(groups):
        classes = group.split('|')
        if len(classes) < 2 or not set(classes).issubset(centers):
            continue
        c = np.stack([centers[label] for label in classes])
        if renorm:
            c = unit(c)
        take = groups == group
        scores[take] = bas(multi[take], c)
        if len(c) == 2:
            a, b = [bas(test[truth == label], c) for label in classes]
            controls.append(dict(group=group, n=take.sum(), n_single_a=len(a), n_single_b=len(b),
                                 median_bas_single_a=np.median(a), median_bas_single_b=np.median(b),
                                 median_bas=np.median(scores[take]),
                                 auc_multi_above_single=np.mean([probability(scores[take], v) for v in (a, b)])))
    return scores, pd.DataFrame(controls)


def cosine_silhouette(x, ref):
    # Average 1 - dot product by linearity. Remove self before averaging.
    x = x.astype(float)
    within = (len(x)-1 - x @ x.sum(axis=0) + np.sum(x*x, axis=1))/(len(x)-1)
    between = 1 - x @ ref.mean(axis=0, dtype=float)
    scale = np.maximum(within, between)
    return np.divide(between-within, scale, out=np.zeros_like(scale), where=scale > 0)


def run(system, route):
    start = time.monotonic()
    dest = OUT/'scores'/system/route
    dest.mkdir(parents=True, exist_ok=True)
    root = SOURCE/f'outputs/{system}/_versions/pilot_20261208_p2'
    p2 = root/'artifacts/spaces'/route
    meta = json.loads(source(p2/'manifest.json').read_text())
    inputs = meta['inputs']
    if system == 'peptidase' and not inputs['ood']['path'].endswith('/non-peptidase-test_protein.embeddings.csv'):
        raise ValueError('Wrong peptidase OOD export')
    locked = json.loads(source(root/'artifacts/boundary_sampling.json').read_text())
    old = pd.read_csv(source(p2/'silhouette_samples.csv.gz'), float_precision='round_trip')
    p3 = P3/system/'bas'/route
    config = json.loads(source(p3/'run_manifest.json').read_text())['config']
    datasets = config['routes'][route]['datasets']
    if inputs['train']['path'] != datasets['train']['path']:
        raise ValueError('P2/P3 train mismatch')

    def load(role):
        return read(inputs[role]['path'], inputs[role]['sha256'])

    train = load('train')
    print(system, route, train.values.shape, 'PCA', flush=True)
    pipe, ref = fit_pca(train.values, 100, 42)
    native = normalize(train.values)
    y = labels(config['metadata']['files']['train'], system, train.ids)
    del train
    multi = read(datasets['multi']['path'])
    test = load('test')
    groups = labels(config['metadata']['files']['multi'], system, multi.ids)
    truth = labels(next((SOURCE/'data'/system/'metadata').glob('*test.labels.tsv')), system, test.ids)
    if '' in y or '' in groups:
        raise ValueError('Missing label')
    anchor = pd.read_csv(source(p3/'scores.csv'), float_precision='round_trip').set_index('sequence_id')
    anchor = anchor.loc[multi.ids]
    np.testing.assert_array_equal(groups, anchor.class_label)
    scores = pd.DataFrame(dict(sequence_id=multi.ids, group=groups, pca=anchor.ba_score.to_numpy()))
    controls = []
    for mode in ['refit', 'native', 'unit_centroid']:
        transform = pipe.transform if mode == 'refit' else normalize
        x = ref if mode == 'refit' else native
        q, t = [transform(e.values).astype(np.float32) for e in [multi, test]]
        scores[mode], control = score_bas(x, y, q, groups, t, truth, mode == 'unit_centroid')
        if mode == 'refit':
            original = class_ba(x, y, q, groups)
            np.testing.assert_allclose(scores[mode], original.ba_score, atol=1e-12, rtol=0)
        controls.append(control.assign(mode=mode))
    scores.to_csv(dest/'bas.csv.gz', index=False)
    pd.concat(controls).to_csv(dest/'controls.csv', index=False)
    print('BAS max refit deviation', (scores.refit-scores.pca).abs().max(), flush=True)
    frames = []
    for role in ROLES:
        ids = locked[role]['ids']
        frame = old[old.dataset_role == role].copy()
        if len(ids) != 3145 or len(set(ids)) != 3145 or frame.sequence_id.tolist() != ids:
            raise ValueError('P2 sample mismatch')
        target = load(role).take(ids).values
        frame['refit'] = target_silhouette(pipe.transform(target).astype(np.float32), ref)
        print(role, 'PCA max refit deviation', (frame.refit-frame.silhouette).abs().max(), flush=True)
        target = normalize(target)
        frame['native'] = target_silhouette(target, native)
        frame['cosine'] = cosine_silhouette(target, native)
        frames.append(frame)
    pd.concat(frames).rename(columns={'silhouette':'pca', 'dataset_role':'group'}).to_csv(
        dest/'boundary.csv.gz', index=False)
    manifest = dict(inputs=FILES, system=system, route=route, space=meta['space'],
                    pca_variance=meta['pca100_explained_variance'],
                    refit_variance=float(pipe['pca'].explained_variance_ratio_.sum()),
                    ood_sha256=inputs['ood']['sha256'], unlabeled_test=int((truth == '').sum()),
                    python=platform.python_version(), sklearn=sklearn.__version__, numpy=np.__version__,
                    pandas=pd.__version__, threads=os.environ.get('OMP_NUM_THREADS'), seconds=time.monotonic()-start)
    (dest/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')


if __name__ == '__main__':
    i = int(sys.argv[1])
    run(SYSTEMS[i//4], ROUTES[i%4])
