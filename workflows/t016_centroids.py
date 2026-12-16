"""T016 D. Run with PYTHONPATH=src python workflows/t016_centroids.py."""
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

from embedding_analysis.experiments.centroid.metrics import NAE, family_scores
from embedding_analysis.experiments.held_out.bootstrap import family_draws, sign_counts, summarize_family
from embedding_analysis.experiments.held_out.centroid_nae import centroids, score_queries
from embedding_analysis.experiments.held_out.data import read_metadata
from embedding_analysis.experiments.held_out.neighbors import centroid_neighbors

SOURCE = Path(__file__).resolve().parents[2] / 'embedding-analysis'
OUT = SOURCE / 'outputs/_versions/pilot_t016_distance_audit/part_d_centroid_norm'
ROUTES = dict(esm2='esm2', direct_nca='esm2__l2-frozen-nca',
              l1_conditioned_nca='esm2__l1-ft-ce__l2-frozen-nca')
KS = [1, 3, 5, 10, 15]
FILES = {}
ERRORS = []


def source(path):
    with path.open('rb') as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(2**20), b''):
            digest.update(block)
    FILES[str(path.resolve())] = digest.hexdigest()
    return path


def check(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=0.99999e-12)
    ERRORS.append(float(np.max(np.abs(np.asarray(actual) - np.asarray(expected)))))


def unit(x):
    lengths = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.all(np.isfinite(lengths) & (lengths > 0)):
        raise ValueError('Invalid centroid')
    return x / lengths


def load(system, fig, model, folder):
    route = ROUTES[model]
    if fig == 5:
        frame = pd.read_csv(source(folder / f'artifacts/{route}/metrics/centroids.csv'),
                            float_precision='round_trip')
        labels = frame.iloc[:, :3]
        centers = frame.iloc[:, 3:].to_numpy(dtype=float)
        anchor = pd.read_csv(source(folder / f'tables/{route}/centroid_nae_by_family.csv'))
        expected = anchor.pivot(index='family_label', columns='k', values=NAE)

        def score(c):
            return family_scores(c, labels, KS).pivot(index='family_label', columns='k', values=NAE)
    else:
        path = folder / 'artifacts'
        centers = np.load(source(path / model / 'centroids.npz'))['centers']
        labels = pd.read_csv(source(path / model / 'centroid_labels.csv'))
        queries = np.load(source(path / 'cache' / model / 'held_out.npy'))
        meta = next((SOURCE / 'data' / system / 'metadata').glob('*unseen.metadata.tsv'))
        held = read_metadata(source(meta), ['sequence_id', system+'_class', system+'_family'])
        anchor = pd.read_csv(source(folder / 'tables/centroid_nae_per_family.csv'))
        expected = anchor[anchor.model == model].pivot(index='cazy_family', columns='M', values='nae')

        def score(c):
            order, _ = centroid_neighbors(queries, c, max(KS))
            scores = score_queries(held, labels.cazy_class, order, KS)
            frame = scores.groupby('cazy_family')[[f'nae_M{k}' for k in KS]].mean()
            frame.columns = KS
            return frame

    # Rebuild float64 means from the row-normalized, ID-sorted train cache.
    artifacts = SOURCE / 'outputs' / system / 'held-out/artifacts'
    train = np.load(source(artifacts / 'cache' / model / 'train.npy'), mmap_mode='r')
    meta = next((SOURCE / 'data' / system / 'metadata').glob('*train.metadata.tsv'))
    training = read_metadata(source(meta), ['sequence_id', system+'_class', system+'_family'])
    rebuilt, names = centroids(train, training)
    np.testing.assert_array_equal(names.cazy_family, labels.iloc[:, 0])
    np.testing.assert_array_equal(names.cazy_class, labels.iloc[:, 1])
    if fig == 6:
        check(rebuilt, centers)
    else:
        check(score(centers), score(rebuilt))
        check(score(unit(centers)), score(unit(rebuilt)))
    centers = rebuilt
    raw = score(centers)
    pd.testing.assert_index_equal(raw.index, expected.index)
    check(raw, expected[KS])
    return raw, score(unit(centers)), np.linalg.norm(centers, axis=1)


def anchors(folder, fig):
    tables = folder / 'tables'
    if fig == 5:
        means = pd.read_csv(source(tables / 'summary/summary.csv'))
        means = means[means.metric == NAE].rename(columns=dict(value='mean', ci_low='ci_lo', ci_high='ci_hi'))
        effects = pd.read_csv(source(tables / 'summary/paired_effects.csv'))
        return means.set_index(['route', 'k']), effects.set_index(['route', 'baseline', 'k'])
    means = pd.read_csv(source(tables / 'centroid_nae_summary.csv'))
    effects = pd.read_csv(source(tables / 'centroid_nae_paired_effects.csv'))
    return means.set_index(['model', 'M']), effects.set_index(['model', 'baseline', 'M'])


def compare(system, fig, n, distributions):
    folder = SOURCE / 'outputs' / system / ('centroid' if fig == 5 else 'held-out')
    means, effects = anchors(folder, fig)
    draws = family_draws(n, 50000, 42)
    values = {}
    for model in ROUTES:
        raw, normalized, lengths = load(system, fig, model, folder)
        if len(raw) != n or raw.isna().any().any() or normalized.isna().any().any():
            raise ValueError('Unexpected family coverage')
        distributions.append(dict(system=system, fig=fig, model=model, n=len(lengths),
                                  minimum=lengths.min(), median=np.median(lengths), maximum=lengths.max()))
        values[model] = (raw, normalized)
    if fig == 6:
        stored = np.load(source(folder / 'artifacts/parent_bootstrap_indices.npz'))
        np.testing.assert_array_equal(stored['indices'], draws)
        np.testing.assert_array_equal(stored['families'], raw.index)
    values['L1c-Direct'] = tuple(a-b for a, b in zip(values['l1_conditioned_nca'], values['direct_nca']))
    names = ROUTES if fig == 5 else {m: m for m in ROUTES}
    for model, (raw, normalized) in values.items():
        for k in KS:
            shift = normalized[k] - raw[k]
            row = dict(system=system, model=model, k=k, n=n, max_abs_family=shift.abs().max(),
                       max_family=shift.abs().idxmax() if shift.abs().max() else '')
            for mode, frame in [('raw', raw), ('unit', normalized)]:
                stats = summarize_family(frame[k], draws)
                if model == 'L1c-Direct':
                    stats.update(sign_counts(frame[k]))
                    ref = effects.loc[(names['l1_conditioned_nca'], names['direct_nca'], k)]
                else:
                    ref = means.loc[(names[model], k)]
                if mode == 'raw':
                    check(list(stats.values()), ref[list(stats)].to_numpy(dtype=float))
                row.update({mode+'_'+key: value for key, value in stats.items()})
            row['delta_mean'] = row['unit_mean'] - row['raw_mean']
            yield row


def main():
    start = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    distributions = []
    for fig, counts in [(5, (416, 259)), (6, (21, 10))]:
        rows = [row for system, n in zip(['cazy', 'peptidase'], counts)
                for row in compare(system, fig, n, distributions)]
        pd.DataFrame(rows).to_csv(OUT / f'centroid_norm_sensitivity_fig{fig}.csv', index=False)
    pd.DataFrame(distributions).to_csv(OUT / 'centroid_norm_distribution.csv', index=False)
    manifest = dict(inputs=FILES, max_anchor_error=max(ERRORS), seconds=time.monotonic()-start,
                    python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                    scipy=scipy.__version__, seed=42, draws=50000)
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')


if __name__ == '__main__':
    main()
