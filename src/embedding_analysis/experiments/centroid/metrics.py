"""Family-centroid NAE, its raw same-class fraction, and centroid distance summaries.

NAE symbols map to explicit names: k = neighborhood size, N = n_candidates,
M = class_candidates, h = same_class.
"""
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist
from sklearn.metrics import silhouette_score

from ..held_out.bootstrap import family_draws, sign_counts, summarize_family
from ..held_out.validation import require

NAE, RAW = 'family_centroid_nae', 'same_class_fraction'


def attainable_excess(h, k, M, N):
    """NAE v2 = (N*h - k*M) / (N*min(k, M) - k*M); NaN plus a reason when undefined."""
    arrays = [np.asarray(v) for v in (h, k, M, N)]
    require(all(v.dtype.kind in 'iu' for v in arrays), 'Counts must be integers')
    h, k, M, N = np.broadcast_arrays(*[v.astype(np.int64) for v in arrays])
    require(((N >= 0) & (M >= 0) & (M <= N) & (k >= 1) & (h >= 0) & (h <= np.minimum(k, M))).all(),
            'Invalid counts')
    require(((N < k) | (h >= k - (N - M))).all(), 'Matching count is below its minimum')
    conditions = [N == 0, N < k, M == 0, M == N, k == N]
    reasons = ['empty_candidates', 'insufficient_candidates', 'no_matching_references',
               'no_nonmatching_references', 'full_candidate_neighborhood']
    status = np.select(conditions, reasons, default='ok')
    score = np.full(h.shape, np.nan)
    np.divide(N*h - k*M, N*np.minimum(k, M) - k*M, out=score, where=status == 'ok')
    return score, status


def family_centroids(X, metadata):
    (rows, values) = ([], [])
    for (family, positions) in metadata.groupby('family_label', sort=True).indices.items():
        block = metadata.iloc[positions]
        classes = block['class_label'].unique()
        if len(classes) != 1:
            raise ValueError(f'Family {family} spans classes')
        rows.append({'family_label': family, 'class_label': classes[0], 'n_sequences': len(positions)})
        values.append(X[positions].mean(axis=0))
    if not rows:
        raise ValueError('No train families')
    return (np.asarray(values), pd.DataFrame(rows))


def family_scores(C, families, ks):
    """Each family centroid queries every other one; distance ties follow lexical family order."""
    if not ks or any(not isinstance(k, int) or k < 1 for k in ks):
        raise ValueError('ks must contain positive integers')
    if len(C) <= max(ks):
        raise ValueError(f'Need >{max(ks)} families; found {len(C)}')
    require(len(C) == len(families) and families.family_label.is_unique
            and families.family_label.is_monotonic_increasing, 'Centroids must be in unique lexical family order')
    squared = cdist(C, C, metric='sqeuclidean')
    np.fill_diagonal(squared, np.inf)
    order = np.argsort(squared, axis=1, kind='stable')[:, :max(ks)]
    labels = families.class_label.to_numpy()
    matches = labels[order] == labels[:, None]
    candidates = families.class_label.map(families.class_label.value_counts()).to_numpy() - 1
    frames = []
    for k in ks:
        h = matches[:, :k].sum(axis=1)
        nae, status = attainable_excess(h, k, candidates, len(C) - 1)
        frames.append(families[['family_label', 'class_label', 'n_sequences']].assign(
            k=k, n_candidates=len(C) - 1, class_candidates=candidates, same_class=h,
            **{RAW: h / k, NAE: nae}, nae_status=status))
    return pd.concat(frames, ignore_index=True)


def summarize_families(scores, n_resamples=50000, seed=42):
    """Family-equal means with pointwise percentile intervals; undefined NAE is excluded and counted.

    Query families are resampled with the graph fixed; every k and metric shares the draws.
    """
    if not isinstance(n_resamples, int) or n_resamples < 2:
        raise ValueError('bootstrap n_resamples must be an integer >= 2')
    draws, rows = {}, []
    for metric in [NAE, RAW]:
        table = scores.pivot(index='family_label', columns='k', values=metric).sort_index()
        for k in table:
            values = table[k].dropna()
            require(len(values) > 0, f'No defined {metric} at k={k}')
            if len(values) not in draws:
                draws[len(values)] = family_draws(len(values), n_resamples, seed)
            summary = summarize_family(values, draws[len(values)])
            rows.append({'metric': metric, 'k': k, 'value': summary['mean'], 'ci_low': summary['ci_lo'],
                         'ci_high': summary['ci_hi'], 'n_families': len(values), 'n_excluded': len(table) - len(values)})
    return pd.DataFrame(rows)


def paired_families(scores, n_resamples=50000, seed=42):
    """NAE difference of each route minus every earlier route, formed within family."""
    routes, rows, draws = list(scores), [], {}
    tables = {route: frame.pivot(index='family_label', columns='k', values=NAE).sort_index()
              for route, frame in scores.items()}
    for j, route in enumerate(routes):
        for baseline in routes[:j]:
            a, b = tables[route], tables[baseline]
            require(a.index.equals(b.index) and a.columns.equals(b.columns) and (a.isna() == b.isna()).all().all(),
                    f'Families are not paired: {route}, {baseline}')
            for k in a:
                delta = (a[k] - b[k]).dropna()
                if len(delta) not in draws:
                    draws[len(delta)] = family_draws(len(delta), n_resamples, seed)
                rows.append({'route': route, 'baseline': baseline, 'metric': NAE, 'k': k,
                             **summarize_family(delta, draws[len(delta)]), **sign_counts(delta), 'n_families': len(delta)})
    return pd.DataFrame(rows)


def distance_metrics(C, labels):
    labels = np.asarray(labels)
    n_labels = len(set(labels))
    sil = silhouette_score(C, labels, metric='euclidean') if 1 < n_labels < len(C) else np.nan
    distances = pdist(C, metric='euclidean')
    same = np.asarray([labels[i] == labels[j] for i in range(len(C)) for j in range(i + 1, len(C))])
    within = np.median(distances[same]) if same.any() else np.nan
    between = np.median(distances[~same]) if (~same).any() else np.nan
    ratio = between / within if within > 0 else np.nan
    return pd.DataFrame([{'metric': key, 'k': np.nan, 'value': value} for (key, value) in [
        ('class_silhouette', sil), ('median_within_class', within), ('median_between_class', between),
        ('between_over_within', ratio)]])
