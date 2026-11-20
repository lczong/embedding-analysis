"""Scientific metrics owned by centroid."""
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors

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

def centroid_metrics(C, labels, ks, return_details=False):
    labels = np.asarray(labels)
    if not ks or any(not isinstance(k, int) or k < 1 for k in ks):
        raise ValueError('ks must contain positive integers')
    if len(C) <= max(ks):
        raise ValueError(f'Need >{max(ks)} families; found {len(C)}')
    counts = np.asarray([(labels == label).sum() for label in labels])
    max_k = max(ks)
    indices = NearestNeighbors(n_neighbors=max_k + 1, metric='euclidean').fit(C).kneighbors(C, return_distance=False)
    neighbors = np.stack([row[row != i][:max_k] for i, row in enumerate(indices)])
    rows, details = [], []
    for k in ks:
        values = (labels[neighbors[:, :k]] == labels[:, None]).mean(axis=1)
        rows.append({'metric': 'knn_class_purity', 'k': k, 'value': float(values.mean())})
        details.extend({'family_index': i, 'class_label': labels[i], 'class_family_count': counts[i],
                        'k': k, 'effective_k': k, 'purity': values[i]} for i in range(len(C)))
    n_labels = len(set(labels))
    sil = silhouette_score(C, labels, metric='euclidean') if 1 < n_labels < len(C) else np.nan
    distances = pdist(C, metric='euclidean')
    same = np.asarray([labels[i] == labels[j] for i in range(len(C)) for j in range(i + 1, len(C))])
    within = np.median(distances[same]) if same.any() else np.nan
    between = np.median(distances[~same]) if (~same).any() else np.nan
    ratio = between / within if within > 0 else np.nan
    rows += [{'metric': key, 'k': np.nan, 'value': value} for (key, value) in [('class_silhouette', sil), ('median_within_class', within), ('median_between_class', between), ('between_over_within', ratio)]]
    result = pd.DataFrame(rows)
    return (result, pd.DataFrame(details)) if return_details else result


def bootstrap_purity(details, n_resamples=2000, seed=42):
    """Pointwise percentile intervals; resample query families, fixing the graph.

    Use the same family draws across k. No class stratification or graph refit.
    """
    if not isinstance(n_resamples, int) or n_resamples < 2:
        raise ValueError('bootstrap n_resamples must be an integer >= 2')
    values = details.pivot(index='family_index', columns='k', values='purity').sort_index()
    matrix = values.to_numpy()
    if not len(matrix) or not np.isfinite(matrix).all():
        raise ValueError('Bootstrap requires complete finite family purity values')
    rng = np.random.default_rng(seed)
    means = np.empty((n_resamples, matrix.shape[1]))
    # Bound temporary memory even for large family collections.
    for start in range(0, n_resamples, 100):
        stop = min(start + 100, n_resamples)
        indices = rng.integers(0, len(matrix), size=(stop - start, len(matrix)))
        means[start:stop] = matrix[indices].mean(axis=1)
    low, high = np.quantile(means, [.025, .975], axis=0)
    return pd.DataFrame({'k': values.columns, 'ci_low': low, 'ci_high': high})
