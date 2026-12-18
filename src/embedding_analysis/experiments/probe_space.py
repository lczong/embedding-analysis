"""Train-only transforms shared by boundary and multilabel probe metrics."""
import numpy as np
from sklearn.preprocessing import normalize

from ..reduction import fit_pca


def fit_space(train, mode='unit_l2', seed=42):
    """Return float32 train and a matching query transform. Never project native data."""
    def check(x):
        x = np.asarray(x, dtype=np.float32)
        if x.ndim != 2 or not np.isfinite(x).all() or not x.any(axis=1).all():
            raise ValueError('Probes require finite, nonzero embedding rows')
        return x

    train = check(train)
    if mode == 'unit_l2':
        return normalize(train), lambda x: normalize(check(x))
    if mode == 'pca100':
        pipe, ref = fit_pca(train, 100, seed)
        return ref, lambda x: pipe.transform(check(x)).astype(np.float32)
    raise ValueError(f'Unknown probe space {mode}')
