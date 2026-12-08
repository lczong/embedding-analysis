"""Global kth-neighbor distance and its local (LOF-style) density ratio.

The global score is the float32 FAISS distance used by the formal held-out workflow.
The ratio uses the same neighbors with distances recomputed in float64, because
float32 squared distances carry ~1e-7 noise that hides exact duplicates.
"""
import numpy as np

from ..held_out.neighbors import protein_index, protein_neighbors
from ..held_out.validation import require


def exact_distances(queries, reference, indices, chunk=512):
    result = np.empty(indices.shape, dtype=np.float64)
    for start in range(0, len(queries), chunk):
        part = slice(start, start + chunk)
        delta = reference[indices[part]].astype(np.float64) - queries[part, None].astype(np.float64)
        result[part] = np.sqrt(np.einsum("qkd,qkd->qk", delta, delta))
    return result


def drop_self(indices, own):
    """Remove each row's own index; if duplicates displaced it, drop the last candidate."""
    position = np.where(indices == own[:, None], np.arange(indices.shape[1]), indices.shape[1]).min(axis=1)
    missing = int((position == indices.shape[1]).sum())
    position = np.minimum(position, indices.shape[1] - 1)
    keep = np.arange(indices.shape[1]) != position[:, None]
    return indices[keep].reshape(len(indices), -1), missing


def train_loo(train, ks, threads=4, index=None, batch_size=4096, details=None):
    """Leave-one-out kth distance of every training protein, in float64."""
    require(max(ks) < len(train), "k must be smaller than the training pool")
    index = index if index is not None else protein_index(train, threads)
    result = {k: np.empty(len(train)) for k in ks}
    missing = 0
    for start in range(0, len(train), batch_size):
        own = np.arange(start, min(start + batch_size, len(train)))
        queries = np.ascontiguousarray(train[own], dtype=np.float32)
        _, found = index.search(queries, max(ks) + 1)
        found, absent = drop_self(found, own)
        missing += absent
        distances = np.sort(exact_distances(queries, train, found), axis=1)
        for k in ks:
            result[k][own] = distances[:, k-1]
    if details is not None:
        details["self_not_in_candidates"] = missing
    return result


def query_neighbors(train, queries, ks, threads=4, index=None, batch_size=256):
    index = index if index is not None else protein_index(train, threads)
    distances, indices, error = protein_neighbors(index, queries, train, max(ks), batch_size)
    exact = exact_distances(np.asarray(queries), train, indices)
    ordered = np.sort(exact, axis=1)
    return dict(indices=indices, d32={k: distances[:, k-1] for k in ks},
                d64={k: ordered[:, k-1] for k in ks}, sampled_error=error,
                max_float32_error=float(np.abs(distances - ordered).max()))


def local_scale(indices, loo, k):
    """Mean leave-one-out kth distance among the query's k nearest training proteins."""
    return loo[k][indices[:, :k]].mean(axis=1)


def denominator_floor(loo, quantile, minimum):
    """Train-only floor: a low quantile of positive LOO distances, never below `minimum`."""
    positive = loo[loo > 0]
    return max(float(minimum), float(np.quantile(positive, quantile)) if len(positive) else 0.)


def density_ratio(distance, scale, floor):
    denominator = np.maximum(scale, floor)
    require((denominator > 0).all(), "Zero denominator: use a positive floor")
    return distance / denominator
