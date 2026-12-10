"""Distance scalars from the sorted Euclidean distances s_1 <= ... <= s_K to a reference set.

On the unit sphere |x - y|^2 = 2 - 2 cos(x, y), so the mean cosine distance of the first k
neighbours equals sum_j s_j^2 / (2k). All three scalars are computed in float64 from the
float32 FAISS distances; s_k is therefore rank-identical to the published float32 score.
"""
import numpy as np

from ..held_out.validation import require

KINDS = ("s_k", "mean_s_k", "mean_cos_k")
LABELS = {"s_k": "s_{k}", "mean_s_k": "mean_s_{k}", "mean_cos_k": "mean_cos_{k}"}


def label(kind, k):
    return LABELS[kind].format(k=k)


def check_sorted(distances):
    distances = np.asarray(distances)
    require(distances.ndim == 2 and np.isfinite(distances).all(), "Distances must be a finite matrix")
    require((distances >= 0).all(), "Negative distances")
    require((np.diff(distances, axis=1) >= 0).all(), "Neighbour distances are not sorted")


def scalar(distances, k, kind):
    """One query score per row from its first k neighbour distances."""
    require(kind in KINDS, f"Unknown distance kind: {kind}")
    require(type(k) is int and 0 < k <= distances.shape[1], f"Invalid k={k} for {distances.shape[1]} neighbours")
    d = np.asarray(distances[:, :k], dtype=np.float64)
    if kind == "s_k":
        return d[:, k - 1].copy()
    if kind == "mean_s_k":
        return d.mean(axis=1)
    return (d ** 2).sum(axis=1) / (2. * k)


def mean_cosine_distance(queries, reference, neighbors, k):
    """Direct float64 1 - mean cosine to the listed neighbours (used to verify mean_cos_k)."""
    q = np.asarray(queries, dtype=np.float64)
    r = np.asarray(reference, dtype=np.float64)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    cos = np.einsum("id,ijd->ij", q, r[neighbors[:, :k]] / np.linalg.norm(r[neighbors[:, :k]], axis=2, keepdims=True))
    return 1. - cos.mean(axis=1)
