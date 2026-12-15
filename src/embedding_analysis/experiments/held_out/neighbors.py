"""Exact Euclidean searches and stable centroid ranks."""
import numpy as np
from scipy.spatial.distance import cdist

from .validation import require


def centroid_neighbors(queries, centers, count):
    require(0 < count <= len(centers), "Invalid centroid neighborhood size")
    squared = cdist(queries.astype(np.float64), centers, metric="sqeuclidean")
    order = np.argsort(squared, axis=1, kind="stable")[:, :count]
    for i in sorted(set([0, len(queries)//2, len(queries)-1])):
        manual = ((centers - queries[i].astype(np.float64)) ** 2).sum(axis=1)
        np.testing.assert_allclose(squared[i], manual, atol=1e-12, rtol=0)
        np.testing.assert_array_equal(order[i], np.argsort(manual, kind="stable")[:count])
    return order, np.sqrt(np.take_along_axis(squared, order, axis=1))


def protein_index(reference, threads=4):
    import faiss
    faiss.omp_set_num_threads(threads)
    index = faiss.IndexFlatL2(reference.shape[1])
    index.add(np.ascontiguousarray(reference, dtype=np.float32))
    return index


def protein_neighbors(index, queries, reference, k=10, batch_size=256):
    require(0 < k <= len(reference), "k must not exceed training pool size")
    distances, indices = [], []
    for start in range(0, len(queries), batch_size):
        d, i = index.search(np.ascontiguousarray(queries[start:start+batch_size], dtype=np.float32), k)
        distances.append(np.sqrt(np.maximum(d, 0)))
        indices.append(i)
    distances, indices = np.vstack(distances), np.vstack(indices)
    ref64 = reference.astype(np.float64)
    max_error = 0.
    for q in sorted(set([0, len(queries)//2, len(queries)-1])):
        brute = np.sort(np.linalg.norm(ref64 - queries[q].astype(np.float64), axis=1))[:k]
        np.testing.assert_allclose(distances[q], brute, atol=2e-5, rtol=0)
        max_error = max(max_error, float(np.max(np.abs(distances[q] - brute))))
    return distances, indices, max_error


def aggregate_distances(distances, k, aggregation="kth"):
    """Reduce sorted Euclidean (not squared) FAISS distances."""
    require(aggregation in ("kth", "mean"), "Invalid distance_aggregation")
    require(0 < k <= distances.shape[1], "Invalid k")
    if aggregation == "mean":
        return distances[:, :k].mean(axis=1, dtype=np.float64)
    return distances[:, k - 1]
