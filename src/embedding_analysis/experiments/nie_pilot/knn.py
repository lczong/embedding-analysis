"""Exact FAISS IndexFlatL2 searches: full reference, leave-one-out and out-of-family.

All searches use the same flat-index arithmetic as the formal held-out run (batch 256 for
full-train queries, which reproduces the published float32 distances bit for bit). The
out-of-family search builds one sub-index per family (train minus that family) instead of an
ID selector, whose code path rounds differently. FAISS float32 rounding still varies with the
query batch composition (~1e-6); `float64_error` records that bound for every search.
"""
import numpy as np

from ..held_out.neighbors import protein_index, protein_neighbors
from ..held_out.validation import require


def full_search(index, queries, reference, k, batch_size=256):
    """Top-k distances and reference row indices; formal search incl. float64 spot checks."""
    distances, indices, error = protein_neighbors(index, queries, reference, k, batch_size)
    return distances.astype(np.float32), indices.astype(np.int64), error


def _search(index, queries, k, batch_size):
    distances, indices = [], []
    for start in range(0, len(queries), batch_size):
        d, i = index.search(np.ascontiguousarray(queries[start:start + batch_size], dtype=np.float32), k)
        distances.append(np.sqrt(np.maximum(d, 0)))
        indices.append(i)
    return np.vstack(distances).astype(np.float32), np.vstack(indices).astype(np.int64)


def drop_self(distances, indices, k):
    """Remove each row's own reference index from k + 1 neighbours.

    Self is identified by row index (= unique sequence ID). If it is absent from the k + 1
    neighbours (possible only with exact-duplicate ties), the (k + 1)th neighbour is dropped.
    """
    n = len(indices)
    require(indices.shape == (n, k + 1) and distances.shape == (n, k + 1), "Expected k + 1 neighbours")
    own = indices == np.arange(n)[:, None]
    require((own.sum(axis=1) <= 1).all(), "Repeated neighbour index")
    found = own.any(axis=1)
    keep = ~own
    keep[~found, k] = False
    rank = np.where(found, own.argmax(axis=1) + 1, 0)
    stats = dict(n=int(n), self_at_rank1=int((rank == 1).sum()), self_after_rank1=int((rank > 1).sum()),
                 self_absent=int((~found).sum()))
    return distances[keep].reshape(n, k), indices[keep].reshape(n, k), stats


def loo_search(index, reference, k, batch_size=1024):
    """Exact train leave-one-out: search k + 1 neighbours of every reference row, drop self."""
    require(k + 1 <= len(reference), "Reference too small for leave-one-out")
    distances, indices = _search(index, reference, k + 1, batch_size)
    distances, indices, stats = drop_self(distances, indices, k)
    ref64 = reference.astype(np.float64)
    error = 0.
    for q in sorted({0, len(reference) // 2, len(reference) - 1}):
        brute = np.linalg.norm(ref64 - ref64[q], axis=1)
        brute[q] = np.inf
        brute = np.sort(brute)[:k]
        np.testing.assert_allclose(distances[q], brute, atol=2e-5, rtol=0)
        error = max(error, float(np.abs(distances[q] - brute).max()))
    stats["zero_distance_neighbor"] = int((distances[:, 0] == 0).sum())
    return distances, indices, stats, error


def out_of_family_search(reference, reference_families, queries, query_families, k, threads=4, batch_size=256):
    """Top-k distances from each query to the reference minus the query's own family."""
    reference_families = np.asarray(reference_families)
    query_families = np.asarray(query_families)
    distances = np.empty((len(queries), k), dtype=np.float32)
    indices = np.empty((len(queries), k), dtype=np.int64)
    done = np.zeros(len(queries), dtype=bool)
    for family in np.unique(query_families):
        rows = np.flatnonzero(query_families == family)
        keep = np.flatnonzero(reference_families != family)
        require(len(keep) >= k, f"Too few out-of-family references for {family}")
        index = protein_index(reference[keep], threads)
        d, i = _search(index, queries[rows], k, batch_size)
        distances[rows], indices[rows] = d, keep[i]
        done[rows] = True
        del index
    require(done.all(), "Some queries were not searched")
    require(not (reference_families[indices] == query_families[:, None]).any(), "Own-family neighbour retained")
    ref64 = reference.astype(np.float64)
    error = 0.
    for q in sorted({0, len(queries) // 2, len(queries) - 1}):
        brute = np.linalg.norm(ref64 - queries[q].astype(np.float64), axis=1)
        brute[reference_families == query_families[q]] = np.inf
        brute = np.sort(brute)[:k]
        np.testing.assert_allclose(distances[q], brute, atol=2e-5, rtol=0)
        error = max(error, float(np.abs(distances[q] - brute).max()))
    return distances, indices, error


def float64_error(queries, reference, distances, indices, chunk=512):
    """Largest |float32 FAISS - float64 exact| over every returned neighbour distance.

    FAISS float32 rounding depends on the query batch composition (up to ~1e-6), so this
    bounds the arithmetic noise shared by all searches in the pilot.
    """
    worst = 0.
    for start in range(0, len(queries), chunk):
        q = queries[start:start + chunk].astype(np.float64)
        r = reference[indices[start:start + chunk]].astype(np.float64)
        exact = np.sqrt(((r - q[:, None, :]) ** 2).sum(axis=2))
        worst = max(worst, float(np.abs(exact - distances[start:start + chunk]).max()))
    return worst


__all__ = ["protein_index", "full_search", "drop_self", "loo_search", "out_of_family_search", "float64_error"]
