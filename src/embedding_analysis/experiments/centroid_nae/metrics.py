"""Raw same-class proportion and NAE v2 from the same centroid neighbors.

Symbols of the NAE formula map to explicit columns so that the held-out neighborhood
size (called M in the parent-support methods) is not confused with the formula's M:
k = neighborhood_size, N = n_candidates, M = class_candidates, h = same_class.
"""
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from ..held_out.bootstrap import family_draws, sign_counts, summarize_family
from ..held_out.neighbors import centroid_neighbors
from ..held_out.validation import require

METRICS = ['raw', 'nae']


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


def _check_known(centers, known):
    require(len(centers) == len(known), 'Centroid/label mismatch')
    require(known.family.is_unique and known.family.is_monotonic_increasing,
            'Centroids must be in unique lexical family order (defines the tie rule)')


def _score(base, matches, sizes, n_candidates, class_candidates):
    frames = []
    for size in sizes:
        h = matches[:, :size].sum(axis=1)
        nae, status = attainable_excess(h, size, class_candidates, n_candidates)
        frames.append(base.assign(neighborhood_size=size, n_candidates=n_candidates,
                                  class_candidates=class_candidates, same_class=h, raw=h / size,
                                  raw_ceiling=np.minimum(1., class_candidates / size), nae=nae, nae_status=status))
    return pd.concat(frames, ignore_index=True)


def train_scores(centers, known, sizes):
    """Each known family queries every other known family; self removed by index."""
    _check_known(centers, known)
    require(max(sizes) <= len(known) - 1, 'Neighborhood exceeds the candidate count')
    squared = cdist(centers, centers, metric='sqeuclidean')
    np.fill_diagonal(squared, np.inf)
    order = np.argsort(squared, axis=1, kind='stable')[:, :max(sizes)]
    classes = known.family_class.to_numpy()
    counts = known.family_class.map(known.family_class.value_counts()).to_numpy()
    return _score(known[['family', 'family_class', 'n_train']], classes[order] == classes[:, None],
                  sizes, len(known) - 1, counts - 1)


def held_out_scores(queries, held, centers, known, sizes):
    """Each held-out protein queries all known-family centroids."""
    _check_known(centers, known)
    require(len(queries) == len(held), 'Query/metadata mismatch')
    require(not set(held.family) & set(known.family), 'Held-out family occurs in train')
    order, _ = centroid_neighbors(queries, centers, max(sizes))
    counts = held.family_class.map(known.family_class.value_counts()).fillna(0).astype(int).to_numpy()
    matches = known.family_class.to_numpy()[order] == held.family_class.to_numpy()[:, None]
    return _score(held[['sequence_id', 'family_class', 'family']], matches, sizes, len(known), counts)


def held_out_per_family(scores):
    """Equal protein weight within a held-out family; undefined NAE is skipped and counted."""
    return scores.groupby(['neighborhood_size', 'family_class', 'family'], sort=True).agg(
        n_proteins=('sequence_id', 'size'), n_valid_nae=('nae', 'count'), n_candidates=('n_candidates', 'first'),
        class_candidates=('class_candidates', 'first'), raw_ceiling=('raw_ceiling', 'first'),
        raw=('raw', 'mean'), nae=('nae', 'mean')).reset_index()


def _matrices(frame, spaces):
    """Family x space tables in lexical family order, one per neighborhood size and metric."""
    families = sorted(frame.family.unique())
    for size in sorted(frame.neighborhood_size.unique()):
        block = frame[frame.neighborhood_size.eq(size)]
        require(not block.duplicated(['family', 'space']).any()
                and len(block[block.space.isin(spaces)]) == len(families) * len(spaces), 'Incomplete family results')
        for metric in METRICS:
            values = block.pivot(index='family', columns='space', values=metric).loc[families, spaces]
            valid = values.notna()
            # Eligibility depends only on labels, so it must not differ between spaces.
            require(valid.eq(valid.iloc[:, 0], axis=0).all().all(), 'Unpaired undefined scores')
            yield int(size), metric, values[valid.iloc[:, 0]], len(families)


class _Draws:
    """One draw matrix per family count: shared by all spaces, sizes and metrics."""
    def __init__(self, replicates, seed):
        self.settings, self.cache = (replicates, seed), {}

    def __call__(self, n):
        if n not in self.cache:
            self.cache[n] = family_draws(n, *self.settings)
        return self.cache[n]


def summarize(frame, spaces, replicates, seed):
    draws, rows = _Draws(replicates, seed), []
    for size, metric, values, total in _matrices(frame, spaces):
        rows += [dict(space=space, neighborhood_size=size, metric=metric, **summarize_family(values[space], draws(len(values))),
                      n_families=len(values), n_excluded=total - len(values)) for space in spaces]
    return pd.DataFrame(rows)


def paired_effects(frame, contrasts, replicates, seed):
    """Differences are formed within family before averaging and resampling."""
    spaces = list(dict.fromkeys(space for pair in contrasts for space in pair))
    draws, rows = _Draws(replicates, seed), []
    for size, metric, values, total in _matrices(frame, spaces):
        for space, baseline in contrasts:
            delta = values[space] - values[baseline]
            counts = sign_counts(delta)
            rows.append(dict(space=space, baseline=baseline, neighborhood_size=size, metric=metric,
                             **summarize_family(delta, draws(len(values))), n_up=counts['n_improved'],
                             n_down=counts['n_worse'], n_tie=counts['n_equal'],
                             n_families=len(values), n_excluded=total - len(values)))
    return pd.DataFrame(rows)


def class_breakdown(frame, space, baseline):
    """Where raw and NAE diverge: per-class means, chance level, ceiling and exchange rate.

    Within one class N, M and k are constant, so NAE is an increasing affine map of raw:
    nae_per_raw is its slope and raw_chance the raw value that maps to NAE 0.
    """
    keys = ['neighborhood_size', 'family_class']
    info = frame.groupby(keys).agg(n_families=('family', 'nunique'), n_candidates=('n_candidates', 'first'),
                                   class_candidates=('class_candidates', 'first'),
                                   raw_ceiling=('raw_ceiling', 'first')).reset_index()
    k, M, N = info.neighborhood_size, info.class_candidates, info.n_candidates
    info['raw_chance'] = M / N
    info['nae_per_raw'] = (k * N / (N * np.minimum(k, M) - k * M)).where((M > 0) & (M < N) & (k < N))
    for metric in METRICS:
        means = frame.pivot_table(index=keys, columns='space', values=metric, aggfunc='mean', observed=True)
        means.columns = [f'{metric}__{name}' for name in means]
        info = info.merge(means.reset_index(), on=keys, how='left', validate='one_to_one')
        info[f'{metric}_delta'] = info[f'{metric}__{space}'] - info[f'{metric}__{baseline}']
    return info
