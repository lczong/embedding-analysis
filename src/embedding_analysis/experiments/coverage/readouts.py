"""Calibration-only readouts and paired resampling shared across embedding spaces."""
import numpy as np

from ..held_out.validation import require


def midrank(calibration, query):
    """Empirical calibration quantile with ties counted one half."""
    ordered = np.sort(np.asarray(calibration))
    return (np.searchsorted(ordered, query, "left") + np.searchsorted(ordered, query, "right")) / (2. * len(ordered))


def auroc(null, query, weights=None):
    """Exact P(query > null) + P(tie)/2, with optional query weights."""
    return float(np.average(midrank(null, query), weights=weights))


def family_weights(labels):
    _, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
    return 1. / counts[inverse]


def family_auroc(known, held, labels):
    return auroc(known, held, family_weights(labels))


def threshold(calibration, target):
    return float(np.quantile(calibration, target, method="higher"))


def stratified_counts(families, replicates, rng):
    """Multiplicity of each protein after resampling with replacement within family."""
    counts = np.empty((replicates, len(families)), dtype=np.int16)
    for family in np.unique(families):
        members = np.flatnonzero(families == family)
        counts[:, members] = rng.multinomial(len(members), np.full(len(members), 1/len(members)), size=replicates)
    return counts


def simple_counts(size, replicates, rng):
    return rng.multinomial(size, np.full(size, 1/size), size=replicates).astype(np.int16)


def boundary_draws(calibration_families, n_known, probe_sizes, replicates, seed):
    """One set of draws per system; every space, statistic and k reuses it."""
    rng = np.random.default_rng(seed)
    draws = dict(calibration=stratified_counts(np.asarray(calibration_families), replicates, rng),
                 known_evaluation=simple_counts(n_known, replicates, rng))
    draws["probe"] = {name: simple_counts(size, replicates, rng) for name, size in probe_sizes.items()}
    return draws


def count_thresholds(scores, counts, target):
    order = np.argsort(scores, kind="stable")
    n = int(counts[0].sum())
    rank = int(np.quantile(np.arange(n), target, method="higher"))
    result = np.empty(len(counts))
    for b, row in enumerate(counts):
        result[b] = scores[order[np.searchsorted(np.cumsum(row[order], dtype=np.int64), rank, side="right")]]
    return result


def count_auroc(null, query, null_counts, query_counts):
    order = np.argsort(null, kind="stable")
    ordered = null[order]
    left, right = np.searchsorted(ordered, query, "left"), np.searchsorted(ordered, query, "right")
    result = np.empty(len(null_counts))
    for b in range(len(null_counts)):
        cumulative = np.r_[0, np.cumsum(null_counts[b][order], dtype=np.int64)]
        weight = query_counts[b].astype(np.int64)
        result[b] = weight @ (cumulative[left] + cumulative[right]) / (2. * cumulative[-1] * weight.sum())
    return result


def boundary_point(data, target):
    cal, known, probe = [np.asarray(data[r]) for r in ["calibration", "known_evaluation", "probe"]]
    cut = threshold(cal, target)
    mean_u = float(midrank(cal, probe).mean())
    return dict(threshold=cut, known_acceptance=float((known <= cut).mean()), r95=float((probe > cut).mean()),
                auroc=auroc(known, probe), mean_u=mean_u, signed_u=2*mean_u - 1)


def boundary_bootstrap(data, draws, name, target):
    cal, known, probe = [np.asarray(data[r]) for r in ["calibration", "known_evaluation", "probe"]]
    weights = draws["probe"][name]
    cuts = count_thresholds(cal, draws["calibration"], target)
    order = np.argsort(probe, kind="stable")
    position = np.searchsorted(probe[order], cuts, side="right")
    rejected = np.array([row[order[p:]].sum(dtype=np.int64) for row, p in zip(weights, position)])
    return dict(auroc=count_auroc(known, probe, draws["known_evaluation"], weights),
                r95=rejected / len(probe),
                mean_u=count_auroc(cal, probe, draws["calibration"], weights))


def verdict(rows):
    """Fixed rule: same direction in both systems and both paired 95% CIs exclude zero."""
    require(sorted(r["system"] for r in rows) == ["cazy", "peptidase"], "Verdict needs both systems")
    if all(r["mean"] > 0 and r["ci_lo"] > 0 for r in rows):
        return "supported"
    if all(r["mean"] < 0 and r["ci_hi"] < 0 for r in rows):
        return "opposite supported"
    return "not supported"
