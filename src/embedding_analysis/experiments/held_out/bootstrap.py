"""Paired percentile intervals with explicit resampling units and ordering."""
import numpy as np


def interval(values):
    return np.quantile(values, [.025, .975])


def family_draws(n_families, replicates=50000, seed=42):
    return np.random.default_rng(seed).integers(n_families, size=(replicates, n_families))


def summarize_family(values, draws):
    values = np.asarray(values, dtype=float)
    low, high = interval(values[draws].mean(axis=1))
    return dict(mean=float(values.mean()), ci_lo=float(low), ci_hi=float(high))


def sign_counts(values):
    values = np.asarray(values)
    return dict(n_improved=int((values > 1e-12).sum()), n_worse=int((values < -1e-12).sum()),
                n_equal=int((np.abs(values) <= 1e-12).sum()))


def calibration_family_bootstrap(calibration, heldout, models, target, replicates, seed):
    """Resample shared calibration IDs within family, then shared held-out families.

    Each replicate recomputes the threshold and the calibration mid-ranks, so rejection
    and mean NIE intervals come from the same draws.
    """
    from .nie import isolation_excess
    first_cal, first_held = calibration[models[0]], heldout[models[0]]
    for model in models[1:]:
        np.testing.assert_array_equal(calibration[model].sequence_id, first_cal.sequence_id)
        np.testing.assert_array_equal(heldout[model].sequence_id, first_held.sequence_id)
        np.testing.assert_array_equal(calibration[model].cazy_family, first_cal.cazy_family)
        np.testing.assert_array_equal(heldout[model].cazy_family, first_held.cazy_family)
    cal_groups = list(first_cal.groupby("cazy_family", sort=True).indices.values())
    held_groups = list(first_held.groupby("cazy_family", sort=True).indices.values())
    cal_scores = [calibration[m].score.to_numpy() for m in models]
    held_scores = [heldout[m].score.to_numpy() for m in models]
    rates = np.empty((replicates, len(models)))
    thresholds, isolation = np.empty_like(rates), np.empty_like(rates)
    rng = np.random.default_rng(seed)
    for b in range(replicates):
        sample = np.concatenate([rng.choice(g, len(g), replace=True) for g in cal_groups])
        family_sample = rng.integers(len(held_groups), size=len(held_groups))
        for j, (cx, hx) in enumerate(zip(cal_scores, held_scores)):
            threshold = np.quantile(cx[sample], target, method="higher")
            thresholds[b, j] = threshold
            rejected = hx > threshold
            values = np.array([rejected[g].mean() for g in held_groups])
            rates[b, j] = values[family_sample].mean()
            nie = isolation_excess(cx[sample], hx)
            isolation[b, j] = np.array([nie[g].mean() for g in held_groups])[family_sample].mean()
        if (b + 1) % 500 == 0:
            print(f"  calibration/family bootstrap {b + 1:,}/{replicates:,}", flush=True)
    return rates, thresholds, isolation
