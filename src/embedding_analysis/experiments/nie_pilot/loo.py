"""A2: what the NIE scale would look like if calibrated on the training set itself (LOO).

The training-LOO background B_train-LOO = {d(r -> train minus r)} replaces the independent
known-calibration background; the query scalar d(q -> train) is unchanged. Independent
known-evaluation and held-out proteins are then scored against both backgrounds.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ..held_out.bootstrap import family_draws, interval
from ..held_out.nie import family_means, midrank
from ..held_out.validation import require

BACKGROUNDS = ("known_calibration", "train_loo")


def operating_point(background, cal, known, held, target, method="higher"):
    """Threshold, acceptance and NIE of each query set against one background."""
    tau = float(np.quantile(background, target, method=method))
    nie_known = 2 * midrank(background, known) - 1
    nie_cal = 2 * midrank(background, cal) - 1
    nie_held = 2 * midrank(background, held.score.to_numpy()) - 1
    rejected = held.assign(rejected=held.score.to_numpy() > tau)
    fam_rej = rejected.groupby("cazy_family").rejected.mean()
    fam_nie = family_means(held, nie_held)
    weights = 1. / held.groupby("cazy_family").sequence_id.transform("size").to_numpy()
    auc = roc_auc_score(np.r_[np.zeros(len(background)), np.ones(len(held))],
                        np.r_[background, held.score.to_numpy()],
                        sample_weight=np.r_[np.ones(len(background)), weights])
    mean = float(fam_nie.nie.mean())
    error = abs((mean + 1) / 2 - auc)
    require(error < 1e-10, f"Mean NIE / AUROC identity fails against background: {error}")
    return dict(
        n_background=len(background), background_median=float(np.median(background)), threshold=tau,
        calibration_acceptance=float((cal <= tau).mean()), calibration_nie_median=float(np.median(nie_cal)),
        calibration_nie_mean=float(nie_cal.mean()),
        known_evaluation_acceptance=float((known <= tau).mean()),
        known_evaluation_nie_median=float(np.median(nie_known)), known_evaluation_nie_mean=float(nie_known.mean()),
        held_out_rejection95=float(fam_rej.mean()), held_out_nie_mean=mean, auroc_background_vs_held_out=auc,
        identity_error=error), fam_rej.sort_index(), fam_nie.set_index("cazy_family").nie.sort_index()


def diagnose(backgrounds, queries, models, comparison, target, replicates=50000, seed=42):
    """`backgrounds[model][name]` arrays; `queries[model]` dict of calibration/known/held frames."""
    rows, fixed = [], {}
    for model in models:
        cal = queries[model]["calibration"].score.to_numpy()
        known = queries[model]["known_evaluation"].score.to_numpy()
        held = queries[model]["held_out"]
        for name in BACKGROUNDS:
            point, rej, nie = operating_point(backgrounds[model][name], cal, known, held, target)
            rows.append(dict(model=model, background=name, **point))
            fixed[model, name] = (rej, nie)
    points = pd.DataFrame(rows)
    baseline, conditioned = comparison["baseline"], comparison["conditioned"]
    paired = []
    n_families = len(fixed[baseline, BACKGROUNDS[0]][0])
    draws = family_draws(n_families, replicates, seed)
    for name in BACKGROUNDS:
        for j, metric in enumerate(["held_out_rejection95", "held_out_nie_mean"]):
            b, c = fixed[baseline, name][j], fixed[conditioned, name][j]
            require((b.index == c.index).all(), "Family order differs")
            delta = (c - b).to_numpy()
            lo, hi = interval(delta[draws].mean(axis=1))
            paired.append(dict(background=name, metric=metric, baseline=baseline, model=conditioned,
                               mean=float(delta.mean()), ci_lo=float(lo), ci_hi=float(hi),
                               interval="family_only", replicates=replicates))
    # Difference in differences: how much the LOO background changes the paired contrast.
    for j, metric in enumerate(["held_out_rejection95", "held_out_nie_mean"]):
        dd = ((fixed[conditioned, "train_loo"][j] - fixed[baseline, "train_loo"][j])
              - (fixed[conditioned, "known_calibration"][j] - fixed[baseline, "known_calibration"][j])).to_numpy()
        lo, hi = interval(dd[draws].mean(axis=1))
        paired.append(dict(background="train_loo_minus_known_calibration", metric=metric, baseline=baseline,
                           model=conditioned, mean=float(dd.mean()), ci_lo=float(lo), ci_hi=float(hi),
                           interval="family_only", replicates=replicates))
    return points, pd.DataFrame(paired)


def quantiles(backgrounds, queries, models, probs=(.05, .25, .5, .75, .95)):
    rows = []
    for model in models:
        sets = {"train_loo": backgrounds[model]["train_loo"],
                "calibration": queries[model]["calibration"].score.to_numpy(),
                "known_evaluation": queries[model]["known_evaluation"].score.to_numpy(),
                "held_out": queries[model]["held_out"].score.to_numpy()}
        for name, values in sets.items():
            row = dict(model=model, set=name, n=len(values), mean=float(np.mean(values)))
            row.update({f"q{int(p * 100):02d}": float(np.quantile(values, p)) for p in probs})
            rows.append(row)
    out = pd.DataFrame(rows)
    ratio = out.pivot(index="model", columns="set", values="q50")
    out = out.merge((ratio["calibration"] / ratio["train_loo"]).rename("median_ratio_calibration_over_train_loo"),
                    left_on="model", right_index=True)
    return out
