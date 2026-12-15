"""Neighbourhood Isolation Excess: the selected distance score as a known-calibration mid-rank.

U(q) = (#cal < s + 0.5 #cal == s) / n_cal and NIE = 2U - 1, in [-1, 1]. 0 means as isolated as a
typical known protein. A weighted mean of U is the calibration-versus-query AUROC, so it
differs slightly from the known-evaluation AUROC reported with the acceptance-rejection curve.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .bootstrap import interval, sign_counts
from .data import COLUMNS
from .validation import require


def midrank(calibration, scores):
    """Empirical calibration quantile with ties counted one half."""
    ordered = np.sort(np.asarray(calibration))
    require(len(ordered) > 0, "Empty calibration scores")
    return (np.searchsorted(ordered, scores, "left") + np.searchsorted(ordered, scores, "right")) / (2. * len(ordered))


def isolation_excess(calibration, scores):
    return 2. * midrank(calibration, scores) - 1.


def family_means(frame, values):
    """Mean within each held-out family; families then weigh equally."""
    return frame.assign(nie=values).groupby(["cazy_class", "cazy_family"]).agg(
        n=("sequence_id", "size"), nie=("nie", "mean")).reset_index()


def calibration_auroc(calibration, held, scores):
    """Independent check: family-weighted ROC-AUC of held-out against calibration proteins."""
    weights = 1. / held.groupby("cazy_family").sequence_id.transform("size").to_numpy()
    return float(roc_auc_score(np.r_[np.zeros(len(calibration)), np.ones(len(held))],
                               np.r_[calibration, scores], sample_weight=np.r_[np.ones(len(calibration)), weights]))


def calculate(scores, points, draws, config, output):
    """Protein, family and summary tables at the primary k; `draws` shares the R95 bootstrap."""
    models, k, target = list(scores), config["rejection_k"], config["calibration_target"]
    points = points.set_index("model")
    proteins, families, summary, fixed = [], [], [], {}
    for j, model in enumerate(models):
        cal = scores[model]["calibration"].score.to_numpy()
        point = points.loc[model]
        values, mismatches = {}, 0
        for role in ["held_out", "known_evaluation"]:
            frame = scores[model][role]
            u = midrank(cal, frame.score.to_numpy())
            values[role] = 2. * u - 1.
            rejected = frame.score.to_numpy() > point.threshold
            mismatches += int(((u > target) != rejected).sum())
            proteins.append(frame[COLUMNS].assign(model=model, role=role, k=k, distance=frame.score.to_numpy(),
                                                  U=u, NIE=values[role], rejected=rejected))
        held = scores[model]["held_out"]
        family = family_means(held, values["held_out"]).assign(model=model, k=k)
        families.append(family)
        fixed[model] = family.sort_values("cazy_family").nie.to_numpy()
        mean, auc = float(family.nie.mean()), calibration_auroc(cal, held, held.score.to_numpy())
        error = abs((mean + 1) / 2 - auc)
        require(error < 1e-12, f"Mean NIE disagrees with the calibration AUROC: {model}, {error}")
        low, high = interval(draws[:, j])
        summary.append(dict(
            model=model, k=k, n_calibration=len(cal), n_held_out=len(held), n_families=len(family),
            nie_mean=mean, nie_ci_lo=low, nie_ci_hi=high,
            auroc_calibration_vs_held_out=auc, identity_error=error,
            auroc_known_evaluation_vs_held_out=point.roc_auc,
            known_evaluation_nie_mean=float(values["known_evaluation"].mean()),
            known_evaluation_acceptance=point.known_acceptance,
            rejection95=point.heldout_rejection, rejection95_ci_lo=point.ci_lo, rejection95_ci_hi=point.ci_hi,
            n_rank_threshold_mismatches=mismatches))
    baseline, conditioned = [config["comparison"][key] for key in ["baseline", "conditioned"]]
    delta = fixed[conditioned] - fixed[baseline]
    low, high = interval(draws[:, models.index(conditioned)] - draws[:, models.index(baseline)])
    effects = pd.DataFrame([dict(mean=float(delta.mean()), ci_lo=float(low), ci_hi=float(high),
                                 baseline=baseline, model=conditioned, **sign_counts(delta))])
    family = pd.concat(families, ignore_index=True)
    pd.concat(proteins, ignore_index=True).to_csv(output / "tables/nie_per_protein.csv.gz", index=False)
    family.to_csv(output / "tables/nie_per_family.csv", index=False)
    pd.DataFrame(summary).to_csv(output / "tables/nie_summary.csv", index=False)
    effects.to_csv(output / "tables/nie_paired_effects.csv", index=False)
    pd.DataFrame(draws, columns=models).to_csv(output / "tables/nie_bootstrap_draws.csv.gz", index=False)
    return family, effects
