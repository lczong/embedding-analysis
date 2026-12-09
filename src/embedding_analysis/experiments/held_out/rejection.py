"""Calibrate on known proteins; evaluate family-macro held-out rejection."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .bootstrap import calibration_family_bootstrap, interval, sign_counts
from .validation import require


def primary_scores(frame, k):
    """Select the requested k explicitly, including when reading legacy caches."""
    column = f"score_k{k}"
    require(column in frame, f"Missing kNN distance column: {column}")
    require(np.isfinite(frame[column]).all(), "Nonfinite kNN scores")
    return frame.assign(score=frame[column])


def evaluate_threshold(cal, known, held, target, method, column="score"):
    """One calibration and evaluation definition for the main result and every k."""
    threshold = float(np.quantile(cal[column], target, method=method))
    rejected = held[column] > threshold
    family = held.assign(rejected=rejected).groupby(["cazy_class", "cazy_family"]).agg(
        n=("sequence_id", "size"), n_rejected=("rejected", "sum"),
        rejection=("rejected", "mean")).reset_index()
    point = dict(threshold=threshold,
                 calibration_acceptance=float((cal[column] <= threshold).mean()),
                 known_acceptance=float((known[column] <= threshold).mean()),
                 rejection_macro=float(family.rejection.mean()),
                 rejection_micro=float(rejected.mean()))
    return family, point


def weighted_cdf(scores, weights, thresholds):
    order = np.argsort(scores, kind="stable")
    total = np.r_[0., np.cumsum(np.asarray(weights)[order])]
    total /= total[-1]
    return total[np.searchsorted(np.asarray(scores)[order], thresholds, side="right")]


def tradeoff_curve(known, held, threshold):
    weights = 1. / held.groupby("cazy_family").sequence_id.transform("size").to_numpy()
    grid = np.unique(np.r_[-np.inf, known.score, held.score, threshold, np.inf])
    acceptance = weighted_cdf(known.score.to_numpy(), np.ones(len(known)), grid)
    rejection = np.clip(1 - weighted_cdf(held.score.to_numpy(), weights, grid), 0, 1)
    area = float(np.trapezoid(rejection, acceptance))
    independent_auc = roc_auc_score(np.r_[np.zeros(len(known)), np.ones(len(held))],
                                    np.r_[known.score, held.score],
                                    sample_weight=np.r_[np.ones(len(known)), weights])
    np.testing.assert_allclose(area, independent_auc, atol=1e-12, rtol=0)
    np.testing.assert_allclose([acceptance[0], rejection[0], acceptance[-1], rejection[-1]], [0, 1, 1, 0], atol=1e-12)
    require((np.diff(acceptance) >= -1e-12).all() and (np.diff(rejection) <= 1e-12).all(), "Nonmonotonic curve")
    return pd.DataFrame(dict(threshold=grid, known_acceptance=acceptance, heldout_rejection=rejection)), area


def calculate(scores, config, output):
    models = [m for m, spec in config['models'].items() if spec['rejection']]
    target = config["calibration_target"]
    points, families, curves, fixed = [], [], [], {}
    for model in models:
        cal, known, held = [scores[model][r] for r in ["calibration", "known_evaluation", "held_out"]]
        family, point = evaluate_threshold(cal, known, held, target, config["quantile_method"])
        threshold = point["threshold"]
        family = family.drop(columns="n_rejected")
        family["model"] = model
        families.append(family)
        fixed[model] = family.sort_values("cazy_family").rejection.to_numpy()
        curve, area = tradeoff_curve(known, held, threshold)
        marker = curve[curve.threshold.eq(threshold)].iloc[0]
        np.testing.assert_allclose([marker.known_acceptance, marker.heldout_rejection],
                                   [(known.score <= threshold).mean(), family.rejection.mean()], atol=1e-12, rtol=0)
        curves.append(curve.assign(model=model))
        points.append(dict(model=model, k=config["rejection_k"], target_calibration_acceptance=target,
                           threshold=threshold, calibration_acceptance=point["calibration_acceptance"],
                           known_acceptance=point["known_acceptance"],
                           heldout_rejection=point["rejection_macro"], roc_auc=area))
    rates, thresholds, isolation = calibration_family_bootstrap(
        {m: scores[m]["calibration"] for m in models}, {m: scores[m]["held_out"] for m in models},
        models, target, config["rejection_bootstrap_replicates"], config["seed"])
    points = pd.DataFrame(points)
    for j, model in enumerate(models):
        points.loc[points.model.eq(model), ["ci_lo", "ci_hi"]] = interval(rates[:, j])
        points.loc[points.model.eq(model), ["threshold_ci_lo", "threshold_ci_hi"]] = interval(thresholds[:, j])
    baseline, conditioned = [config["comparison"][k] for k in ["baseline", "conditioned"]]
    delta = fixed[conditioned] - fixed[baseline]
    lo, hi = interval(rates[:, models.index(conditioned)] - rates[:, models.index(baseline)])
    effects = pd.DataFrame([dict(mean=float(delta.mean()), ci_lo=float(lo), ci_hi=float(hi),
                                 baseline=baseline, model=conditioned, **sign_counts(delta))])
    family = pd.concat(families, ignore_index=True)
    pd.concat(curves, ignore_index=True).to_csv(output / "tables/acceptance_rejection_curves.csv.gz", index=False)
    family.to_csv(output / "tables/rejection_per_family.csv", index=False)
    points.to_csv(output / "tables/rejection_operating_points.csv", index=False)
    effects.to_csv(output / "tables/rejection_paired_effects.csv", index=False)
    pd.DataFrame({f"{model}__{field}": array[:, j]
                  for field, array in [("rejection", rates), ("threshold", thresholds)]
                  for j, model in enumerate(models)}).to_csv(output / "tables/rejection_bootstrap_draws.csv.gz", index=False)
    return family, points, effects, isolation
