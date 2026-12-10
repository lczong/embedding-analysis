"""A1: s_k vs mean_s_k vs mean_cos_k under the formal calibration, NIE and bootstrap.

Every scalar is passed through the unmodified formal functions (`evaluate_threshold`,
`tradeoff_curve`, `midrank`, `calibration_auroc`, `calibration_family_bootstrap`), so s_10 must
reproduce the published held-out tables and only the distance scalar changes.
"""
import numpy as np
import pandas as pd

from ..held_out.bootstrap import (calibration_family_bootstrap, family_draws, interval, sign_counts,
                                  summarize_family)
from ..held_out.data import COLUMNS
from ..held_out.nie import calibration_auroc, family_means, midrank
from ..held_out.rejection import evaluate_threshold, tradeoff_curve
from ..held_out.validation import require
from .scores import scalar

ROLES = ("calibration", "known_evaluation", "held_out")
IDENTITY_TOLERANCE = 1e-12
BINS = ((1, 5, "<=5"), (6, 10, "6-10"), (11, 20, "11-20"), (21, 50, "21-50"), (51, np.inf, ">50"))


def score_frames(roles, distances, kind, k):
    """{model: {role: role metadata + score}} for one distance definition."""
    return {model: {role: roles[role][COLUMNS].assign(score=scalar(arrays[role], k, kind)).reset_index(drop=True)
                    for role in ROLES}
            for model, arrays in distances.items()}


def evaluate(scores, models, config, comparison, replicates=None, seed=None, draws=None):
    """Formal operating point, NIE, AUROCs and calibration-inclusive intervals for each model."""
    target, method = config["calibration_target"], config["quantile_method"]
    if draws is None:
        draws = calibration_family_bootstrap(
            {m: scores[m]["calibration"] for m in models}, {m: scores[m]["held_out"] for m in models},
            models, target, replicates or config["rejection_bootstrap_replicates"],
            config["seed"] if seed is None else seed)
    rates, thresholds, isolation = draws
    rows, families, fixed = [], [], {"nie": {}, "rejection95": {}}
    for j, model in enumerate(models):
        cal, known, held = [scores[model][role] for role in ROLES]
        family, point = evaluate_threshold(cal, known, held, target, method)
        threshold = point["threshold"]
        _, auc_known = tradeoff_curve(known, held, threshold)
        u_held, u_known = midrank(cal.score, held.score), midrank(cal.score, known.score)
        nie_family = family_means(held, 2 * u_held - 1)
        mean = float(nie_family.nie.mean())
        auc_cal = calibration_auroc(cal.score.to_numpy(), held, held.score.to_numpy())
        error = abs((mean + 1) / 2 - auc_cal)
        require(error < IDENTITY_TOLERANCE, f"Mean NIE identity fails: {model}, {error}")
        mismatches = int(((u_held > target) != (held.score > threshold)).sum()
                         + ((u_known > target) != (known.score > threshold)).sum())
        nie_lo, nie_hi = interval(isolation[:, j])
        r_lo, r_hi = interval(rates[:, j])
        t_lo, t_hi = interval(thresholds[:, j])
        rows.append(dict(
            model=model, n_calibration=len(cal), n_known_evaluation=len(known), n_held_out=len(held),
            n_families=len(nie_family), nie_mean=mean, nie_ci_lo=nie_lo, nie_ci_hi=nie_hi,
            auroc_calibration_vs_held_out=auc_cal, identity_error=error,
            auroc_known_evaluation_vs_held_out=auc_known,
            known_evaluation_nie_mean=float((2 * u_known - 1).mean()),
            known_evaluation_nie_median=float(np.median(2 * u_known - 1)),
            known_evaluation_acceptance=point["known_acceptance"],
            calibration_acceptance=point["calibration_acceptance"],
            rejection95=point["rejection_macro"], rejection95_ci_lo=r_lo, rejection95_ci_hi=r_hi,
            rejection95_micro=point["rejection_micro"], threshold=threshold,
            threshold_ci_lo=t_lo, threshold_ci_hi=t_hi, n_rank_threshold_mismatches=mismatches))
        merged = family.merge(nie_family, on=["cazy_class", "cazy_family", "n"], validate="one_to_one")
        families.append(merged.assign(model=model))
        merged = merged.sort_values("cazy_family")
        fixed["nie"][model] = merged.nie.to_numpy()
        fixed["rejection95"][model] = merged.rejection.to_numpy()
    baseline, conditioned = comparison["baseline"], comparison["conditioned"]
    b, c = models.index(baseline), models.index(conditioned)
    paired = []
    for metric, array in [("nie", isolation), ("rejection95", rates)]:
        delta = fixed[metric][conditioned] - fixed[metric][baseline]
        lo, hi = interval(array[:, c] - array[:, b])
        paired.append(dict(metric=metric, baseline=baseline, model=conditioned, mean=float(delta.mean()),
                           ci_lo=float(lo), ci_hi=float(hi), **sign_counts(delta)))
    return pd.DataFrame(rows), pd.concat(families, ignore_index=True), pd.DataFrame(paired), draws


ANCHOR_COLUMNS = ["n_calibration", "n_held_out", "n_families", "nie_mean", "nie_ci_lo", "nie_ci_hi",
                  "auroc_calibration_vs_held_out", "identity_error", "auroc_known_evaluation_vs_held_out",
                  "known_evaluation_nie_mean", "known_evaluation_acceptance", "rejection95",
                  "rejection95_ci_lo", "rejection95_ci_hi", "n_rank_threshold_mismatches"]


def anchor(summary, paired, formal_tables):
    """Compare the s_10 rows with the published nie_summary / paired effects / operating points."""
    rows = []
    published = pd.read_csv(formal_tables / "nie_summary.csv").set_index("model")
    ours = summary.set_index("model")
    for model in published.index:
        for column in ANCHOR_COLUMNS:
            rows.append(dict(table="nie_summary.csv", model=model, column=column,
                             ours=float(ours.loc[model, column]), published=float(published.loc[model, column])))
    for name, metric in [("nie_paired_effects.csv", "nie"), ("rejection_paired_effects.csv", "rejection95")]:
        pub = pd.read_csv(formal_tables / name).iloc[0]
        mine = paired.set_index("metric").loc[metric]
        for column in ["mean", "ci_lo", "ci_hi", "n_improved", "n_worse", "n_equal"]:
            rows.append(dict(table=name, model=pub.model, column=column, ours=float(mine[column]),
                             published=float(pub[column])))
    points = pd.read_csv(formal_tables / "rejection_operating_points.csv").set_index("model")
    for model in points.index:
        for column, mine in [("known_acceptance", "known_evaluation_acceptance"), ("heldout_rejection", "rejection95"),
                             ("roc_auc", "auroc_known_evaluation_vs_held_out"), ("ci_lo", "rejection95_ci_lo"),
                             ("ci_hi", "rejection95_ci_hi"), ("calibration_acceptance", "calibration_acceptance")]:
            rows.append(dict(table="rejection_operating_points.csv", model=model, column=column,
                             ours=float(ours.loc[model, mine]), published=float(points.loc[model, column])))
    out = pd.DataFrame(rows)
    out["abs_diff"] = (out.ours - out.published).abs()
    return out


def k_anchor(points, formal_tables):
    """s_k point estimates against the published k-sensitivity operating points (all k)."""
    published = pd.read_csv(formal_tables / "k_sensitivity_operating_points.csv")
    mine = points[points.distance.eq("s_k")].set_index(["model", "k"])
    rows = []
    for _, row in published.iterrows():
        m = mine.loc[(row.model, row.k)]
        for column, ours in [("nie_macro", "nie_mean"), ("rejection_macro", "rejection95"),
                             ("known_acceptance", "known_evaluation_acceptance"),
                             ("calibration_acceptance", "calibration_acceptance"),
                             ("rejection_micro", "rejection95_micro")]:
            rows.append(dict(table="k_sensitivity_operating_points.csv", model=row.model, k=int(row.k), column=column,
                             ours=float(m[ours]), published=float(row[column])))
        rows.append(dict(table="k_sensitivity_operating_points.csv (float32 threshold)", model=row.model, k=int(row.k),
                         column="threshold", ours=float(m["threshold"]), published=float(row["threshold"])))
    out = pd.DataFrame(rows)
    out["abs_diff"] = (out.ours - out.published).abs()
    return out


def without_family(scores, family):
    return {m: {r: (f[f.cazy_family.ne(family)].reset_index(drop=True) if r == "held_out" else f)
                for r, f in roles.items()} for m, roles in scores.items()}


def family_only_effects(families, models, comparison, replicates=50000, seed=42):
    """Family-only paired intervals (the convention of the published GH161 note)."""
    baseline, conditioned = comparison["baseline"], comparison["conditioned"]
    rows = []
    for metric, column in [("nie", "nie"), ("rejection95", "rejection")]:
        table = families.pivot(index="cazy_family", columns="model", values=column).sort_index()
        delta = (table[conditioned] - table[baseline]).to_numpy()
        draws = family_draws(len(delta), replicates, seed)
        rows.append(dict(metric=metric, baseline=baseline, model=conditioned, n_families=len(delta),
                         interval="family_only", replicates=replicates, **summarize_family(delta, draws),
                         **sign_counts(delta)))
        for model in models:
            rows.append(dict(metric=metric, baseline="", model=model, n_families=len(delta), interval="family_only",
                             replicates=replicates, **summarize_family(table[model].to_numpy(), draws)))
    return pd.DataFrame(rows)


def size_bin(sizes):
    labels = np.empty(len(sizes), dtype=object)
    for low, high, name in BINS:
        labels[(sizes >= low) & (sizes <= high)] = name
    require(pd.notna(labels).all(), "Unbinned training family size")
    return labels


def fairness(roles, train, scores_by_kind, models, config, replicates, seed, reference="s_k"):
    """Known-evaluation acceptance and NIE by training-family size bin, with paired intervals.

    Each replicate resamples calibration proteins within family (shared across models and
    distance definitions; thresholds and NIE backgrounds are recomputed) and known-evaluation
    families within each size bin.
    """
    target = config["calibration_target"]
    sizes = train.cazy_family.value_counts()
    known, cal = roles["known_evaluation"], roles["calibration"]
    n_train = sizes.reindex(known.cazy_family).to_numpy()
    require(not np.isnan(n_train).any(), "Known family absent from training")
    bins = size_bin(n_train)
    names = [name for _, _, name in BINS]
    kinds = list(scores_by_kind)
    point, per_family = [], []
    data = {}
    for model in models:
        for kind in kinds:
            c = scores_by_kind[kind][model]["calibration"].score.to_numpy()
            q = scores_by_kind[kind][model]["known_evaluation"].score.to_numpy()
            data[model, kind] = (c, q)
            tau = float(np.quantile(c, target, method="higher"))
            accepted = q <= tau
            nie = 2 * midrank(c, q) - 1
            frame = known[["sequence_id", "cazy_class", "cazy_family"]].assign(
                n_train=n_train, size_bin=bins, accepted=accepted, nie=nie)
            fam = frame.groupby(["cazy_class", "cazy_family"]).agg(
                n_train=("n_train", "first"), size_bin=("size_bin", "first"), n=("sequence_id", "size"),
                acceptance=("accepted", "mean"), nie_mean=("nie", "mean")).reset_index()
            per_family.append(fam.assign(model=model, distance=kind))
            for name in names + ["all"]:
                sub = frame if name == "all" else frame[frame.size_bin.eq(name)]
                fsub = fam if name == "all" else fam[fam.size_bin.eq(name)]
                point.append(dict(model=model, distance=kind, size_bin=name, n_proteins=len(sub),
                                  n_families=len(fsub), threshold=tau, acceptance=float(sub.accepted.mean()),
                                  acceptance_family_macro=float(fsub.acceptance.mean()),
                                  nie_median=float(sub.nie.median()), nie_mean=float(sub.nie.mean())))
    point = pd.DataFrame(point)
    # Shared bootstrap.
    rng = np.random.default_rng(seed)
    cal_groups = list(cal.groupby("cazy_family", sort=True).indices.values())
    fam_index = known.groupby("cazy_family", sort=True).indices
    fam_bin = pd.Series(bins, index=known.cazy_family).groupby(level=0).first()
    bin_groups = {name: [fam_index[f] for f in sorted(fam_bin.index[fam_bin.eq(name)])] for name in names}
    bin_groups = {name: groups for name, groups in bin_groups.items() if groups}
    bin_groups["all"] = [fam_index[f] for f in sorted(fam_index)]
    point = point[point.size_bin.isin(list(bin_groups))].reset_index(drop=True)
    stats = {(m, kd, name, s): np.empty(replicates) for m in models for kd in kinds
             for name in bin_groups for s in ["acceptance", "nie_median"]}
    for b in range(replicates):
        sample = np.concatenate([rng.choice(g, len(g), replace=True) for g in cal_groups])
        picks = {name: np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
                 for name, groups in bin_groups.items()}
        for (model, kind), (c, q) in data.items():
            cs = np.sort(c[sample])
            tau = np.quantile(cs, target, method="higher")
            accepted = q <= tau
            nie = (np.searchsorted(cs, q, "left") + np.searchsorted(cs, q, "right")) / len(cs) - 1.
            for name, idx in picks.items():
                stats[model, kind, name, "acceptance"][b] = accepted[idx].mean()
                stats[model, kind, name, "nie_median"][b] = np.median(nie[idx])
    for stat in ["acceptance", "nie_median"]:
        lo, hi = zip(*[interval(stats[r.model, r.distance, r.size_bin, stat]) for r in point.itertuples()])
        point[f"{stat}_ci_lo"], point[f"{stat}_ci_hi"] = lo, hi
    paired = []
    for model in models:
        for kind in kinds:
            if kind == reference:
                continue
            for name in list(bin_groups):
                ref = point[(point.model == model) & (point.distance == reference) & (point.size_bin == name)].iloc[0]
                alt = point[(point.model == model) & (point.distance == kind) & (point.size_bin == name)].iloc[0]
                row = dict(model=model, distance=kind, reference=reference, size_bin=name,
                           n_proteins=int(ref.n_proteins), n_families=int(ref.n_families))
                for stat in ["acceptance", "nie_median"]:
                    lo, hi = interval(stats[model, kind, name, stat] - stats[model, reference, name, stat])
                    row[f"delta_{stat}"] = float(alt[stat] - ref[stat])
                    row[f"delta_{stat}_ci_lo"], row[f"delta_{stat}_ci_hi"] = float(lo), float(hi)
                row["acceptance_significant"] = bool(row["delta_acceptance_ci_lo"] > 0 or row["delta_acceptance_ci_hi"] < 0)
                paired.append(row)
    return point, pd.DataFrame(paired), pd.concat(per_family, ignore_index=True)


def fairness_points(roles, train, scores_by_kind, models, config):
    """Point estimates only (used across the k grid)."""
    target = config["calibration_target"]
    sizes = train.cazy_family.value_counts()
    known = roles["known_evaluation"]
    bins = size_bin(sizes.reindex(known.cazy_family).to_numpy())
    rows = []
    for kind, scores in scores_by_kind.items():
        for model in models:
            c = scores[model]["calibration"].score.to_numpy()
            q = scores[model]["known_evaluation"].score.to_numpy()
            tau = np.quantile(c, target, method="higher")
            nie = 2 * midrank(c, q) - 1
            for name in [n for _, _, n in BINS]:
                m = bins == name
                rows.append(dict(model=model, distance=kind, size_bin=name, n_proteins=int(m.sum()),
                                 acceptance=float((q[m] <= tau).mean()), nie_median=float(np.median(nie[m]))))
    return pd.DataFrame(rows)
