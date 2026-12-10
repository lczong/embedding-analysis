"""B2: Family-level vs Class-level NIE for held-out families and boundary probes.

Family-level NIE (formal): query d(q -> train) against B_fam = {d(c -> train)}, c in calibration.
Class-level NIE (same operator, new background): B_class = {d(c -> train minus fam(c))}.
Held-out families are absent from train, so their d(q -> train) is already out-of-family.
Within one space both levels are monotone in the same d(q -> train): the class level changes
the scale and the 95% operating point, not the ranking, except where the family level
saturates at +1 (d beyond every calibration distance).
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ..held_out.nie import isolation_excess

GATE = .90
PROBS = (.05, .25, .5, .75, .95)
PROBE_SETS = ("non_target", "shuffled", "disprot")


def levels(bg_family, bg_class, d):
    return isolation_excess(bg_family, d), isolation_excess(bg_class, d)


def held_weights(frame):
    return 1. / frame.groupby("cazy_family").sequence_id.transform("size").to_numpy()


def describe(values, prefix):
    out = {f"{prefix}_mean": float(np.mean(values))}
    out.update({f"{prefix}_q{int(p * 100):02d}": float(np.quantile(values, p)) for p in PROBS})
    return out


def weighted_auc(negative, positive, negative_weights=None):
    w = np.r_[np.ones(len(negative)) if negative_weights is None else negative_weights, np.ones(len(positive))]
    return float(roc_auc_score(np.r_[np.zeros(len(negative)), np.ones(len(positive))], np.r_[negative, positive],
                               sample_weight=w))


def analyze(model, kind, bg_family, bg_class, known_oof, sets, target):
    """`sets`: {name: frame with sequence_id, score (d to full train) [, cazy_family]}."""
    tau_f = float(np.quantile(bg_family, target, method="higher"))
    tau_c = float(np.quantile(bg_class, target, method="higher"))
    sanity = isolation_excess(bg_class, known_oof)
    thresholds = dict(model=model, distance=kind, n_calibration=len(bg_family), threshold_family=tau_f,
                      threshold_class=tau_c, background_family_median=float(np.median(bg_family)),
                      background_class_median=float(np.median(bg_class)),
                      background_family_max=float(np.max(bg_family)), background_class_max=float(np.max(bg_class)),
                      known_eval_class_level_acceptance=float((known_oof <= tau_c).mean()),
                      known_eval_class_level_nie_mean=float(sanity.mean()),
                      known_eval_class_level_nie_median=float(np.median(sanity)))
    proteins, rows, scored = [], [], {}
    for name, frame in sets.items():
        d = frame.score.to_numpy()
        fam, cls = levels(bg_family, bg_class, d)
        scored[name] = (frame, d, fam, cls)
        proteins.append(pd.DataFrame(dict(set=name, sequence_id=frame.sequence_id.to_numpy(),
                                          cazy_family=frame.get("cazy_family", pd.Series([""] * len(frame))).to_numpy(),
                                          model=model, distance=kind, d=d, family_nie=fam, class_nie=cls)))
        row = dict(model=model, distance=kind, set=name, weighting="protein", n=len(d),
                   r95_family=float((fam > GATE).mean()), r95_class=float((cls > GATE).mean()),
                   saturated_family=float((fam == 1).mean()), saturated_class=float((cls == 1).mean()),
                   n_gate_threshold_mismatches=int(((fam > GATE) != (d > tau_f)).sum() + ((cls > GATE) != (d > tau_c)).sum()),
                   **describe(fam, "family_nie"), **describe(cls, "class_nie"))
        rows.append(row)
        if name == "held_out":
            g = frame.assign(f=fam, c=cls, rf=fam > GATE, rc=cls > GATE, sf=fam == 1).groupby("cazy_family")
            means = g[["f", "c", "rf", "rc", "sf"]].mean()
            rows.append(dict(model=model, distance=kind, set=name, weighting="family_macro", n=len(d),
                             n_families=len(means), r95_family=float(means.rf.mean()),
                             r95_class=float(means.rc.mean()), saturated_family=float(means.sf.mean()),
                             family_nie_mean=float(means.f.mean()), class_nie_mean=float(means.c.mean())))
    held, hd, hf, hc = scored["held_out"]
    hw = held_weights(held)
    separation = []
    for name in [s for s in sets if s != "held_out"]:
        _, d, fam, cls = scored[name]
        row = dict(model=model, distance=kind, probe=name, n_held_out=len(hd), n_probe=len(d))
        for weighting, w in [("protein", None), ("held_family", hw)]:
            row[f"auroc_d_{weighting}"] = weighted_auc(hd, d, w)
            row[f"auroc_family_nie_{weighting}"] = weighted_auc(hf, fam, w)
            row[f"auroc_class_nie_{weighting}"] = weighted_auc(hc, cls, w)
        # High-isolation pool: Family-NIE > 0.90 (the formal R95 rejection region).
        hp, pp = hf > GATE, fam > GATE
        row.update(pool_n_held_out=int(hp.sum()), pool_n_probe=int(pp.sum()),
                   pool_frac_held_out=float(hp.mean()), pool_frac_probe=float(pp.mean()),
                   pool_saturated_family_held_out=float((hf[hp] == 1).mean()) if hp.any() else np.nan,
                   pool_saturated_family_probe=float((fam[pp] == 1).mean()) if pp.any() else np.nan)
        if hp.any() and pp.any():
            row["pool_auroc_class_nie"] = weighted_auc(hc[hp], cls[pp])
            row["pool_auroc_family_nie"] = weighted_auc(hf[hp], fam[pp])
            kept = pd.Series(hc[hp] <= GATE, index=held.cazy_family.to_numpy()[hp])
            row["pool_held_out_kept_by_class_gate"] = float(kept.mean())
            row["pool_held_out_kept_by_class_gate_family_macro"] = float(kept.groupby(level=0).mean().mean())
            row["pool_probe_flagged_by_class_gate"] = float((cls[pp] > GATE).mean())
            row["pool_probe_class_nie_median"] = float(np.median(cls[pp]))
            row["pool_held_out_class_nie_median"] = float(np.median(hc[hp]))
        separation.append(row)
    quadrants = []
    for name, (frame, d, fam, cls) in scored.items():
        for f_flag in [False, True]:
            for c_flag in [False, True]:
                m = ((fam > GATE) == f_flag) & ((cls > GATE) == c_flag)
                quadrants.append(dict(model=model, distance=kind, set=name, family_nie_gt_090=f_flag,
                                      class_nie_gt_090=c_flag, n=int(m.sum()), fraction=float(m.mean())))
    families = (held.assign(family_nie=hf, class_nie=hc, family_gt=hf > GATE, class_gt=hc > GATE)
                .groupby(["cazy_class", "cazy_family"])
                .agg(n=("sequence_id", "size"), family_nie=("family_nie", "mean"), class_nie=("class_nie", "mean"),
                     r95_family=("family_gt", "mean"), r95_class=("class_gt", "mean")).reset_index()
                .assign(model=model, distance=kind))
    return (thresholds, pd.DataFrame(rows), pd.DataFrame(separation), pd.DataFrame(quadrants), families,
            pd.concat(proteins, ignore_index=True))
