"""Join family-aligned centroid NAE, rejection and NIE effects with paired intervals."""
import pandas as pd
import numpy as np
from .validation import require


def calculate(parent, parent_effects, rejection, rejection_effects, nie, nie_effects, config, output):
    baseline, conditioned = [config["comparison"][k] for k in ["baseline", "conditioned"]]
    m = config["paired_parent_M"]
    keys = ["cazy_class", "cazy_family", "n"]
    p = parent[parent.M.eq(m)].pivot(index=keys, columns="model", values="nae")[[baseline, conditioned]]
    r = rejection.pivot(index=keys, columns="model", values="rejection")[[baseline, conditioned]]
    i = nie.pivot(index=keys, columns="model", values="nie")[[baseline, conditioned]]
    require(set(p.index) == set(r.index) == set(i.index), "Parent/rejection/NIE family identities or counts differ")
    r, i = r.reindex(p.index), i.reindex(p.index)
    paired = pd.DataFrame(index=p.index)
    for name, table in [("centroid_nae", p), ("rejection", r), ("nie", i)]:
        paired[f"direct_{name}"] = table[baseline]
        paired[f"conditioned_{name}"] = table[conditioned]
        paired[f"delta_{name}"] = table[conditioned] - table[baseline]
    paired = paired.reset_index().assign(parent_M=m, rejection_k=config["rejection_k"],
                                        calibration_target=config["calibration_target"])
    ps = parent_effects[parent_effects.M.eq(m) & parent_effects.model.eq(conditioned)
                        & parent_effects.baseline.eq(baseline)].iloc[0]
    summaries = []
    for metric, source, interval in [
        ("delta_centroid_nae", ps, "paired held-out-family percentile interval"),
        ("delta_rejection", rejection_effects.iloc[0], "paired calibration + held-out-family percentile interval"),
        ("delta_nie", nie_effects.iloc[0], "paired calibration + held-out-family percentile interval")]:
        np.testing.assert_allclose(paired[metric].mean(), source["mean"], atol=1e-12, rtol=0)
        summaries.append(dict(metric=metric, mean=source["mean"], ci_lo=source.ci_lo, ci_hi=source.ci_hi,
                              n_improved=int(source.n_improved), n_worse=int(source.n_worse), n_equal=int(source.n_equal),
                              statistic="family-macro mean", interval=interval))
    paired.to_csv(output / "tables/paired_family_effects.csv", index=False)
    pd.DataFrame(summaries).to_csv(output / "tables/paired_summary.csv", index=False)
