"""B. Predictions use no source or family information from the mixed query pool."""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, f1_score

from .metrics import Scorer, rank_scores, evaluate

OLD, NEW, NT = "known_evaluation", "held_out", "non_target"


def majority(z, centers, parents):
    dist = cdist(z.mean(0, dtype=float)[None], centers)[0]
    top = np.argsort(dist, kind="stable")[:10]
    labels = parents[top]
    return min(np.unique(labels), key=lambda c: (-(labels==c).sum(), dist[top[labels==c]].mean(), c))


def gcd(frame):
    """One Hungarian assignment on target families. Also give conditional coverage."""
    df = frame[frame.role != NT]
    valid = df[df.cluster >= 0]
    counts = pd.crosstab(valid.cluster, valid.family)
    i, j = linear_sum_assignment(counts.to_numpy(), maximize=True)
    correct = df.cluster.map(dict(zip(counts.index[i],counts.columns[j]))) == df.family
    result = {}
    for name, group in [("all",df), ("old",df[df.role==OLD]), ("new",df[df.role==NEW])]:
        result["acc_"+name] = correct.loc[group.index].mean()
        result["conditional_"+name] = correct.loc[group.index[group.cluster>=0]].mean()
        result["coverage_"+name] = (group.cluster>=0).mean()
    for label, subset in [("clustered", valid), ("isolated", valid[valid.rejected])]:
        held = subset[subset.role==NEW]
        result["ari_"+label] = adjusted_rand_score(held.family, held.cluster)
        result["nmi_"+label] = normalized_mutual_info_score(held.family, held.cluster)
    return result


def truth_table(frame):
    """Match to a single family. Denominators include all pre-filter family members."""
    sizes = frame.loc[frame.role==NEW, "family"].value_counts()
    groups = frame[frame.cluster>=0]
    hits = pd.crosstab(groups.cluster,groups.family).reindex(columns=sizes.index,fill_value=0)
    counts = groups.groupby("cluster").size()
    overlap = hits/(sizes.to_numpy()[None,:]+counts.to_numpy()[:,None]-hits)
    best = overlap.max().rename("jaccard").rename_axis("family").reset_index()
    info = []
    for lab, row in hits.iterrows():
        family = row.idxmax()
        purity = row.max()/counts[lab]
        coverage = row.max()/sizes[family]
        info.append(dict(cluster=lab, truth=family if purity else "", purity=purity,
                         held_share=row.sum()/counts[lab], coverage=coverage,
                         positive=purity>=.7 and coverage>=.5))
    return pd.DataFrame(info), best


def states(frame):
    """Disjoint predictions. Correct accept/partial also require the appropriate label."""
    reject = frame.rejected
    full = reject & ~frame.cohesive
    frame["prediction"] = np.select([~reject, full], [OLD, NT], default=NEW)
    label_ok = np.select([~reject, full], [frame.nn==frame.family, True], default=frame.vote==frame.parent)
    ok = (frame.prediction == frame.role) & label_ok
    result = dict(acc=ok.mean(), state_only_acc=(frame.prediction==frame.role).mean(),
                  state_only_f1=f1_score(frame.role, frame.prediction,average="macro"))
    scores = []
    for name, label in [(OLD,"known"),(NEW,"partial"),(NT,"full")]:
        true = frame.role==name
        tp = (ok & true).sum()
        result[label] = tp/true.sum()
        scores.append(2*tp/(true.sum()+(frame.prediction==name).sum()))
    result["macro_f1"] = np.mean(scores)
    result["partial_gate_vote"] = (reject & (frame.vote==frame.parent))[frame.role==NEW].mean()
    result["full_gate_only"] = reject[frame.role==NT].mean()
    return result


def mixed(s):
    clusters, summaries, tests, jac, proteins = [], [], [], [], []
    for route in ["isolated","full"]:
        idx = s.labels[route+"_rows"]
        for grid in ["k10_r2","k15_r1"]:
            params = dict(route=route,grid=grid)
            labels = s.labels[route+"_"+grid]
            frame = s.meta.loc[s.labels["full_rows"]].copy()
            frame["rejected"] = frame.ext > s.tau
            frame["cluster"] = -1
            frame.loc[idx,"cluster"] = labels
            stats = []
            for lab in np.unique(labels):
                rows = idx[labels==lab]
                vote = majority(s.q[rows],s.centers,s.parents)
                stats.append(dict(cluster=lab,vote=vote,**s.score(rows)))
            panel = rank_scores(pd.DataFrame(stats))
            panel["cohesive"] = (panel.E_ext>1) & (panel.I_relative>=-1)
            frame = frame.join(panel.set_index("cluster")[["vote","cohesive"]],on="cluster")
            frame["cohesive"] = frame.cohesive.eq(True)
            truth, best = truth_table(frame)
            panel = panel.merge(truth, validate="one_to_one",on="cluster")
            summaries.append(dict(**params, **gcd(frame), **states(frame), jaccard=best.jaccard.median(),
                                  n_pool=len(idx), positives=panel.positive.sum(), clusters=len(panel)))
            tests.append(evaluate(panel,s.k).assign(**params))
            jac.append(best.assign(**params))
            clusters.append(panel.assign(**params))
            proteins.append(frame.assign(**params))
    for name, rows in [("clusters",clusters),("eval",tests),("jaccard",jac),("proteins.gz",proteins)]:
        path = "b_proteins.csv.gz" if name.endswith(".gz") else f"b_{name}.csv"
        pd.concat(rows).to_csv(s.base/path,index=False)
    pd.DataFrame(summaries).to_csv(s.base/"b_routes.csv",index=False)
