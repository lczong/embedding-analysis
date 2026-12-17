"""A and C. Family-level negative controls and repeated perturbations."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .graph import others
from .metrics import METRICS, evaluate, rank_scores, Scorer
from .prepare import search


def clean(s):
    rows, members = [], []
    def add(kind, key, idx):
        if len(idx) >= 10:
            rows.append(dict(kind=kind, truth=key, positive=kind=="held_out", **s.score(idx)))
            members.append(pd.DataFrame(dict(kind=kind, cluster=key, query_row=idx)))
    for (role, family), idx in s.meta.groupby(["role","family"]).indices.items():
        if role not in ("known_evaluation","held_out"):
            continue
        add(role, family, idx)
        if role == "known_evaluation" and len(idx) >= 30:
            x = s.q[idx]
            point = np.argmin(others(x,10)[0].mean(1,dtype=float))
            m = min(25, len(idx)//2)
            near = search(x,x[[point]],m+1)[1][0]
            add("core", family, idx[np.r_[point,near[near!=point][:m]]])
    for name in ("non_target","disprot","shuffled"):
        labels = s.labels[name+"_k10_r2"]
        for j in np.unique(labels):
            add(name, str(j), s.labels[name+"_rows"][labels == j])
    pd.concat(members).to_csv(s.base/"a_members.csv.gz", index=False)
    f = rank_scores(pd.DataFrame(rows))
    f.to_csv(s.base/"a_clusters.csv", index=False)
    evaluate(f,s.k,True).to_csv(s.base/"a_eval.csv", index=False)
    corr = []
    for subset, data in [("all",f),("held_out",rank_scores(f[f.positive]))]:
        corr.append(data[METRICS].corr(method="spearman").rename_axis("metric").reset_index().assign(subset=subset))
    pd.concat(corr).to_csv(s.base/"c_correlations.csv", index=False)
    return f


def noise(s, f):
    rng = np.random.default_rng(42)
    nt = np.flatnonzero(s.meta.role=="non_target")
    families = s.meta[s.meta.role=="held_out"].groupby("family").groups
    neg = f[~f.positive]
    reference = f[f.positive].set_index("truth")
    baseline = evaluate(f,s.k).set_index("metric").auprc
    tests, scores = [], []
    for rep in range(20):
        draws = {key:rng.choice(nt, int(np.ceil(len(idx)/4)), replace=False) for key,idx in families.items()}
        for frac in [0,.05,.1,.2]:
            clusters = []
            for key,idx in families.items():
                k = round(len(idx)*frac/(1-frac))
                clusters.append(dict(truth=key, positive=True, kind="held_out", added=k,
                                     **s.score(np.r_[idx.to_numpy(), draws[key][:k]])))
            panel = rank_scores(pd.concat([neg,pd.DataFrame(clusters)],ignore_index=True))
            result = evaluate(panel,s.k)
            result["loss"] = result.metric.map(baseline)-result.auprc
            tests.append(result.assign(repeat=rep, fraction=frac))
            observed = panel[panel.positive].set_index("truth")
            delta = reference[METRICS]-observed[METRICS]
            scores.append(observed.join(delta.add_prefix("loss_")).reset_index().assign(repeat=rep,fraction=frac))
    pd.concat(tests).to_csv(s.base/"c_noise.csv", index=False)
    pd.concat(scores).to_csv(s.base/"c_decay.csv.gz", index=False)


def size(s, clean_data):
    rng = np.random.default_rng(42)
    s.load_train_scores()
    groups = s.train.groupby("family").indices
    known = []
    for key, idx in groups.items():
        if len(idx) >= 15:
            known.append(dict(kind="masked",truth=key, **s.score(idx,key)))
    full = pd.concat([pd.DataFrame(known), clean_data[clean_data.positive].drop(columns="positive")],
                     ignore_index=True)
    rank_scores(full).to_csv(s.base/"c_clusters.csv", index=False)
    stats = []
    for name, panel in [("pooled",full), *full.groupby("kind")]:
        panel = rank_scores(panel)
        for m in METRICS:
            rho,p = spearmanr(np.log10(panel.n),panel[m])
            stats.append(dict(subset=name,metric=m,rho=rho,p=p,families=len(panel)))
    pd.DataFrame(stats).to_csv(s.base/"c_size.csv", index=False)
    large = [(key, idx, key) for key,idx in groups.items() if len(idx)>=120]
    large += [(key, idx.to_numpy(), None) for key, idx in
              s.meta[s.meta.role=="held_out"].groupby("family").groups.items() if len(idx)>=120]
    draws = []
    for rep in range(20):
        samples = [(key, rng.choice(idx,120,replace=False), mask) for key, idx, mask in large]
        for n in (15,30,60,120):
            trial = [dict(truth=key,kind="masked" if mask else "held_out", **s.score(idx[:n],mask))
                     for key,idx,mask in samples]
            draws.append(rank_scores(pd.DataFrame(trial)).assign(repeat=rep))
    all_draws = pd.concat(draws,ignore_index=True)
    keys = ["kind","truth","repeat"]
    ref = all_draws[all_draws.n==120].set_index(keys)[METRICS].add_prefix("base_")
    data = all_draws.join(ref,on=keys)
    for m in METRICS:
        data["delta_"+m] = data[m]-data.pop("base_"+m)
    data.to_csv(s.base/"c_draws.csv.gz", index=False)
    curves = []
    for sub,panel in [("pooled",data), *data.groupby("kind")]:
        for m in METRICS:
            quantiles = panel.groupby("n")["delta_"+m].quantile([.25,.5,.75]).unstack()
            quantiles.columns = ["q25","median","q75"]
            curves.append(quantiles.reset_index().assign(metric=m,subset=sub,families=len(panel)//80))
    pd.concat(curves).to_csv(s.base/"c_drift.csv", index=False)


def stress(system, model):
    s = Scorer(system, model)
    print("reference",s.scale)
    f = clean(s)
    print("A",len(f))
    noise(s, f)
    print("noise")
    size(s, f)
    print("size")
