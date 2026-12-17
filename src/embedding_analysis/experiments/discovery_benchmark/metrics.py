"""All scores point upwards. No candidate score uses the cluster truth labels."""
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist, squareform
from sklearn.metrics import average_precision_score, roc_auc_score

from .graph import others
from .prepare import ROOT, read_json, require
from ..held_out.nie import midrank

RAW = ["C1","C2","C3","C4","C5_strict","C5_robust","E_ext","I_knn","I_pair"]
METRICS = RAW + ["S1_gated","S2_gated","S1_rank","S2_rank"]


def rank_scores(frame):
    """Continuous encodings of lexicographic order. Gate failures keep E, passes score >1."""
    f = frame.copy()
    good = f.E_ext > 1
    for name, axis in [("S1","I_knn"), ("S2","I_pair")]:
        for suffix in ["gated","rank"]:
            col = name+"_"+suffix
            f[col] = f.E_ext.copy()
            if suffix == "gated":
                f.loc[good, col] = 1 + 1/(1-f.loc[good, axis])
            else:
                ranks = f.loc[good, ["E_ext",axis]].rank(pct=True)
                f.loc[good, col] = 1 + ranks.mean(axis=1)
    return f


def evaluate(f, k, fpr=False):
    y = f.positive.to_numpy(bool)
    rows = []
    for m in METRICS:
        scores = f[m].to_numpy()
        require(np.isfinite(scores).all(), m)
        top = np.argsort(-scores, kind="stable")[:k]
        result = dict(metric=m, candidates=len(f), positives=y.sum(), k=k,
                      top_hits=f.iloc[top].loc[y[top], "truth"].nunique(),
                      precision_k=y[top].sum()/k, auprc=np.nan, auroc=np.nan)
        if y.any() and not y.all():
            result.update(auprc=average_precision_score(y, scores), auroc=roc_auc_score(y, scores))
        if fpr:
            threshold = np.sort(scores[y])[-int(np.ceil(.9*y.sum()))]
            result.update(cutoff=threshold, tpr=np.mean(scores[y] >= threshold))
            for name, group in f[~y].groupby("kind"):
                result["fpr_"+name] = (group[m] >= threshold).mean()
                result["n_"+name] = len(group)
        rows.append(result)
    return pd.DataFrame(rows)


def pair_summary(z, block=512):
    """Mean per member, diameter and linear P95 of ordered off-diagonal distances."""
    n = len(z)
    if n < 2:
        raise ValueError("pair requires two members")
    z = np.asarray(z, dtype=float)
    if n <= 256:
        pairs = pdist(z)
        a = squareform(pairs).sum(axis=1)/(n-1)
    else:
        pairs = np.empty(n*(n-1)//2)
        a = np.empty(n)
        norm = np.einsum("ij,ij->i", z, z)
        pos = 0
        for start in range(0, n, block):
            d = z[start:start+block] @ z.T
            d *= -2
            d += norm
            d += norm[start:start+block, None]
            np.sqrt(np.maximum(d, 0, out=d), out=d)
            d[np.arange(len(d)), start+np.arange(len(d))] = 0
            a[start:start+block] = d.sum(1)/(n-1)
            for j, row in enumerate(d, start):
                v = row[j+1:]
                pairs[pos:pos+len(v)] = v
                pos += len(v)
    diameter = pairs.max()
    h = .95*(2*len(pairs)-1)
    lo, hi = int(h)//2, int(np.ceil(h))//2
    pairs.partition([lo, hi])
    q95 = pairs[lo] + (h-int(h))*(pairs[hi]-pairs[lo])
    return a, diameter, q95


def silhouette(a,b):
    return np.divide(b-a, np.maximum(a,b), out=np.zeros_like(a), where=np.maximum(a,b)>0)


def center(x):
    mu = x.mean(0, dtype=float)
    return mu, np.linalg.norm(x-mu, axis=1).mean()


class Scorer:
    def __init__(self, system, model):
        self.base = ROOT/system/model
        self.tau = read_json(self.base/"anchor.json")["tau"]
        dest = self.base/"cache"
        self.labels = dict(np.load(self.base/"labels.npz"))
        self.q = np.load(dest/"q.npy", mmap_mode="r")
        self.x = np.load(dest/"x.npy", mmap_mode="r")
        self.meta = pd.read_csv(dest/"queries.csv", float_precision="round_trip", keep_default_na=False)
        self.train = pd.read_csv(dest/"train.csv", keep_default_na=False)
        self.ext = self.meta.ext.to_numpy()
        self.u = self.meta.u.to_numpy()
        self.b = np.load(dest/"b.npy")
        self.cal = np.load(dest/"cal.npy")
        groups = self.train.groupby("family").indices
        self.fams = np.array(list(groups))
        self.parents = self.train.groupby("family").parent.first().to_numpy()
        centers, spreads, means = [], [], []
        for rows in groups.values():
            z = self.x[rows]
            mu, sd = center(z)
            centers.append(mu)
            spreads.append(sd)
            means.append(pair_summary(z)[0].mean() if len(z)>1 else np.nan)
        self.centers = np.stack(centers)
        self.spreads = np.array(spreads)
        self.scale = np.nanmedian(means)
        self.k = self.meta[self.meta.role == "held_out"].family.nunique()
        pd.DataFrame(dict(family=self.fams, spread=spreads, pair_mean=means)).to_csv(
            self.base/"reference.csv", index=False)

    def load_train_scores(self):
        self.train_ext = np.load(self.base/"cache/ext_train.npy")
        self.train_b = np.load(self.base/"cache/b_train.npy")
        self.train_u = midrank(self.cal, self.train_ext)

    def score(self, rows, mask=None):
        if mask is None:
            z, e, b, u = self.q[rows], self.ext[rows], self.b[rows], self.u[rows]
        else:
            z, e, b, u = self.x[rows], self.train_ext[rows], self.train_b[rows], self.train_u[rows]
        a, diam, p95 = pair_summary(z)
        intra = others(z, min(10,len(z)-1))[0].mean(1,dtype=float)
        med, inside = np.median(e), np.median(intra)
        mu, spread = center(z)
        dist = cdist(mu[None], self.centers)[0]
        if mask is not None:
            dist[self.fams == mask] = np.inf
        if min(diam, p95, med, dist.min()) <= 0:
            raise ValueError("degenerate cluster")
        return dict(n=len(z), C1=1-inside/med, C2=np.median(silhouette(intra,e)),
                    C3=np.median(silhouette(a,b)), C4=-np.max((spread+self.spreads)/dist),
                    C5_strict=e.min()/diam, C5_robust=np.quantile(e,.05)/p95,
                    E_ext=med/self.tau, R95_frac=np.mean(e>self.tau), U10=np.median(u),
                    I_knn=-inside/self.tau, I_pair=-a.mean(), I_relative=-a.mean()/self.scale)
