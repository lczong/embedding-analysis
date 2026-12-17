"""Independent direct-distance spot checks across all six native spaces."""
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from .prepare import ROOT, CASES, require


def check():
    audit = []
    for sys, model in CASES:
        base = ROOT/sys/model/"cache"
        x = np.load(base/"x.npy",mmap_mode="r")
        q = np.load(base/"q.npy",mmap_mode="r")
        f = pd.read_csv(base/"train.csv").family.to_numpy()
        query = pd.read_csv(base/"queries.csv",float_precision="round_trip")
        groups = query.groupby("role").indices
        cols, starts, counts = np.unique(f,return_index=True,return_counts=True)
        targets = [("masked", np.argmax(counts)), ("masked",np.flatnonzero(counts>=15)[0])]
        targets.extend((key,idx[len(idx)//2]) for key,idx in groups.items())
        for name,row in targets:
            mask = name=="masked"
            if mask:
                row = starts[row]
            point = x[row] if mask else q[row]
            dist = np.concatenate([cdist(point[None],x[j:j+4096])[0] for j in range(0,len(x),4096)])
            means = np.add.reduceat(dist,starts)/counts
            if mask:
                dist[f==f[row]] = np.inf
                means[cols==f[row]] = np.inf
                ext = np.load(base/"ext_train.npy")[row]
            else:
                ext = query.ext.iloc[row]
            expected = np.partition(dist,9)[:10].mean()
            b = np.load(base/("b_train.npy" if mask else "b.npy"))[row]
            audit.append(dict(system=sys,model=model,role=name,row=row,
                              knn_error=abs(ext-expected),family_mean_error=abs(b-means.min())))
    out = pd.DataFrame(audit)
    out.to_csv(ROOT/"tables/direct_distance_checks.csv",index=False)
    print(out[["knn_error","family_mean_error"]].max())
    require(out.knn_error.max()<5e-5 and out.family_mean_error.max()<1e-10, "direct distance error")
