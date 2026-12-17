"""D. Recompute mean-distance Track A and audit both frozen T010 partitions."""
import json

import numpy as np
import pandas as pd

from .metrics import METRICS, rank_scores
from .prepare import BASE, ROOT, RUMEN, digest, require

CORE = ["C123","C75","C111","C99","C17","C94","C98","C84","C80","C95"]


def partitions(s):
    dest = ROOT/"rumen"
    idx = np.flatnonzero(s.meta.role=="rumen")
    frame = s.meta.iloc[idx][["sequence_id","ext","u"]].reset_index(drop=True)
    legacy = RUMEN/"filtering/outputs/caalm_no_pfam_no_dbcan_mmseqs50_leiden/candidate_assignments.npz"
    prefix = RUMEN/"outputs/pilot_t010_nie_discovery"
    labels = prefix/"artifacts/step3/leiden_nie090_labels.npz"
    original = prefix/"tables/nie_first_assignments.csv.gz"
    select = BASE/"caagent-workflow-v1/outputs/t013_rumen_phase2/panel/selection.tsv"
    sources = {str(p):digest(p) for p in [legacy,labels,original,select]}
    frame["legacy"] = ["C"+str(v) for v in np.load(legacy)["n10_r3_s42"]]
    require(frame.legacy.nunique()==149, "legacy")
    old = np.load(labels)
    new = np.load(dest/"labels.npz")
    before, after = old["members"], new["rumen_rows"]
    np.testing.assert_array_equal(after,np.flatnonzero(frame.u>.95))
    for grid in ["k10_r2","k15_r1"]:
        frame["t010_"+grid] = ""
        frame.loc[before,"t010_"+grid] = ["A090-"+str(v) for v in old[grid+"_s42"]]
        frame["mean_"+grid] = ""
        frame.loc[after,"mean_"+grid] = ["M090-"+str(v) for v in new["rumen_"+grid]]
    frozen = pd.read_csv(original).query("pool=='nie090'").set_index("row")
    np.testing.assert_array_equal(frame.loc[before,"sequence_id"], frozen.loc[before,"sequence_id"])
    np.testing.assert_array_equal(frame.loc[before,"t010_k15_r1"], frozen.loc[before,"track_a_cluster"])
    panel = pd.read_csv(select, sep="\t")
    lookup = frame.set_index("sequence_id")
    np.testing.assert_array_equal(panel.group_id,lookup.loc[panel.sequence_id,"legacy"])
    np.testing.assert_array_equal(panel.alternate,lookup.loc[panel.sequence_id,"t010_k15_r1"])
    info = dict(sources=sources, t013_rows=len(panel), old=len(before), new=len(after),
                intersection=len(np.intersect1d(before,after)), union=len(np.union1d(before,after)))
    info["jaccard"] = info["intersection"]/info["union"]
    (dest/"overlap.json").write_text(json.dumps(info,indent=2))
    frame.to_csv(dest/"proteins.csv.gz",index=False)
    return idx, frame


def audit(s):
    idx, frame = partitions(s)
    tables, focus = [], []
    for name in frame.columns[3:]:
        sets = frame[frame[name]!=""].groupby(name).groups
        panel = rank_scores(pd.DataFrame([dict(cluster=k, **s.score(idx[v])) for k,v in sets.items()]))
        panel["partition"] = name
        panel["total"] = len(panel)
        for metric in METRICS:
            panel["rank_"+metric] = panel[metric].rank(method="min",ascending=False).astype(int)
        tables.append(panel)
        for candidate in CORE:
            rows = frame.legacy==candidate
            counts = frame.loc[rows,name].value_counts()
            hit = panel.cluster.map(counts).fillna(0)
            jac = hit/(panel.n+rows.sum()-hit)
            i = jac.idxmax()
            require(jac[i]>0, "unmatched "+candidate)
            focus.append(dict(legacy=candidate,intersection=int(hit[i]),legacy_n=rows.sum(),
                              jaccard=jac[i],**panel.loc[i].to_dict()))
    pd.concat(tables).to_csv(ROOT/"rumen/d_clusters.csv", index=False)
    pd.DataFrame(focus).to_csv(ROOT/"rumen/d_core.csv", index=False)
