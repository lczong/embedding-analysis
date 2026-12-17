"""Collect each system by space. Keep threshold and purity ambiguities visible."""
import numpy as np
import pandas as pd

from .prepare import ROOT, CASES, read_json, require
from .metrics import METRICS, evaluate
from .mixed import OLD, NEW, NT, states

TABLES = ROOT/"tables"


def route_audit(path):
    """Three criteria in the ticket overlap. Also score mutually exclusive decisions."""
    clusters = pd.read_csv(path/"b_clusters.csv",float_precision="round_trip")
    frame = pd.read_csv(path/"b_proteins.csv.gz",float_precision="round_trip",keep_default_na=False)
    reference = pd.read_csv(path/"reference.csv").pair_mean.dropna()
    k = frame.loc[frame.role==NEW,"family"].nunique()
    checks, tests = [], []
    for (route, grid), df in frame.groupby(["route","grid"]):
        args = dict(route=route,grid=grid)
        panel = clusters[(clusters.route==route)&(clusters.grid==grid)].copy()
        # Literal aggregate held-out share plus coverage of the dominant held-out family.
        panel["positive"] = (panel.held_share>=.7)&(panel.coverage>=.5)
        tests.append(evaluate(panel,k).assign(**args))
        for quantile in [.5,.75,.95]:
            cutoff = reference.quantile(quantile)
            passed = (panel.E_ext>1)&(-panel.I_pair<=cutoff)
            df = df.assign(cohesive=df.cluster.isin(panel.loc[passed,"cluster"]))
            stats = states(df)
            truth = [df.role==role for role in (OLD,NEW,NT)]
            predict = [~df.rejected,df.rejected,df.rejected & ~df.cohesive]
            hits = [truth[0]&predict[0]&(df.nn==df.family),
                    truth[1]&predict[1]&(df.vote==df.parent),truth[2]&predict[2]]
            # Each rejection emits a parent hypothesis even if flagged as low cohesion.
            f1 = [2*h.sum()/(t.sum()+p.sum()) for h,t,p in zip(hits,truth,predict)]
            checks.append(dict(**args,quantile_pair=quantile,pair_cutoff=cutoff,**stats,
                               criteria_acc=sum(h.sum() for h in hits)/len(df),
                               criteria_macro_f1=np.mean(f1)))
    return pd.DataFrame(checks), pd.concat(tests)


def collect():
    TABLES.mkdir(exist_ok=True)
    tables = {}
    for system,model in CASES:
        path = ROOT/system/model
        def add(key, f):
            tables.setdefault(key,[]).append(f.assign(system=system,model=model))
        add("anchors",pd.DataFrame([read_json(path/"anchor.json")]))
        sources = read_json(path/"sources.json")["probes"]
        add("probes",pd.DataFrame([dict(probe=k,**p) for k,p in sources.items()]))
        for key in ("a_eval","b_eval","b_routes","c_size","c_correlations","c_drift","c_noise"):
            add(key,pd.read_csv(path/(key+".csv")))
        audit, share = route_audit(path)
        add("b_thresholds",audit)
        add("b_eval_held_share",share)
        noise = pd.read_csv(path/"c_decay.csv.gz")
        losses = []
        for m in METRICS:
            trial = noise.groupby("fraction")["loss_"+m].quantile([.25,.5,.75]).unstack()
            trial.columns = ["q25","median","q75"]
            losses.append(trial.reset_index().assign(metric=m))
        add("c_score_loss",pd.concat(losses))
        a = pd.read_csv(path/"a_clusters.csv")
        add("a_gate",a.assign(gate=a.E_ext>1).groupby("kind").gate.agg(["size","sum","mean"]).reset_index())
        meta = pd.read_csv(path/"cache/queries.csv",float_precision="round_trip",keep_default_na=False)
        meta.to_csv(path/"queries.csv.gz",index=False)
        require(len(noise)==80*a.positive.sum(), "noise panel")
        require(len(pd.read_csv(path/"c_draws.csv.gz"))==80*pd.read_csv(
            path/"c_clusters.csv").n.ge(120).sum(),"draws")
    out = {name:pd.concat(frames,ignore_index=True) for name,frames in tables.items()}
    require(len(out["a_eval"])==6*len(METRICS) and len(out["b_eval"])==24*len(METRICS),"coverage")
    require(out["anchors"].max_error.max()<1e-12, "anchors")
    require(out["c_noise"].query("fraction==0").loss.abs().max()<1e-12, "baseline")
    require(len(out["probes"])==18 and len(out["b_thresholds"])==72, "coverage")
    require(len(pd.read_csv(ROOT/"rumen/d_core.csv"))==50,"rumen")
    for name,frame in out.items():
        frame.to_csv(TABLES/(name+".csv"),index=False)
    return out
