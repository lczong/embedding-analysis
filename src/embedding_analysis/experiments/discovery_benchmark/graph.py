"""Construct exact scanpy-format graphs. Mixing precedes all unsupervised decisions."""
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from .prepare import BASE, ROOT, read_json, search


def others(x, k):
    d, i = search(x, x, k+1)
    own = i == np.arange(len(i))[:, None]
    keep = ~own
    keep[~own.any(1), -1] = False
    return d[keep].reshape(-1, k), i[keep].reshape(-1, k)


def graphs(system, model):
    base = ROOT/system/model
    meta = pd.read_csv(base/"cache/queries.csv", float_precision="round_trip")
    q = np.load(base/"cache/q.npy", mmap_mode="r")
    tau = read_json(base/"anchor.json")["tau"]
    groups = {s: np.flatnonzero(meta.role == s) for s in ("non_target","disprot","shuffled")}
    mix = np.flatnonzero(meta.role.isin(["known_evaluation","held_out","non_target"]))
    mix = np.random.default_rng(42).permutation(mix)
    groups["full"] = mix
    groups["isolated"] = mix[meta.ext.to_numpy()[mix] > tau]
    bundle = {}
    for name, rows in groups.items():
        print(name, len(rows))
        d, i = others(q[rows], 15)
        bundle[name+"_rows"] = rows
        bundle[name+"_indices"] = np.column_stack([np.arange(len(rows)), i[:, :14]])
        bundle[name+"_distances"] = np.column_stack([np.zeros(len(rows), np.float32), d[:, :14]])
    np.savez(base/"cache/graphs.npz", **bundle)
    subprocess.run([BASE.parent/"envs/leiden/bin/python", Path(__file__).with_name("leiden.py"), base], check=True)


def rumen_graph():
    source = ROOT/"cazy/l1_conditioned_nca/cache"
    meta = pd.read_csv(source/"queries.csv", float_precision="round_trip")
    q = np.load(source/"q.npy", mmap_mode="r")[meta.role == "rumen"]
    rows = np.flatnonzero(meta.loc[meta.role == "rumen", "u"].to_numpy() > .95)
    d, i = others(q[rows], 15)
    base = ROOT/"rumen"
    (base/"cache").mkdir(exist_ok=True, parents=True)
    np.savez(base/"cache/graphs.npz", rumen_rows=rows,
             rumen_indices=np.column_stack([np.arange(len(rows)), i[:, :14]]),
             rumen_distances=np.column_stack([np.zeros(len(rows), np.float32), d[:, :14]]))
    subprocess.run([BASE.parent/"envs/leiden/bin/python", Path(__file__).with_name("leiden.py"), base], check=True)
