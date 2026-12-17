"""Separate Leiden interpreter, T010 graph convention and canonical labels."""
import importlib.metadata
import json
from pathlib import Path
import sys

import igraph as ig
import leidenalg as la
import numpy as np
from scanpy.neighbors._connectivity import umap
from scipy.sparse import triu


def run(base):
    log = {p: importlib.metadata.version(p) for p in ("numpy","scanpy","umap-learn","leidenalg","igraph")}
    out = {}
    graphs = np.load(base/"cache/graphs.npz")
    for name in (key[:-5] for key in graphs.files if key.endswith("_rows")):
        rows = graphs[name+"_rows"]
        out[name+"_rows"] = rows
        for k, res in [(10,2), (15,1)]:
            if k == 15 and name not in ("full","isolated","rumen"):
                continue
            conn = umap(graphs[name+"_indices"][:, :k].copy(), graphs[name+"_distances"][:, :k].copy(),
                        n_obs=len(rows), n_neighbors=k)
            edges = triu(conn, k=1, format="coo")
            g = ig.Graph(n=len(rows), edges=np.column_stack((edges.row,edges.col)), directed=False)
            part = la.find_partition(g, la.RBConfigurationVertexPartition,
                                     weights=edges.data.astype(float).tolist(),
                                     resolution_parameter=float(res), n_iterations=-1, seed=42)
            lab = np.array(part.membership)
            order = np.argsort(-np.bincount(lab), kind="stable")
            key = f"{name}_k{k}_r{res}"
            out[key] = np.argsort(order)[lab]
            print(key, len(order), flush=True)
    (base/"leiden.json").write_text(json.dumps(log))
    np.savez_compressed(base/"labels.npz", **out)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
