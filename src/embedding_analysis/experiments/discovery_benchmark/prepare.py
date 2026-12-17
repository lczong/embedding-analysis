"""Freeze T015 splits and calibration. Cache pointwise quantities shared across arenas."""
import json
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

from .inputs import System, PROBE_COUNTS, ROLES, digest, read_probe, require
from ..held_out.nie import midrank

BASE = Path(__file__).resolve().parents[5]
OUTPUTS = BASE / "embedding-analysis/outputs"
ROOT = OUTPUTS / "_versions/pilot_t017_discovery_metrics_benchmark"
RUMEN = BASE / "rumen-discovery"
MODELS = ["l1_conditioned_nca", "direct_nca", "esm2"]
CASES = [(s, m) for m in MODELS for s in PROBE_COUNTS]


def read_json(path):
    return json.loads(path.read_text())


def anchors(path, model, cal, frame):
    tau = np.quantile(cal, .95, method="higher")
    held = frame[frame.role == "held_out"]
    stats = held.assign(nie=2*midrank(cal, held.ext)-1, r95=held.ext > tau)
    avg = stats.groupby("family")[["nie", "r95"]].mean().mean()
    summary = pd.read_csv(path/"tables/nie_summary.csv").set_index("model").loc[model]
    op = pd.read_csv(path/"tables/rejection_operating_points.csv").set_index("model").loc[model]
    errors = np.abs([tau-op.threshold, avg.nie-summary.nie_mean, avg.r95-summary.rejection95])
    require(errors.max() < 1e-12, f"T015 mismatch {errors}")
    return dict(tau=tau, nie=avg.nie, r95=avg.r95, max_error=errors.max())


def search(ref, q, k=10):
    index = faiss.IndexFlatL2(ref.shape[1])
    index.add(ref)
    d, i = index.search(q, k)
    require((i >= 0).all(), "short kNN")
    return np.sqrt(np.maximum(d, 0)), i


def cross_family(x, family):
    """FAISS search with each contiguous family left out, without copying the query pool."""
    result = np.full(len(x), np.nan)
    for j, f in enumerate(np.unique(family)):
        rows = np.flatnonzero(family == f)
        if len(rows) < 15:
            continue
        idx = faiss.IndexFlatL2(x.shape[1])
        for part in (x[:rows[0]], x[rows[-1]+1:]):
            if len(part):
                idx.add(part)
        d, i = idx.search(x[rows], 10)
        require((i >= 0).all(), "empty masked index")
        result[rows] = np.sqrt(np.maximum(d, 0)).mean(1, dtype=float)
        del idx
        if j % 40 == 0:
            print("masked", j)
    return result


def nearest_mean(x, q, family, exclude=None, block=384):
    """C3 exact all-member means. Family-sorted reference, float64 distance blocks."""
    ref = x.astype(float)
    norm = np.einsum("ij,ij->i", ref, ref)
    names, starts, counts = np.unique(family, return_index=True, return_counts=True)
    require(np.array_equal(np.repeat(names, counts), family), "sort families first")
    result = np.empty(len(q))
    for start in range(0, len(q), block):
        z = q[start:start+block].astype(float)
        d = z @ ref.T
        d *= -2
        d += norm
        d += np.einsum("ij,ij->i", z, z)[:, None]
        np.sqrt(np.maximum(d, 0, out=d), out=d)
        means = np.add.reduceat(d, starts, axis=1) / counts
        if exclude is not None:
            means[exclude[start:start+block, None] == names] = np.inf
        result[start:start+block] = means.min(1)
        del d
        if start % (40*block) == 0:
            print("C3", start, len(q))
    return result


def prepare(system, model):
    dest = ROOT/system/model/"cache"
    dest.mkdir(exist_ok=True, parents=True)
    src = System(f"configs/{system}_held_out.json", OUTPUTS, ".")
    pilot = OUTPUTS/system/"_versions/pilot_t009a_nie_distance_cal"
    replay = OUTPUTS/system/"_versions/t015_mean_sk_nie"
    verified = read_json(replay/"artifacts/audit/validation.json")["knn"]
    arrays, records = src.embeddings(model)
    x = arrays["train"]
    train = src.metadata["train"].rename(columns={"cazy_family":"family","cazy_class":"parent"})
    order = np.argsort(train.family.to_numpy(), kind="stable")
    train.iloc[order].to_csv(dest/"train.csv", index=False)
    frames, blocks, hashes = [], [], {}
    for role in ROLES:
        path = pilot/f"distance_ablation/artifacts/knn/{model}/full_{role}.npz"
        hashes[role] = digest(path)
        require(hashes[role] == verified[f"artifacts/scores/{model}/knn_{role}.csv.gz"], role)
        with np.load(path) as knn:
            np.testing.assert_array_equal(knn["ids"], src.roles[role].sequence_id)
            ext = knn["distances"][:, :10].mean(1, dtype=float)
            if role == "calibration":
                cal = ext
                continue
            top = train.family.to_numpy()[knn["indices"][:, 0]]
        split, rows = src.query_rows(role)
        blocks.append(arrays[split][rows])
        f = src.roles[role]
        frames.append(pd.DataFrame(dict(sequence_id=f.sequence_id, family=f.cazy_family,
                                        parent=f.cazy_class, role=role, ext=ext, nn=top)))
    anchor = anchors(replay, model, cal, pd.concat(frames))
    print(system, model, anchor)
    (dest.parent/"anchor.json").write_text(json.dumps(anchor))
    probes = read_json(pilot/"manifest.json")["boundary_probes"][model]["probes"]
    for name, count in PROBE_COUNTS[system].items():
        p = probes[name]
        if system == "peptidase" and name == "non_target":
            require("probes/non-peptidase-test_protein." in p["path"], "wrong export")
        require(digest(p["path"]) == p["sha256"], name)
        ids, values, err = read_probe(p["path"], x.shape[1])
        require(len(ids) == count, name)
        print(name, count, err)
        blocks.append(values)
        frames.append(pd.DataFrame(dict(sequence_id=ids, role=name)))
    other = {}
    if (system, model) == CASES[0]:
        folder = RUMEN/"filtering/outputs"
        ids = folder/"rumen-90_caalm_no_pfam_no_dbcan_mmseqs50_representative_ids.tsv"
        data = folder/"caalm_no_pfam_no_dbcan_mmseqs50_leiden/representative_embeddings.npy"
        other = {str(p):digest(p) for p in [ids,data]}
        z = np.load(data).astype(np.float32)
        z /= np.linalg.norm(z, axis=1, keepdims=True)
        seq = pd.read_csv(ids, sep="\t")["Gene ID"]
        require(len(seq) == len(z) == seq.nunique() == 51906, "rumen")
        blocks.append(z)
        frames.append(pd.DataFrame(dict(sequence_id=seq, role="rumen")))
    (dest.parent/"sources.json").write_text(json.dumps(dict(caches=records, probes=probes,
        knn_hashes=hashes, rumen=other, anchor=anchor, faiss=faiss.__version__), indent=2))
    q = np.ascontiguousarray(np.vstack(blocks))
    meta = pd.concat(frames, ignore_index=True)
    unknown = meta.ext.isna().to_numpy()
    print("search", q.shape)
    d, i = search(x, q[unknown])
    meta.loc[unknown, "ext"] = d.mean(1, dtype=float)
    meta.loc[unknown, "nn"] = train.family.to_numpy()[i[:,0]]
    meta["u"] = midrank(cal, meta.ext)
    x = x[order]
    np.save(dest/"cal.npy", cal)
    np.save(dest/"x.npy", x)
    np.save(dest/"q.npy", q)
    meta.to_csv(dest/"queries.csv", index=False)
    family = train.family.to_numpy()[order]
    np.save(dest/"b.npy", nearest_mean(x, q, family))
    np.save(dest/"ext_train.npy", cross_family(x, family))
    np.save(dest/"b_train.npy", nearest_mean(x, x, family, family))
    print("prepared", system, model)
