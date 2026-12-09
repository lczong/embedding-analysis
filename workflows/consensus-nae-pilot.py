#!/usr/bin/env python3
"""T008 pilot: blind label-free class consensus on the Fig. 6 held-out families.

Reads only saved held-out artifacts (family-centroid neighbour lists up to M=50, protein
kNN IDs up to k=50, per-protein NIE) and writes tables to
<outputs>/<system>/_versions/pilot_t008_consensus_nae/. The formal held-out directory is
read, never written. The true parent class is used only for scoring and for the
consistency check against the stored true-class NAE.

Usage:
  python workflows/consensus-nae-pilot.py --config configs/cazy_held_out.json \
      --outputs /path/to/embedding-analysis/outputs [--nae-results /path/to/NAE/results]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from embedding_analysis.experiments.held_out import consensus as cs  # noqa: E402
from embedding_analysis.experiments.held_out.bootstrap import family_draws, interval  # noqa: E402
from embedding_analysis.experiments.held_out.data import read_metadata  # noqa: E402
from embedding_analysis.experiments.held_out.validation import require  # noqa: E402

VERSION = "pilot_t008_consensus_nae"
POOLS = [("centroid", 10), ("centroid", 5), ("centroid", 15), ("protein", 50)]
SPACES = {"esm2": "esm2", "direct_nca": "esm2__l2-frozen-nca",
          "l1_conditioned_nca": "esm2__l1-ft-ce__l2-frozen-nca"}
ISOLATION_U = .95
KEYS = ["system", "model", "pool", "K"]


def load_model(source, model, train_classes):
    """Held-out queries with centroid neighbour classes, protein neighbour classes and U_10."""
    scores = source / "artifacts/scores" / model
    held = pd.read_csv(scores / "centroid_nae.csv.gz").sort_values("sequence_id").reset_index(drop=True)
    cen = pd.read_csv(scores / "centroid_neighbors.csv.gz").sort_values(["sequence_id", "rank"])
    width = int(cen["rank"].max())
    cen_classes = cen.known_class.to_numpy().reshape(-1, width)
    require((cen.sequence_id.to_numpy().reshape(-1, width)[:, 0] == held.sequence_id).all(),
            "Centroid neighbour IDs do not align")
    require((cen["rank"].to_numpy().reshape(-1, width) == np.arange(1, width + 1)).all(), "Bad ranks")
    labels = pd.read_csv(source / "artifacts" / model / "centroid_labels.csv")
    knn = pd.read_csv(scores / "knn_held_out.csv.gz").set_index("sequence_id").loc[held.sequence_id]
    ids = knn[[f"neighbor_{i}" for i in range(1, 51)]].to_numpy()
    prot_classes = train_classes.reindex(ids.ravel()).to_numpy().reshape(ids.shape)
    require(not pd.isna(prot_classes).any(), "Protein neighbours missing from train metadata")
    nie = pd.read_csv(source / "tables/nie_per_protein.csv.gz")
    nie = nie[nie.model.eq(model) & nie.role.eq("held_out") & nie.k.eq(10)].set_index("sequence_id")
    require(nie.index.is_unique and set(nie.index) == set(held.sequence_id), "NIE rows do not align")
    held["U"] = nie.loc[held.sequence_id, "U"].to_numpy()
    held["isolated"] = held.U > ISOLATION_U
    require((held.isolated == nie.loc[held.sequence_id, "rejected"].to_numpy()).all(),
            "U > 0.95 disagrees with stored R95 rejection")
    return held, cen_classes, labels.cazy_class.value_counts(), prot_classes


def score_pool(held, neighbor_classes, sizes, n_candidates, k, classes):
    counts = cs.class_counts(neighbor_classes[:, :k], classes)
    nae = cs.class_nae(counts, k, sizes.reindex(classes).fillna(0).astype(int).to_numpy(), n_candidates)
    out = pd.concat([held[["sequence_id", "cazy_class", "cazy_family", "U", "isolated"]],
                     cs.predict(counts, nae, classes, k)], axis=1)
    true_index = pd.Index(classes).get_indexer(held.cazy_class)
    require((true_index >= 0).all(), "True class outside candidate set")
    out["true_class_nae"] = nae[np.arange(len(held)), true_index]
    for j, c in enumerate(classes):
        out[f"n_{c}"], out[f"nae_{c}"] = counts[:, j], nae[:, j]
    for rule, column in cs.RULES.items():
        out[f"correct_{rule}"] = out[column] == out.cazy_class
    return out


def subsets(frame):
    yield "all", frame
    yield "isolated_U>0.95", frame[frame.isolated]
    yield "accepted_U<=0.95", frame[~frame.isolated]


def family_accuracy(frame, rule):
    return frame.groupby("cazy_family")[f"correct_{rule}"].mean()


def summarize(pred, classes, replicates, seed):
    tables = {name: [] for name in ["accuracy", "paired_rules", "per_class", "disagreement",
                                    "confidence_auroc", "calibration", "high_confidence_errors"]}
    for key, group in pred.groupby(KEYS, sort=False):
        base = dict(zip(KEYS, key))
        for subset, frame in subsets(group):
            if frame.empty:
                continue
            tag = dict(base, subset=subset)
            weights = {"protein": None, "family": cs.family_weights(frame.cazy_family)}
            fam = {r: family_accuracy(frame, r) for r in cs.RULES}
            draws = family_draws(len(fam["majority"]), replicates, seed)
            for rule, column in cs.RULES.items():
                row = dict(tag, rule=rule, n_proteins=len(frame), n_families=len(fam[rule]))
                for weighting, w in weights.items():
                    summary, per_class = cs.classification(frame.cazy_class, frame[column], w)
                    row[f"accuracy_{weighting}"] = summary["accuracy"]
                    row[f"macro_f1_{weighting}"] = summary["macro_f1"]
                    _, per_class = cs.classification(frame.cazy_class, frame[column], w, labels=classes)
                    tables["per_class"].append(per_class.assign(**tag, rule=rule, weighting=weighting))
                row["accuracy_family_ci_lo"], row["accuracy_family_ci_hi"] = interval(
                    fam[rule].to_numpy()[draws].mean(axis=1))
                tables["accuracy"].append(row)
            delta = (fam["b1"] - fam["majority"]).to_numpy()
            lo, hi = interval(delta[draws].mean(axis=1))
            tables["paired_rules"].append(dict(tag, comparison="b1_minus_majority", n_families=len(delta),
                                               mean=delta.mean(), ci_lo=lo, ci_hi=hi,
                                               n_b1_better=int((delta > 1e-12).sum()),
                                               n_b1_worse=int((delta < -1e-12).sum())))
            split = frame.pred_b1 != frame.pred_majority
            d = frame[split]
            tables["disagreement"].append(dict(
                tag, true_class="ALL", n=len(frame), n_disagree=int(split.sum()), frac_disagree=split.mean(),
                b1_correct=int(d.correct_b1.sum()), majority_correct=int(d.correct_majority.sum()),
                neither=int((~d.correct_b1 & ~d.correct_majority).sum()),
                b1_classes=";".join(f"{c}:{n}" for c, n in d.pred_b1.value_counts().items()),
                families=";".join(f"{c}:{n}" for c, n in d.cazy_family.value_counts().items())))
            for c, dc in d.groupby("cazy_class"):
                tables["disagreement"].append(dict(
                    tag, true_class=c, n=int((frame.cazy_class == c).sum()), n_disagree=len(dc),
                    frac_disagree=len(dc) / (frame.cazy_class == c).sum(), b1_correct=int(dc.correct_b1.sum()),
                    majority_correct=int(dc.correct_majority.sum()),
                    neither=int((~dc.correct_b1 & ~dc.correct_majority).sum()),
                    b1_classes=";".join(f"{x}:{n}" for x, n in dc.pred_b1.value_counts().items()),
                    families=";".join(f"{x}:{n}" for x, n in dc.cazy_family.value_counts().items())))
            for score, rule in cs.CONFIDENCES:
                correct = frame[f"correct_{rule}"].to_numpy()
                for weighting, w in weights.items():
                    tables["confidence_auroc"].append(dict(
                        tag, score=score, rule=rule, weighting=weighting, n_correct=int(correct.sum()),
                        n_wrong=int((~correct).sum()), auroc=cs.auroc(frame[score], correct, w)))
            for score, rule in [("p_max", "majority"), ("nae_star", "b1"), ("nae_majority", "b2")]:
                bins = cs.score_bins(frame[score])
                correct = frame[f"correct_{rule}"]
                errors_total = int((~correct).sum())
                for label in cs.BIN_LABELS:
                    m = bins == label
                    wrong = frame[m & ~correct]
                    tables["calibration"].append(dict(
                        tag, score=score, rule=rule, bin=label, n=int(m.sum()), frac=m.mean(),
                        accuracy=correct[m].mean() if m.any() else np.nan, n_wrong=len(wrong),
                        family_frac=frame[m].cazy_family.nunique() / frame.cazy_family.nunique(),
                        error_families=";".join(f"{f}:{n}" for f, n in wrong.cazy_family.value_counts().items())))
                high = np.isin(bins, ["0.9-<1.0", "=1.0"])
                wrong = frame[high & ~correct]
                for f, n in wrong.cazy_family.value_counts().items():
                    pred_col = cs.RULES[rule]
                    tables["high_confidence_errors"].append(dict(
                        tag, score=score, rule=rule, cazy_family=f, true_class=wrong[wrong.cazy_family == f].cazy_class.iloc[0],
                        n_wrong_high=int(n), n_family=int((frame.cazy_family == f).sum()),
                        share_of_high_errors=n / len(wrong), share_of_all_errors=n / errors_total,
                        predicted=";".join(f"{x}:{k}" for x, k in wrong[wrong.cazy_family == f][pred_col].value_counts().items())))
    return {name: pd.DataFrame(rows) if name != "per_class" else pd.concat(rows, ignore_index=True)
            for name, rows in tables.items()}


def per_family(pred):
    agg = pred.groupby(KEYS + ["cazy_class", "cazy_family"], sort=False).agg(
        n=("sequence_id", "size"), isolated=("isolated", "mean"),
        acc_majority=("correct_majority", "mean"), acc_b1=("correct_b1", "mean"),
        p_max=("p_max", "mean"), nae_star=("nae_star", "mean"), nae_majority=("nae_majority", "mean"),
        true_class_nae=("true_class_nae", "mean"))
    modes = pred.groupby(KEYS + ["cazy_family"], sort=False).agg(
        top_majority=("pred_majority", lambda s: ";".join(f"{c}:{n}" for c, n in s.value_counts().head(3).items())),
        top_b1=("pred_b1", lambda s: ";".join(f"{c}:{n}" for c, n in s.value_counts().head(3).items())))
    return agg.reset_index().merge(modes.reset_index(), on=KEYS + ["cazy_family"])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--outputs", required=True, help="embedding-analysis outputs/ directory (read and written)")
    parser.add_argument("--nae-results", help="NAE results/ root for the protein k=50 true-class cross-check")
    parser.add_argument("--replicates", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    config = json.loads((ROOT / args.config).read_text())
    system, classes = config["system"], list(config["classes"])
    source = Path(args.outputs) / system / "held-out"
    target = Path(args.outputs) / system / "_versions" / VERSION
    (target / "tables").mkdir(parents=True, exist_ok=True)
    meta = config["metadata"]
    columns = [meta["id_column"], meta["class_column"], meta["family_column"]]
    train = read_metadata(ROOT / meta["files"]["train"], columns)
    train_classes = train.set_index("sequence_id").cazy_class
    require(set(train_classes) <= set(classes), "Train classes outside the configured class list")
    checks, frames = [], []
    for model in config["experiments"]["held_out"]["models"]:
        held, cen_classes, cen_sizes, prot_classes = load_model(source, model, train_classes)
        for pool, k in POOLS:
            if pool == "centroid":
                out = score_pool(held, cen_classes, cen_sizes, int(cen_sizes.sum()), k, classes)
                diff = np.abs(out.true_class_nae - held[f"nae_M{k}"]).max()
                checks.append(dict(model=model, pool=pool, K=k, reference="centroid_nae.csv.gz", max_abs_diff=diff))
                require(diff < 1e-12, f"{model} M={k}: true-class NAE differs from stored ({diff})")
            else:
                sizes = train_classes.value_counts()
                out = score_pool(held, prot_classes, sizes, len(train_classes), k, classes)
                if args.nae_results:
                    ref = pd.read_csv(Path(args.nae_results) / system / "held_out_vs_train/per_query.csv.gz")
                    ref = ref[ref.space.eq(SPACES[model]) & ref.k.eq(k)].set_index("sequence_id")
                    diff = np.abs(out.true_class_nae.to_numpy() - ref.loc[out.sequence_id, "nae"].to_numpy())
                    checks.append(dict(model=model, pool=pool, K=k, reference="NAE per_query.csv.gz",
                                       max_abs_diff=diff.max(), n_mismatch_1e9=int((diff > 1e-9).sum())))
            frames.append(out.assign(system=system, model=model, pool=pool, K=k))
            print(f"{system} {model} {pool} K={k}: majority {out.correct_majority.mean():.3f} "
                  f"B1 {out.correct_b1.mean():.3f}", flush=True)
    pred = pd.concat(frames, ignore_index=True)
    pred = pred[KEYS + [c for c in pred.columns if c not in KEYS]]
    pred.to_csv(target / "tables/per_protein.csv.gz", index=False)
    pd.DataFrame(checks).to_csv(target / "tables/consistency_checks.csv", index=False)
    per_family(pred).to_csv(target / "tables/per_family.csv", index=False)
    for name, table in summarize(pred, classes, args.replicates, args.seed).items():
        table.to_csv(target / f"tables/{name}.csv", index=False)
    (target / "manifest.json").write_text(json.dumps(dict(
        task="T008", version=VERSION, system=system, config=args.config, source=str(source),
        pools=POOLS, isolation_U=ISOLATION_U, replicates=args.replicates, seed=args.seed,
        classes=classes, n_held_out=int(len(pred) / len(POOLS) / len(config["experiments"]["held_out"]["models"]))),
        indent=1))
    print(pd.DataFrame(checks).to_string())


if __name__ == "__main__":
    main()
