"""Parent-class NAE of individual held-out queries among known-family centroids.

The raw same-parent proportion (parent support) comes from the same neighbors and is
kept only as a supplementary table.
"""
import numpy as np
import pandas as pd

from ..centroid.metrics import attainable_excess
from .bootstrap import family_draws, sign_counts, summarize_family
from .data import COLUMNS
from .neighbors import centroid_neighbors
from .validation import require

TABLES = ["per_family", "summary", "paired_effects"]


def centroids(reference, metadata):
    groups = metadata.groupby("cazy_family", sort=True)
    centers = np.stack([reference[group.index].mean(axis=0, dtype=np.float64) for _, group in groups])
    info = groups.agg(cazy_class=("cazy_class", "first"), n_reference=("sequence_id", "size")).reset_index()
    return centers, info


def score_queries(held, reference_classes, order, sizes):
    """NAE and raw support for every M; candidates are all known families."""
    reference_classes = pd.Series(np.asarray(reference_classes))
    matches = reference_classes.to_numpy()[order] == held.cazy_class.to_numpy()[:, None]
    parents = held.cazy_class.map(reference_classes.value_counts()).fillna(0).astype(int).to_numpy()
    scores = held[COLUMNS].copy()
    for m in sizes:
        hits = matches[:, :m].sum(axis=1)
        scores[f"nae_M{m}"] = attainable_excess(hits, m, parents, len(reference_classes))[0]
        scores[f"support_M{m}"] = hits / m
    return scores


def calculate_model(model, train, held, reference, queries, sizes, output):
    centers, known = centroids(reference, train)
    counts = known.cazy_class.value_counts()
    require(max(sizes) < len(known), "Configured M must be below the known-family count")
    artifact = output / "artifacts" / model
    artifact.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(artifact / "centroids.npz", centers=centers)
    known.assign(centroid_norm=np.linalg.norm(centers, axis=1)).to_csv(artifact / "centroid_labels.csv", index=False)
    order, distances = centroid_neighbors(queries, centers, max(sizes))
    scores = score_queries(held, known.cazy_class, order, sizes)
    score_dir = output / "artifacts/scores" / model
    score_dir.mkdir(parents=True, exist_ok=True)
    scores.to_csv(score_dir / "centroid_nae.csv.gz", index=False)
    neighbors = pd.DataFrame(dict(
        sequence_id=np.repeat(held.sequence_id.to_numpy(), max(sizes)),
        rank=np.tile(np.arange(1, max(sizes)+1), len(held)),
        known_family=known.cazy_family.to_numpy()[order].ravel(),
        known_class=known.cazy_class.to_numpy()[order].ravel(), distance=distances.ravel()))
    neighbors.to_csv(score_dir / "centroid_neighbors.csv.gz", index=False)
    families = []
    for m in sizes:
        family = scores.groupby(["cazy_class", "cazy_family"]).agg(
            n=("sequence_id", "size"), nae=(f"nae_M{m}", "mean"), support=(f"support_M{m}", "mean")).reset_index()
        family = family.assign(model=model, M=m, N_c=family.cazy_class.map(counts), n_candidates=len(known))
        family['maximum_possible_support'] = np.minimum(1., family.N_c / m)
        families.append(family)
    return pd.concat(families, ignore_index=True)


def summarize(family, config, output):
    """Family-macro means and paired effects; both metrics share one set of family draws."""
    names = sorted(family.cazy_family.unique())
    models = list(config["models"])
    picks = family_draws(len(names), config["parent_bootstrap_replicates"], config["seed"])
    np.savez_compressed(output / "artifacts/parent_bootstrap_indices.npz", indices=picks,
                        families=np.array(names, dtype=str))
    (output / "tables/supplement").mkdir(parents=True, exist_ok=True)
    results = {}
    for metric, stem, other in [("nae", "centroid_nae", ["support", "maximum_possible_support"]),
                                ("support", "supplement/parent_support", ["nae"])]:
        summary, effects = [], []
        for m in config["parent_M"]:
            values = family[family.M.eq(m)].pivot(index="cazy_family", columns="model", values=metric).loc[names, models]
            require(not values.isna().any().any(), f"Incomplete paired {metric} results")
            for model in models:
                summary.append(dict(M=m, model=model, **summarize_family(values[model], picks)))
            for j, model in enumerate(models):
                for baseline in models[:j]:
                    delta = values[model] - values[baseline]
                    effects.append(dict(M=m, model=model, baseline=baseline,
                                        **summarize_family(delta, picks), **sign_counts(delta)))
        results[metric] = [family.drop(columns=other), pd.DataFrame(summary), pd.DataFrame(effects)]
        for name, table in zip(TABLES, results[metric]):
            table.to_csv(output / f"tables/{stem}_{name}.csv", index=False)
    return results["nae"][1:]
