"""Support from individual held-out queries against known-family centroids."""
import numpy as np
import pandas as pd

from .bootstrap import family_draws, sign_counts, summarize_family
from .data import COLUMNS
from .neighbors import centroid_neighbors
from .validation import require


def centroids(reference, metadata):
    groups = metadata.groupby("cazy_family", sort=True)
    centers = np.stack([reference[group.index].mean(axis=0, dtype=np.float64) for _, group in groups])
    info = groups.agg(cazy_class=("cazy_class", "first"), n_reference=("sequence_id", "size")).reset_index()
    return centers, info


def score_support(held, reference_classes, order, sizes):
    matches = np.asarray(reference_classes)[order] == held.cazy_class.to_numpy()[:, None]
    scores = held[COLUMNS].copy()
    for m in sizes:
        scores[f"support_M{m}"] = matches[:, :m].mean(axis=1)
    return scores


def calculate_model(model, train, held, reference, queries, sizes, output):
    centers, known = centroids(reference, train)
    counts = known.cazy_class.value_counts()
    require(max(sizes) <= len(known), "Configured M exceeds total known-family count")
    artifact = output / "artifacts" / model
    artifact.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(artifact / "centroids.npz", centers=centers)
    known.assign(centroid_norm=np.linalg.norm(centers, axis=1)).to_csv(artifact / "centroid_labels.csv", index=False)
    order, distances = centroid_neighbors(queries, centers, max(sizes))
    scores = score_support(held, known.cazy_class, order, sizes)
    score_dir = output / "artifacts/scores" / model
    score_dir.mkdir(parents=True, exist_ok=True)
    scores.to_csv(score_dir / "parent_support.csv.gz", index=False)
    neighbors = pd.DataFrame(dict(
        sequence_id=np.repeat(held.sequence_id.to_numpy(), max(sizes)),
        rank=np.tile(np.arange(1, max(sizes)+1), len(held)),
        known_family=known.cazy_family.to_numpy()[order].ravel(),
        known_class=known.cazy_class.to_numpy()[order].ravel(), distance=distances.ravel()))
    neighbors.to_csv(score_dir / "centroid_neighbors.csv.gz", index=False)
    families = []
    for m in sizes:
        family = scores.groupby(["cazy_class", "cazy_family"]).agg(
            n=("sequence_id", "size"), support=(f"support_M{m}", "mean")).reset_index()
        family = family.assign(model=model, M=m, N_c=family.cazy_class.map(counts))
        family['maximum_possible_support'] = np.minimum(1., family.N_c / m)
        families.append(family)
    return pd.concat(families, ignore_index=True)


def summarize(family, config, output):
    names = sorted(family.cazy_family.unique())
    models = list(config["models"])
    picks = family_draws(len(names), config["parent_bootstrap_replicates"], config["seed"])
    np.savez_compressed(output / "artifacts/parent_bootstrap_indices.npz", indices=picks,
                        families=np.array(names, dtype=str))
    summary, effects = [], []
    for m in config["parent_M"]:
        values = family[family.M.eq(m)].pivot(index="cazy_family", columns="model", values="support").loc[names, models]
        require(not values.isna().any().any(), "Incomplete paired support results")
        for model in models:
            summary.append(dict(M=m, model=model, **summarize_family(values[model], picks)))
        for j, model in enumerate(models):
            for baseline in models[:j]:
                delta = values[model] - values[baseline]
                effects.append(dict(M=m, model=model, baseline=baseline,
                                    **summarize_family(delta, picks), **sign_counts(delta)))
    summary, effects = pd.DataFrame(summary), pd.DataFrame(effects)
    family.to_csv(output / "tables/parent_per_family.csv", index=False)
    summary.to_csv(output / "tables/parent_summary.csv", index=False)
    effects.to_csv(output / "tables/parent_paired_effects.csv", index=False)
    return summary, effects
