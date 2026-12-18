"""Barycentric alignment with balanced single-class test controls."""
import numpy as np
import pandas as pd


def win_probability(multi, single):
    """P(multi > single) + 0.5 P(tie), without forming all pairs."""
    if not len(multi) or not len(single):
        raise ValueError('Empty BAS comparison group')
    ordered = np.sort(single)
    wins = np.searchsorted(ordered, multi, 'left') + np.searchsorted(ordered, multi, 'right')
    return wins.mean() / (2 * len(ordered))


def scores_with_controls(reference, labels, multi, groups, test, truth):
    """Use arithmetic train centroids, with equal weights for the two test classes."""
    if any(not label or '|' in label for label in np.unique(labels)):
        raise ValueError('Reference must have single-class labels')
    centers = {c: reference[labels == c].mean(axis=0).astype(float) for c in np.unique(labels)}
    scores = np.full(len(multi), np.nan)
    rows = []
    for group in np.unique(groups):
        classes = group.split('|')
        if len(set(classes)) < 2 or not set(classes) <= centers.keys():
            raise ValueError(f'Invalid multi group {group}')
        points = np.stack([centers[c] for c in classes])
        center = points.mean(axis=0)
        radius = np.linalg.norm(points-center, axis=1).mean()
        if not radius > 0:
            raise ValueError('Degenerate class centroids')

        def bas(x):
            return 1 - np.linalg.norm(x-center, axis=1) / radius

        take = groups == group
        scores[take] = bas(multi[take])
        if len(classes) == 2:
            a, b = [bas(test[truth == label]) for label in classes]
            win = np.mean([win_probability(scores[take], v) for v in (a, b)])
            rows.append(dict(group=group, n=take.sum(), n_single_a=len(a), n_single_b=len(b),
                             median_bas_single_a=np.median(a), median_bas_single_b=np.median(b),
                             median_bas=np.median(scores[take]), auc_multi_above_single=win))
    return scores, pd.DataFrame(rows)
