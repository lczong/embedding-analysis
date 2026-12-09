"""Label-free neighbourhood class consensus for held-out queries (T008 pilot).

For a query q with K reference neighbours (protein or family-centroid pool), h_c counts
the neighbours of candidate class c and NAE(q, c) = attainable_excess(h_c, K, M_c, N),
where M_c is the number of class-c references and N the pool size. The true class of
q is never used. Three rules are compared:

- majority: argmax_c h_c (ties: higher NAE, then lexical class); confidence p_max = h_max / K;
- B1: argmax_c NAE(q, c) (ties: higher count, then lexical); confidence NAE* = max_c NAE(q, c)
  and margin NAE_(1) - NAE_(2);
- B2: majority class with strength NAE(q, c_maj) and margin NAE(q, c_maj) - max_{c != c_maj} NAE(q, c).
"""
import numpy as np
import pandas as pd

from ..centroid.metrics import attainable_excess
from .validation import require

RULES = {"majority": "pred_majority", "b1": "pred_b1", "b2": "pred_majority"}
# (score column, rule whose correctness the score is meant to rank)
CONFIDENCES = [("p_max", "majority"), ("nae_star", "b1"), ("nae_b1_margin", "b1"),
               ("nae_majority", "b2"), ("nae_majority_margin", "b2")]
BIN_EDGES = [-np.inf, .3, .5, .7, .9, 1.]
BIN_LABELS = ["<0.3", "0.3-0.5", "0.5-0.7", "0.7-0.9", "0.9-<1.0", "=1.0"]


def class_counts(neighbor_classes, classes):
    """Per-query neighbour count of every candidate class; unknown labels are rejected."""
    neighbor_classes = np.asarray(neighbor_classes)
    classes = list(classes)
    known = np.isin(neighbor_classes, classes)
    require(known.all(), f"Neighbour classes outside the candidate set: {sorted(set(neighbor_classes[~known]))}")
    return np.stack([(neighbor_classes == c).sum(axis=1) for c in classes], axis=1).astype(np.int64)


def class_nae(counts, k, class_sizes, n_candidates):
    """NAE(q, c) for every query and candidate class; every value must be defined."""
    counts = np.asarray(counts, dtype=np.int64)
    sizes = np.broadcast_to(np.asarray(class_sizes, dtype=np.int64), counts.shape)
    require((counts.sum(axis=1) == k).all(), "Class counts must sum to the neighbourhood size")
    score, status = attainable_excess(counts, np.int64(k), sizes, np.int64(n_candidates))
    require((status == "ok").all(), f"Undefined class NAE: {sorted(set(status[status != 'ok']))}")
    return score


def _ranked(primary, secondary, classes):
    """Column order per row: primary desc, secondary desc, class name asc."""
    lexical = np.broadcast_to(np.argsort(np.argsort(np.asarray(classes))), primary.shape)
    return np.lexsort((lexical, -secondary, -primary), axis=-1)  # last key sorts first


def predict(counts, nae, classes, k):
    """Majority / B1 / B2 predictions and their confidence scores."""
    classes = np.asarray(list(classes))
    counts, nae = np.asarray(counts, float), np.asarray(nae, float)
    rows = np.arange(len(counts))
    maj = _ranked(counts, nae, classes)[:, 0]
    b1_order = _ranked(nae, counts, classes)
    b1, b1_second = b1_order[:, 0], b1_order[:, 1]
    others = nae.copy()
    others[rows, maj] = -np.inf
    return pd.DataFrame(dict(
        pred_majority=classes[maj], pred_b1=classes[b1],
        p_max=counts[rows, maj] / k,
        nae_star=nae[rows, b1], nae_b1_margin=nae[rows, b1] - nae[rows, b1_second],
        nae_majority=nae[rows, maj], nae_majority_margin=nae[rows, maj] - others.max(axis=1)))


def family_weights(families):
    families = pd.Series(np.asarray(families))
    return (1. / families.map(families.value_counts())).to_numpy()


def classification(true, pred, weights=None, labels=None):
    """Weighted accuracy, macro-F1 over the true classes present, per-class recall/precision."""
    true, pred = np.asarray(true), np.asarray(pred)
    weights = np.ones(len(true)) if weights is None else np.asarray(weights, float)
    labels = sorted(set(true)) if labels is None else list(labels)
    correct = true == pred
    per_class, f1s = [], []
    for c in labels:
        tp = weights[(true == c) & correct].sum()
        support, predicted = weights[true == c].sum(), weights[pred == c].sum()
        recall = tp / support if support else np.nan
        precision = tp / predicted if predicted else np.nan
        f1 = 2 * tp / (support + predicted) if support + predicted else np.nan
        per_class.append(dict(cls=c, support=support, predicted=predicted, recall=recall,
                              precision=precision, f1=f1))
        if support:
            f1s.append(f1)
    return dict(accuracy=weights[correct].sum() / weights.sum(), macro_f1=float(np.mean(f1s))), \
        pd.DataFrame(per_class)


def auroc(score, positive, weights=None):
    """Weighted probability that a positive outranks a negative (ties count half)."""
    score, positive = np.asarray(score, float), np.asarray(positive, bool)
    weights = np.ones(len(score)) if weights is None else np.asarray(weights, float)
    if positive.all() or not positive.any():
        return np.nan
    values = np.unique(score)
    index = np.searchsorted(values, score)
    pos = np.bincount(index, weights * positive, len(values))
    neg = np.bincount(index, weights * ~positive, len(values))
    below = np.concatenate([[0.], np.cumsum(neg)[:-1]])
    return float((pos * (below + neg / 2)).sum() / (pos.sum() * neg.sum()))


def score_bins(score):
    """Consensus bins: <0.3, 0.3-0.5, 0.5-0.7, 0.7-0.9, 0.9-<1.0, =1.0 (1.0 within 1e-12)."""
    score = np.asarray(score, float)
    require((score <= 1 + 1e-9).all(), "Consensus scores must not exceed 1")
    bins = np.digitize(score, BIN_EDGES[1:-1], right=False)
    bins = np.where(np.isclose(score, 1., atol=1e-12, rtol=0), len(BIN_LABELS) - 1, bins)
    return np.asarray(BIN_LABELS, dtype=object)[bins]
