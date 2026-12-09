"""Classification metrics and bootstrap confidence intervals."""

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

from stutter.data import LABELS


def macro_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, labels=range(len(LABELS)), average="macro", zero_division=0)


def classification_metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labels = list(range(len(LABELS)))
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    return {
        "n": int(len(y_true)),
        "accuracy": float((y_true == y_pred).mean()),
        "macro_precision": float(p.mean()),
        "macro_recall": float(r.mean()),
        "macro_f1": float(f.mean()),
        "weighted_f1": float(
            f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
        ),
        "per_class": {
            LABELS[i]: {
                "precision": float(p[i]),
                "recall": float(r[i]),
                "f1": float(f[i]),
                "support": int(s[i]),
            }
            for i in labels
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def _resample_indices(rng, groups):
    """Cluster bootstrap: resample whole groups (episodes) with replacement.

    Clips from one episode share speaker and recording conditions, so they
    are not independent; resampling clips would understate the uncertainty.
    """
    if groups is None:
        return lambda n: rng.integers(0, n, n)
    groups = np.asarray(groups)
    uniq, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == g) for g in range(len(uniq))]

    def draw(_n):
        picked = rng.integers(0, len(uniq), len(uniq))
        return np.concatenate([members[g] for g in picked])

    return draw


def bootstrap_ci(y_true, y_pred, metric=macro_f1, groups=None, n_boot=1000, alpha=0.05, seed=0):
    """Percentile bootstrap CI for metric(y_true, y_pred)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    draw = _resample_indices(rng, groups)
    stats = []
    for _ in range(n_boot):
        idx = draw(len(y_true))
        stats.append(metric(y_true[idx], y_pred[idx]))
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def paired_bootstrap(y_true, pred_a, pred_b, metric=macro_f1, groups=None, n_boot=1000, seed=0):
    """Difference metric(a) - metric(b) on the same resamples.

    Returns (delta, ci_low, ci_high, p_a_not_better) where the last value is
    the share of resamples in which a does not beat b.
    """
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    rng = np.random.default_rng(seed)
    draw = _resample_indices(rng, groups)
    deltas = []
    for _ in range(n_boot):
        idx = draw(len(y_true))
        deltas.append(metric(y_true[idx], pred_a[idx]) - metric(y_true[idx], pred_b[idx]))
    deltas = np.asarray(deltas)
    lo, hi = np.quantile(deltas, [0.025, 0.975])
    delta = metric(y_true, pred_a) - metric(y_true, pred_b)
    return float(delta), float(lo), float(hi), float((deltas <= 0).mean())
