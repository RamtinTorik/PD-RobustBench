"""Evaluation metrics and statistical inference.

Point estimates follow the previous version; what is new (Reviewer 2) is the
inference layer:

* ``cluster_bootstrap`` resamples **subjects**, not images.  HandPD contributes
  four drawings per subject and PDRAW several per subject, so images are not
  independent; resampling images would produce confidence intervals that are
  too narrow.
* ``paired_cluster_bootstrap`` compares two models on the *same* resampled
  subjects, which is the correct paired test for a benchmark in which every
  model sees the same images.
* ``holm`` corrects the resulting p-values for the 6 pairwise comparisons per
  dataset (4 models).
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score,
                             roc_auc_score)

THRESHOLD = 0.5


def compute_metrics(y_true, y_prob, threshold: float = THRESHOLD) -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    out = {
        "n": int(len(y_true)),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "sensitivity": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    try:
        out["auc"] = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        out["auc"] = float("nan")
    try:
        out["ap"] = float(average_precision_score(y_true, y_prob))
    except ValueError:
        out["ap"] = float("nan")
    return out


def metrics_from_pred(y_true, y_prob, y_pred) -> dict:
    """Metrics when the decision per image is already available.

    Needed for the pooled out-of-fold evaluation of PDRAW, where every image is
    classified with the threshold of the fold model that produced it.
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    y_pred = np.asarray(y_pred).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    out = {
        "n": int(len(y_true)),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "sensitivity": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    try:
        out["auc"] = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        out["auc"] = float("nan")
    try:
        out["ap"] = float(average_precision_score(y_true, y_prob))
    except ValueError:
        out["ap"] = float("nan")
    return out


def metric_fns(threshold: float):
    """Metric callables used inside the bootstrap (y, p) -> float."""
    def bacc(y, p):
        return balanced_accuracy_score(y, (p >= threshold).astype(int))

    def f1(y, p):
        return f1_score(y, (p >= threshold).astype(int), zero_division=0)

    def acc(y, p):
        return accuracy_score(y, (p >= threshold).astype(int))

    def auc(y, p):
        try:
            return roc_auc_score(y, p)
        except ValueError:
            return np.nan

    return {"balanced_accuracy": bacc, "f1": f1, "accuracy": acc, "auc": auc}


def _cluster_indices(groups: np.ndarray, rng: np.random.Generator):
    """Yield index arrays obtained by resampling whole clusters."""
    uniq = np.unique(groups)
    for _ in range(1):
        pass
    return uniq


def cluster_bootstrap(y, p, groups, threshold=THRESHOLD, n_boot=2000, seed=42,
                      metrics=None):
    """95% percentile CIs from a subject-level (cluster) bootstrap.

    Returns {metric: (point, lo, hi)}.
    """
    y = np.asarray(y).astype(int)
    p = np.asarray(p).astype(float)
    groups = np.asarray(groups)
    fns = metrics or metric_fns(threshold)
    point = {k: float(fn(y, p)) for k, fn in fns.items()}

    uniq = np.unique(groups)
    idx_by_group = {g: np.nonzero(groups == g)[0] for g in uniq}
    rng = np.random.default_rng(seed)
    draws = {k: [] for k in fns}
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by_group[g] for g in pick])
        yb, pb = y[idx], p[idx]
        for k, fn in fns.items():
            draws[k].append(fn(yb, pb))
    out = {}
    for k in fns:
        vals = np.asarray(draws[k], dtype=float)
        out[k] = (point[k], float(np.nanpercentile(vals, 2.5)),
                  float(np.nanpercentile(vals, 97.5)))
    return out


def paired_cluster_bootstrap(y, p_a, p_b, groups, threshold=THRESHOLD,
                             metric="balanced_accuracy", n_boot=2000, seed=42):
    """Paired subject-level bootstrap test of model A vs model B.

    Returns (delta_point, lo, hi, p_two_sided) for metric(A) - metric(B).
    """
    fns = metric_fns(threshold)
    fn = fns[metric]
    y = np.asarray(y).astype(int)
    p_a, p_b = np.asarray(p_a, float), np.asarray(p_b, float)
    groups = np.asarray(groups)
    delta = float(fn(y, p_a) - fn(y, p_b))

    uniq = np.unique(groups)
    idx_by_group = {g: np.nonzero(groups == g)[0] for g in uniq}
    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by_group[g] for g in pick])
        deltas[i] = fn(y[idx], p_a[idx]) - fn(y[idx], p_b[idx])
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    # two-sided bootstrap p-value: how often the sign flips
    p_val = 2.0 * min((deltas <= 0).mean(), (deltas >= 0).mean())
    return delta, float(lo), float(hi), float(min(1.0, p_val))


def holm(pvals):
    """Holm-Bonferroni step-down correction."""
    pvals = np.asarray(pvals, float)
    order = np.argsort(pvals)
    m = len(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        val = (m - rank) * pvals[i]
        running = max(running, val)
        adj[i] = min(1.0, running)
    return adj


def best_threshold(y_true, y_prob) -> float:
    """Threshold maximising balanced accuracy on the (grouped) validation set."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    best_t, best_ba = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 19):
        y_pred = (y_prob >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        ba = 0.5 * (tp / max(tp + fn, 1) + tn / max(tn + fp, 1))
        if ba > best_ba:
            best_ba, best_t = ba, float(t)
    return best_t


def format_metrics(m: dict) -> str:
    return (f"acc={m['accuracy']:.3f} bacc={m['balanced_accuracy']:.3f} "
            f"sens={m['sensitivity']:.3f} spec={m['specificity']:.3f} "
            f"f1={m['f1']:.3f} auc={m['auc']:.3f}")
