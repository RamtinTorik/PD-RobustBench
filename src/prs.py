"""Robustness scores (v2.0) - a redesign of the Parkinson Robustness Score.

Why the score changed (Reviewer 1 #6, Reviewer 2)
------------------------------------------------
v1.0 defined PRS = 100 * (1 - mean_c D_c) with D_c built from *relative* drops.
A model with a weak clean baseline has little to lose in relative terms, so the
score rewarded weak models: EfficientNet-B0 on PDRAW-wave had the lowest clean
accuracy (0.733) and the highest PRS (96.2).  The score also silently mixed
predictive and explanation terms with arbitrary fixed weights.

v2.0 therefore reports three quantities instead of one opaque composite:

  PRS-P  Predictive robustness  = 100 * mean over conditions of balanced
         accuracy actually achieved under corruption.  Absolute, bounded in
         [0,100], cannot reward a weak model, and identical in meaning to the
         clean balanced accuracy (so clean vs corrupted is directly comparable).
  ES     Explanation stability  = mean frame-aligned Spearman correlation
         between clean and corrupted Grad-CAM maps (0 = no agreement).
  PRS-C  Composite (optional)   = 100 * mean over conditions of
         w1*BalAcc + w2*F1 + w3*ES_c, with the weight vector drawn from a
         Dirichlet distribution over the 2-simplex for the sensitivity analysis.

Relative degradation is still reported, but only as a descriptive quantity
(delta_rel), never as the score itself.
"""
from __future__ import annotations

import itertools

import numpy as np

from config import PRS_WEIGHTS, DIRICHLET_ALPHA, DIRICHLET_DRAWS


def relative_drop(clean, value):
    return 0.0 if clean <= 0 else (clean - value) / clean


def predictive_score(bal_acc_by_condition) -> float:
    """100 * mean balanced accuracy over corrupted conditions."""
    v = np.asarray(list(bal_acc_by_condition), dtype=float)
    return float(100.0 * np.nanmean(v))


def composite_score(bacc, f1, es, weights=PRS_WEIGHTS) -> float:
    """100 * mean over conditions of the weighted mixture."""
    bacc = np.asarray(bacc, float)
    f1 = np.asarray(f1, float)
    es = np.asarray(es, float)
    if np.all(np.isnan(es)):
        w = np.array(weights, float)
        w = w / (w[0] + w[1])
        return float(100.0 * np.nanmean(w[0] * bacc + w[1] * f1))
    mix = weights[0] * bacc + weights[1] * f1 + weights[2] * np.nan_to_num(es, nan=0.0)
    return float(100.0 * np.nanmean(mix))


def dirichlet_weights(n=DIRICHLET_DRAWS, alpha=DIRICHLET_ALPHA, seed=42):
    rng = np.random.default_rng(seed)
    return rng.dirichlet(alpha, size=n)


def kendall_tau(a, b) -> float:
    """Kendall's tau-b between two rankings given as score vectors."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    n = len(a)
    if n < 2:
        return 1.0
    conc = disc = 0
    for i, j in itertools.combinations(range(n), 2):
        s = np.sign(a[i] - a[j]) * np.sign(b[i] - b[j])
        if s > 0:
            conc += 1
        elif s < 0:
            disc += 1
    return (conc - disc) / max(conc + disc, 1)


def rank_stability(bacc, f1, es, weights=None, n_draws=DIRICHLET_DRAWS, seed=42):
    """Rank distribution of each model under Dirichlet-sampled weights.

    ``bacc``, ``f1``, ``es`` are (n_models, n_conditions) arrays.  Returns
    per-model probability of being ranked first, mean rank and rank IQR, plus
    the Kendall tau between the reference-weight ranking and every draw.
    """
    n_models = bacc.shape[0]
    draws = dirichlet_weights(n_draws, seed=seed) if weights is None else np.asarray(weights)
    ranks = np.zeros((len(draws), n_models), dtype=int)
    taus = np.zeros(len(draws))
    ref = None
    for d, w in enumerate(draws):
        scores = np.array([composite_score(bacc[i], f1[i], es[i], tuple(w))
                           for i in range(n_models)])
        order = np.argsort(-scores)
        ranks[d, order] = np.arange(n_models)
        if ref is None:
            ref = scores
        taus[d] = kendall_tau(ref, scores)
    return {
        "prob_top1": (ranks == 0).mean(axis=0),
        "mean_rank": ranks.mean(axis=0),
        "rank_p05": np.percentile(ranks, 5, axis=0),
        "rank_p95": np.percentile(ranks, 95, axis=0),
        "tau_mean": float(np.mean(taus)),
        "tau_p05": float(np.percentile(taus, 5)),
        "tau_p95": float(np.percentile(taus, 95)),
    }
