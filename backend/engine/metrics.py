"""Attempt-level evaluation metrics for binomial rows.

Each row contributes ``e`` positive (error) attempts and ``n - e`` negative attempts, all sharing
the row's predicted error probability ``p``. Every metric below is exactly the metric computed on
the expanded per-attempt data, without materialising it.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-9


def weighted_auc(p: np.ndarray, n: np.ndarray, e: np.ndarray) -> float:
    """ROC-AUC = P(score of a random error attempt > score of a random correct attempt), ties = 1/2."""
    pos = np.asarray(e, dtype=float)
    neg = np.asarray(n, dtype=float) - pos
    P, N = pos.sum(), neg.sum()
    if P <= 0 or N <= 0:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    ps, pos_s, neg_s = p[order], pos[order], neg[order]
    # aggregate ties
    boundaries = np.flatnonzero(np.diff(ps)) + 1
    starts = np.concatenate([[0], boundaries])
    pos_g = np.add.reduceat(pos_s, starts)
    neg_g = np.add.reduceat(neg_s, starts)
    neg_below = np.cumsum(neg_g) - neg_g
    return float((np.sum(pos_g * neg_below) + 0.5 * np.sum(pos_g * neg_g)) / (P * N))


def log_loss(p: np.ndarray, n: np.ndarray, e: np.ndarray) -> float:
    p = np.clip(p, EPS, 1 - EPS)
    return float(-np.sum(e * np.log(p) + (n - e) * np.log1p(-p)) / np.sum(n))


def brier(p: np.ndarray, n: np.ndarray, e: np.ndarray) -> float:
    return float(np.sum(e * (1 - p) ** 2 + (n - e) * p**2) / np.sum(n))


def ece(p: np.ndarray, n: np.ndarray, e: np.ndarray, n_bins: int = 20) -> float:
    """Adaptive (equal-mass) expected calibration error, weighted by attempts."""
    order = np.argsort(p, kind="mergesort")
    ps, ns, es = p[order], n[order], e[order]
    w = np.cumsum(ns)
    total = w[-1]
    bin_id = np.minimum((w - ns / 2.0) / total * n_bins, n_bins - 1).astype(int)
    bw = np.bincount(bin_id, weights=ns, minlength=n_bins)
    bp = np.bincount(bin_id, weights=ps * ns, minlength=n_bins)
    be = np.bincount(bin_id, weights=es, minlength=n_bins)
    m = bw > 0
    return float(np.sum(np.abs(bp[m] - be[m])) / total)


def reliability_curve(p: np.ndarray, n: np.ndarray, e: np.ndarray, n_bins: int = 15) -> list[dict]:
    order = np.argsort(p, kind="mergesort")
    ps, ns, es = p[order], n[order], e[order]
    w = np.cumsum(ns)
    total = w[-1]
    bin_id = np.minimum((w - ns / 2.0) / total * n_bins, n_bins - 1).astype(int)
    bw = np.bincount(bin_id, weights=ns, minlength=n_bins)
    bp = np.bincount(bin_id, weights=ps * ns, minlength=n_bins)
    be = np.bincount(bin_id, weights=es, minlength=n_bins)
    return [
        {"pred": float(bp[b] / bw[b]), "obs": float(be[b] / bw[b]), "attempts": float(bw[b])}
        for b in range(n_bins)
        if bw[b] > 0
    ]


def top_risk_lift(p: np.ndarray, n: np.ndarray, e: np.ndarray, frac: float = 0.1) -> float:
    """Error rate among the ``frac`` of attempts the model rates riskiest, divided by the base rate
    (what a teacher brief or review queue built on the model's top flags would catch)."""
    order = np.argsort(-p, kind="mergesort")
    ns, es = n[order], e[order]
    cut = np.cumsum(ns) <= frac * ns.sum()
    if not cut.any() or ns.sum() == 0 or es.sum() == 0:
        return float("nan")
    return float((es[cut].sum() / ns[cut].sum()) / (es.sum() / ns.sum()))


def all_metrics(p: np.ndarray, n: np.ndarray, e: np.ndarray) -> dict:
    return {
        "auc": weighted_auc(p, n, e),
        "lift_top10": top_risk_lift(p, n, e, 0.1),
        "logloss": log_loss(p, n, e),
        "brier": brier(p, n, e),
        "ece": ece(p, n, e),
        "rows": int(len(p)),
        "attempts": float(np.sum(n)),
        "error_rate": float(np.sum(e) / np.sum(n)) if np.sum(n) else float("nan"),
        "mean_pred": float(np.sum(p * n) / np.sum(n)) if np.sum(n) else float("nan"),
    }
