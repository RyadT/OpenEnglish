import numpy as np
from sklearn.metrics import brier_score_loss, log_loss as sk_log_loss, roc_auc_score

from backend.engine.metrics import brier, ece, log_loss, weighted_auc


def _expand(p, n, e):
    y, s = [], []
    for pi, ni, ei in zip(p, n, e):
        y += [1] * int(ei) + [0] * int(ni - ei)
        s += [pi] * int(ni)
    return np.array(y), np.array(s)


def test_binomial_metrics_equal_expanded_attempt_metrics():
    rng = np.random.default_rng(0)
    n = rng.integers(1, 6, 400).astype(float)
    p = np.round(rng.uniform(0.01, 0.6, 400), 2)  # rounding creates ties
    e = rng.binomial(n.astype(int), p).astype(float)
    y, s = _expand(p, n, e)
    assert np.isclose(weighted_auc(p, n, e), roc_auc_score(y, s))
    assert np.isclose(log_loss(p, n, e), sk_log_loss(y, s))
    assert np.isclose(brier(p, n, e), brier_score_loss(y, s))


def test_ece_small_for_calibrated_and_large_for_biased_predictions():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.02, 0.4, 50_000)
    n = np.ones_like(p)
    e = (rng.random(p.size) < p).astype(float)
    assert ece(p, n, e) < 0.01
    assert ece(np.clip(p * 1.5, 0, 1), n, e) > 0.05
