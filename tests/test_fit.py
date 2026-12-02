"""Empirical-Bayes refit recovers a known population layer from synthetic learners."""

import numpy as np

from backend.engine.evaluate import predict_global_only
from backend.engine.fit import FitConfig, calibrate_by_replay, calibrate_global_only, fit_global
from tests.conftest import make_truth, simulate_events


def test_eb_fit_recovers_population_parameters():
    truth = make_truth(seed=4, n_items_per_skill=10, corr=0.6)
    ev, user_l1, _ = simulate_events(truth, n_users=1500, sessions=(3, 14), rows_per_session=(4, 14), seed=9)
    model, diag = fit_global(ev, user_l1, truth.item_skill, FitConfig(n_iter=30, practice_effect=False))
    # item difficulties (deviations within skill) - compare after removing each skill's mean
    def centred(b):
        out = b.copy()
        for k in range(truth.K):
            sel = truth.item_skill == k
            out[sel] -= b[sel].mean()
        return out
    assert np.corrcoef(centred(model.beta), centred(truth.beta))[0, 1] > 0.9
    # forgetting slopes
    assert np.abs(model.lam - truth.lam).mean() < 0.03
    # cross-skill correlation structure
    iu = np.triu_indices(truth.K, 1)
    R_hat, R_true = model.correlation()[iu], truth.correlation()[iu]
    assert abs(R_hat.mean() - R_true.mean()) < 0.15
    assert np.all(R_hat > 0)
    # per-skill variances in the right range
    ratio = np.diag(model.Sigma) / np.diag(truth.Sigma)
    assert 0.6 < np.median(ratio) < 1.5
    # cohort prior means: identified up to each skill's mean item difficulty, so compare mu_k - mean(beta in k)
    def skill_level(m):
        return np.array([m.mu[0, k] - m.beta[truth.item_skill == k].mean() for k in range(truth.K)])
    est, tru = skill_level(model), skill_level(truth)
    assert np.abs(est - tru).mean() < 0.15
    assert np.corrcoef(est, tru)[0, 1] > 0.9


def test_fit_uses_only_the_given_learners_and_calibration_is_small_on_wellspecified_data():
    truth = make_truth(seed=5)
    ev, user_l1, _ = simulate_events(truth, n_users=400, seed=2)
    model, diag = fit_global(ev, user_l1, truth.item_skill, FitConfig(n_iter=15))
    assert set(diag["users"].tolist()) == set(np.unique(ev.user).tolist())
    assert model.meta["n_train_learners"] == len(np.unique(ev.user))
    cal = calibrate_by_replay(model, ev)
    assert abs(cal.calib) < 0.25


def test_small_pool_fit_is_stable():
    truth = make_truth(seed=6)
    ev, user_l1, _ = simulate_events(truth, n_users=25, seed=4)
    model, _ = fit_global(ev, user_l1, truth.item_skill, FitConfig(n_iter=20))
    assert np.all(np.isfinite(model.Sigma)) and np.all(np.linalg.eigvalsh(model.Sigma) > 0)
    assert np.all(np.isfinite(model.beta)) and np.abs(model.beta).max() < 5


def test_practice_effect_is_non_negative_and_global_only_gets_its_own_calibration():
    truth = make_truth(seed=7)
    ev, user_l1, _ = simulate_events(truth, n_users=300, seed=8)
    model, _ = fit_global(ev, user_l1, truth.item_skill, FitConfig(n_iter=12, practice_effect=True))
    assert np.all(model.gamma >= 0)
    glob = calibrate_global_only(model, ev)
    p = predict_global_only(glob, ev)
    assert abs(np.sum(p * ev.n) - np.sum(ev.e)) / np.sum(ev.e) < 0.01  # calibrated in the large on the pool
