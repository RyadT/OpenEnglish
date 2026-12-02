import numpy as np

from backend.engine.learner import LearnerState, condition_on_skill, laplace_scalar, temper
from backend.engine.model import GlobalModel, expected_sigmoid, sigmoid


def _toy_model(rho: float) -> GlobalModel:
    Sigma = np.array([[0.5, rho * 0.5, 0.0], [rho * 0.5, 0.5, 0.0], [0.0, 0.0, 0.5]])
    return GlobalModel(mu=np.full((2, 3), 2.0), Sigma=Sigma, beta=np.zeros(3), lam=np.zeros(3), item_skill=np.arange(3))


def test_laplace_scalar_matches_grid_posterior():
    m, v = 1.5, 0.6
    a = np.array([0.2, -0.3, 0.5])
    n = np.array([3.0, 5.0, 2.0])
    e = np.array([2.0, 1.0, 2.0])
    t, s2 = laplace_scalar(m, v, a, n, e)
    grid = np.linspace(-4, 6, 200_001)
    p = sigmoid(a[None, :] - grid[:, None])
    logpost = (e * np.log(p) + (n - e) * np.log1p(-p)).sum(1) - (grid - m) ** 2 / (2 * v)
    mode = grid[np.argmax(logpost)]
    assert abs(t - mode) < 1e-3
    # curvature at the mode
    pm = sigmoid(a - t)
    assert np.isclose(s2, 1 / (np.sum(n * pm * (1 - pm)) + 1 / v))


def test_cold_start_is_exactly_the_cohort_prior():
    model = _toy_model(0.8)
    s = LearnerState.cold_start(model, l1=1)
    assert np.allclose(s.m, model.mu[1]) and np.allclose(s.P, model.Sigma)


def test_errors_on_one_skill_spill_over_to_correlated_skill_only():
    model = _toy_model(0.8)
    s = LearnerState.cold_start(model, 0)
    s.update_session(model, item=np.array([0]), delta_h=np.array([1.0]), n=np.array([6.0]), e=np.array([5.0]))
    d = s.m - model.mu[0]
    assert d[0] < -0.3  # direct evidence: weaker on skill 0
    assert d[1] < 0 and np.isclose(d[1], 0.8 * d[0], rtol=1e-6)  # spillover = rho * shift (equal variances)
    assert abs(d[2]) < 1e-12  # uncorrelated skill untouched
    assert s.P[0, 0] < model.Sigma[0, 0] and s.P[1, 1] < model.Sigma[1, 1]
    assert np.isclose(s.P[2, 2], model.Sigma[2, 2])
    assert np.allclose(s.P, s.P.T) and np.all(np.linalg.eigvalsh(s.P) > 0)


def test_diagonal_prior_gives_no_transfer():
    model = _toy_model(0.8).diagonal()
    s = LearnerState.cold_start(model, 0)
    s.update_session(model, item=np.array([0]), delta_h=np.array([1.0]), n=np.array([6.0]), e=np.array([5.0]))
    assert abs(s.m[1] - model.mu[0, 1]) < 1e-12


def test_condition_on_skill_is_exact_gaussian_conditioning():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(4, 4))
    P = A @ A.T + np.eye(4)
    m = rng.normal(size=4)
    # pseudo-observation y = theta_1 + noise(r): closed-form Kalman update
    r, y, k = 0.7, 1.3, 1
    h = np.eye(4)[k]
    S = P[k, k] + r
    K_gain = P @ h / S
    m_kf = m + K_gain * (y - m[k])
    P_kf = P - np.outer(K_gain, h @ P)
    s2 = 1 / (1 / P[k, k] + 1 / r)
    t = s2 * (m[k] / P[k, k] + y / r)
    m2, P2 = condition_on_skill(m, P, k, t, s2)
    assert np.allclose(m2, m_kf) and np.allclose(P2, P_kf)


def test_tempering_shrinks_update_and_is_identity_at_zero():
    m, v = 2.0, 0.5
    t, s2 = laplace_scalar(m, v, np.zeros(1), np.array([20.0]), np.array([10.0]))
    assert temper(m, v, t, s2, 0.0) == (t, s2)
    t2, s22 = temper(m, v, t, s2, 2.0)
    assert abs(t2 - m) < abs(t - m) and s2 < s22 < v


def test_drift_inflates_uncertainty_proportionally_to_sigma():
    model = _toy_model(0.5)
    model.kappa = 0.1
    s = LearnerState.cold_start(model, 0)
    s.last_ts = 0.0
    s.drift_to(model, 3600.0 * 24)
    assert np.allclose(s.P, model.Sigma * (1 + 0.1 * np.log1p(24.0)))


def test_posterior_concentrates_on_true_skill_with_more_evidence(truth):
    rng = np.random.default_rng(5)
    theta = rng.multivariate_normal(truth.mu[0], truth.Sigma)
    s = LearnerState.cold_start(truth, 0)
    err0 = np.abs(s.m - theta).mean()
    for _ in range(300):
        items = rng.choice(truth.n_items, 10, replace=False)
        dh = np.full(10, 24.0)
        p = sigmoid(truth.offset(items, dh) - theta[truth.item_skill[items]])
        e = rng.binomial(4, p).astype(float)
        s.update_session(truth, items, dh, np.full(10, 4.0), e)
    assert np.abs(s.m - theta).mean() < 0.5 * err0
    assert np.all(np.diag(s.P) < 0.2 * np.diag(truth.Sigma))


def test_expected_sigmoid_matches_monte_carlo():
    rng = np.random.default_rng(0)
    for mu, var in [(-2.5, 0.8), (-1.0, 0.3), (0.5, 2.0)]:
        mc = sigmoid(rng.normal(mu, np.sqrt(var), 400_000)).mean()
        assert abs(expected_sigmoid(mu, var) - mc) < 2e-3
