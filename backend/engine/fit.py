"""Global flywheel: empirical-Bayes refit of the population layer (mu_L1, Sigma, beta_i, lam_k)
from a pool of learners, by Laplace-EM.

E-step  For every learner, the Laplace posterior N(m_u, V_u) of theta_u under the current prior
        N(mu_L1, Sigma). The likelihood Hessian is diagonal in theta (each event touches one skill),
        so Newton steps are batched (U, K, K) solves.
M-step  mu_L1  = posterior means averaged per L1, shrunk toward the pooled mean (n0 pseudo-learners)
        Sigma  = E[(theta - mu)(theta - mu)^T] including posterior covariances (missing-skill aware),
                 regularised by an inverse-Wishart prior (nu0 pseudo-learners around s0 * I)
        beta_i = penalised Newton steps, prior N(0, sigma_beta^2) with sigma_beta^2 re-estimated (EB)
        lam_k  = penalised Newton steps, shrunk toward the mean forgetting slope

The hyperpriors only matter when the learner pool is small; they are what keep the model sane at
25 learners and let it sharpen smoothly as the platform grows.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .data import Events
from .model import GlobalModel, forgetting_feature, expected_sigmoid, sigmoid
from .skills import K as N_SKILLS


@dataclass
class FitConfig:
    n_iter: int = 25
    estep_newton: int = 2
    item_newton: int = 2
    sigma_beta_init: float = 1.0
    lam_prior_sd: float = 0.15
    practice_effect: bool = True
    gamma_prior_sd: float = 0.1
    mu_pseudo_users: float = 20.0
    iw_nu0: float = N_SKILLS + 2.0
    iw_s0: float = 0.5
    max_step: float = 2.0
    tol: float = 2e-3
    verbose: bool = False


def _binom_ll(p: np.ndarray, n: np.ndarray, e: np.ndarray) -> float:
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return float(np.sum(e * np.log(p) + (n - e) * np.log1p(-p)))


def fit_global(
    events: Events,
    user_l1: np.ndarray,
    item_skill: np.ndarray,
    cfg: FitConfig | None = None,
    n_l1: int = 2,
) -> tuple[GlobalModel, dict]:
    """Fit the population layer on ``events`` (only these learners' data is used).

    Returns the fitted model and a diagnostics dict (incl. per-learner posteriors).
    """
    cfg = cfg or FitConfig()
    t0 = time.time()
    K = int(item_skill.max()) + 1 if item_skill.size else N_SKILLS
    K = max(K, N_SKILLS)
    I = int(item_skill.shape[0])

    users, inv = np.unique(events.user, return_inverse=True)
    U = len(users)
    l1u = user_l1[users].astype(np.int64)
    k = events.skill.astype(np.int64)
    i = events.item.astype(np.int64)
    f = forgetting_feature(events.delta_h)
    n = events.n
    e = events.e
    uk = inv.astype(np.int64) * K + k
    if cfg.practice_effect:
        from .evaluate import prior_skill_attempts, session_structure

        x = np.log1p(prior_skill_attempts(events, session_structure(events)))
    else:
        x = np.zeros(len(events))

    # ---- initialisation from smoothed L1 x skill error rates
    mu = np.zeros((n_l1, K))
    tot_e = np.bincount(l1u[inv] * K + k, weights=e, minlength=n_l1 * K).reshape(n_l1, K)
    tot_n = np.bincount(l1u[inv] * K + k, weights=n, minlength=n_l1 * K).reshape(n_l1, K)
    glob_rate = (e.sum() + 1.0) / (n.sum() + 10.0)
    rate = (tot_e + 20.0 * glob_rate) / (tot_n + 20.0)
    mu[:] = -np.log(rate / (1.0 - rate))
    beta = np.zeros(I)
    lam = np.zeros(K)
    lam_bar = 0.0
    gamma = np.zeros(K)
    gamma_bar = 0.0
    sg2 = cfg.gamma_prior_sd**2
    Sigma = cfg.iw_s0 * np.eye(K)
    theta = mu[l1u].copy()
    sb2 = cfg.sigma_beta_init**2
    sl2 = cfg.lam_prior_sd**2
    trace: list[dict] = []
    prev = {"mu": mu.copy(), "Sigma": Sigma.copy(), "lam": lam.copy(), "gamma": gamma.copy()}
    V = None

    vdiag_rows = np.zeros(len(events))  # posterior variance of theta_{u,k} per row (0 before 1st E-step)
    for it in range(cfg.n_iter):
        th_rows = theta[inv, k]
        # The beta / lam steps ascend the *expected* complete-data log-likelihood E_q[log p(y | theta)]
        # under each learner's posterior q = N(m_u, V_u). Its gradient is exactly
        # sum(e - n * E_q[sigmoid(eta)]), so we use the posterior-predictive probability rather than
        # the plug-in sigmoid(eta(m_u)). (Plug-in would fit difficulties to shrunk abilities and make
        # the marginal predictions systematically over-predict errors.)
        # ---- item difficulty step
        base = lam[k] * f - gamma[k] * x - th_rows
        for _ in range(cfg.item_newton):
            p = expected_sigmoid(beta[i] + base, vdiag_rows)
            g = np.bincount(i, weights=e - n * p, minlength=I) - beta / sb2
            h = np.bincount(i, weights=n * p * (1.0 - p), minlength=I) + 1.0 / sb2
            beta = beta + np.clip(g / h, -cfg.max_step, cfg.max_step)
        sb2 = float(np.clip(np.mean(beta**2 + 1.0 / h), 0.05, 4.0))
        # ---- forgetting slope step
        base = beta[i] - gamma[k] * x - th_rows
        for _ in range(cfg.item_newton):
            p = expected_sigmoid(base + lam[k] * f, vdiag_rows)
            g = np.bincount(k, weights=(e - n * p) * f, minlength=K) - (lam - lam_bar) / sl2
            h = np.bincount(k, weights=n * p * (1.0 - p) * f * f, minlength=K) + 1.0 / sl2
            lam = lam + np.clip(g / h, -0.5, 0.5)
            lam_bar = float(lam.mean())
        # ---- practice-effect step (within-learner: theta_u absorbs between-learner differences)
        if cfg.practice_effect:
            base = beta[i] + lam[k] * f - th_rows
            for _ in range(cfg.item_newton):
                p = expected_sigmoid(base - gamma[k] * x, vdiag_rows)
                g = -np.bincount(k, weights=(e - n * p) * x, minlength=K) - (gamma - gamma_bar) / sg2
                h = np.bincount(k, weights=n * p * (1.0 - p) * x * x, minlength=K) + 1.0 / sg2
                # projected Newton onto gamma >= 0: practising more may not lower displayed mastery.
                # (A negative raw slope, e.g. prepositions, is a curriculum confound: harder items
                # unlock as learners practise more, which beta_i only partly absorbs.)
                gamma = np.maximum(gamma + np.clip(g / h, -0.3, 0.3), 0.0)
                gamma_bar = float(gamma.mean())
        # ---- E-step: per-learner Laplace posterior under N(mu_L1, Sigma)
        a = beta[i] + lam[k] * f - gamma[k] * x
        Sinv = np.linalg.inv(Sigma)
        for _ in range(cfg.estep_newton):
            p = sigmoid(a - theta[inv, k])
            G = np.bincount(uk, weights=n * p - e, minlength=U * K).reshape(U, K)
            H = np.bincount(uk, weights=n * p * (1.0 - p), minlength=U * K).reshape(U, K)
            dev = theta - mu[l1u]
            grad = G - dev @ Sinv
            A = np.broadcast_to(Sinv, (U, K, K)).copy()
            A[:, np.arange(K), np.arange(K)] += H
            step = np.linalg.solve(A, grad[..., None])[..., 0]
            theta = theta + np.clip(step, -cfg.max_step, cfg.max_step)
        p = sigmoid(a - theta[inv, k])
        H = np.bincount(uk, weights=n * p * (1.0 - p), minlength=U * K).reshape(U, K)
        A = np.broadcast_to(Sinv, (U, K, K)).copy()
        A[:, np.arange(K), np.arange(K)] += H
        V = np.linalg.inv(A)
        vdiag_rows = V[:, np.arange(K), np.arange(K)][inv, k]
        # ---- M-step: cohort means and covariance
        pooled = theta.mean(axis=0)
        for l in range(n_l1):
            sel = l1u == l
            mu[l] = (theta[sel].sum(axis=0) + cfg.mu_pseudo_users * pooled) / (sel.sum() + cfg.mu_pseudo_users)
        dev = theta - mu[l1u]
        S = dev.T @ dev + V.sum(axis=0)
        Sigma = (S + cfg.iw_nu0 * cfg.iw_s0 * np.eye(K)) / (U + cfg.iw_nu0)
        Sigma = 0.5 * (Sigma + Sigma.T)

        ll = _binom_ll(p, n, e)
        # Laplace approximation of the marginal likelihood log p(y | mu, Sigma, beta, lam)
        _, logdet_S = np.linalg.slogdet(Sigma)
        _, logdet_V = np.linalg.slogdet(V)
        quad = float(np.einsum("uk,kl,ul->", dev, np.linalg.inv(Sigma), dev))
        marg = ll - 0.5 * quad + 0.5 * float(logdet_V.sum()) - 0.5 * U * float(logdet_S)
        change = max(
            float(np.abs(mu - prev["mu"]).max()),
            float(np.abs(Sigma - prev["Sigma"]).max()),
            float(np.abs(lam - prev["lam"]).max()) * 10.0,
            float(np.abs(gamma - prev["gamma"]).max()) * 10.0,
        )
        prev = {"mu": mu.copy(), "Sigma": Sigma.copy(), "lam": lam.copy(), "gamma": gamma.copy()}
        trace.append({
            "iter": it,
            "laplace_marginal_loglik": marg,
            "plugin_logloss_per_attempt": -ll / float(n.sum()),
            "sigma_beta": float(np.sqrt(sb2)),
            "lam_mean": lam_bar,
            "gamma_mean": gamma_bar,
            "max_param_change": change,
        })
        if cfg.verbose:
            print(f"  EB iter {it:2d}  marginal={marg:.1f}  plugin logloss={-ll / n.sum():.5f}  sigma_beta={np.sqrt(sb2):.3f}  lam_bar={lam_bar:.4f}  gamma_bar={gamma_bar:.4f}  dparam={change:.2e}  ({time.time() - t0:.1f}s)")
        if it >= 3 and change < cfg.tol:
            break

    model = GlobalModel(
        mu=mu,
        Sigma=Sigma,
        beta=beta,
        lam=lam,
        item_skill=item_skill.astype(np.int64),
        gamma=gamma,
        meta={
            "n_train_learners": int(U),
            "n_train_learners_by_l1": np.bincount(l1u, minlength=n_l1).tolist(),
            "n_train_events": int(len(events)),
            "n_train_attempts": float(n.sum()),
            "sigma_beta": float(np.sqrt(sb2)),
            "em_iterations": len(trace),
            "fit_seconds": round(time.time() - t0, 2),
            "trace": trace,
        },
    )
    diag = {"users": users, "theta": theta, "V": V, "l1": l1u}
    return model, diag


def calibrate_by_replay(
    model: GlobalModel,
    events: Events,
    max_learners: int = 6000,
    rounds: int = 2,
    seed: int = 0,
) -> GlobalModel:
    """Fit the global logit intercept ``model.calib`` by prequential replay of (a sample of) the
    *training pool's own* learners through the online filter, so that the predictive probabilities
    are calibrated on average. Uses no data outside the pool, so it is leak-free and can be run at
    any pool size (flywheel). Since c enters every learner's error logit, it acts as a population
    shift of the cohort prior; a learner's own evidence then takes over as it accumulates.
    """
    from .evaluate import prequential_filter, session_structure  # local import: evaluate -> learner

    users = np.unique(events.user)
    if len(users) > max_learners:
        rng = np.random.default_rng(seed)
        keep = np.zeros(int(users.max()) + 1, dtype=bool)
        keep[rng.choice(users, max_learners, replace=False)] = True
        events = events.take(np.flatnonzero(keep[events.user]))
    st = session_structure(events)
    out = model.with_sigma(model.Sigma)
    for _ in range(rounds):
        p = np.clip(prequential_filter(out, events, st), 1e-6, 1 - 1e-6)
        z = np.log(p / (1 - p))
        d = 0.0
        for _ in range(8):
            q = sigmoid(z + d)
            g = float(np.sum(events.e - events.n * q))
            h = float(np.sum(events.n * q * (1 - q))) + 1e-9
            d += g / h
        out.calib = float(out.calib + d)
    out.meta = {**out.meta, "calibration_learners": int(len(np.unique(events.user)))}
    return out


def calibrate_global_only(model: GlobalModel, events: Events, rounds: int = 3) -> GlobalModel:
    """Own intercept for the ``global_only`` baseline, fitted on the training pool's rows.

    global_only scores every row with the cohort prior and no learner history (so no practice
    term); reusing the filter's intercept would leave it slightly over-predicting. Fitting its own
    intercept the same way (pool only) keeps the ablation apples-to-apples."""
    from .evaluate import predict_global_only  # local import: evaluate -> learner

    out = model.with_sigma(model.Sigma)
    for _ in range(rounds):
        p = np.clip(predict_global_only(out, events), 1e-6, 1 - 1e-6)
        z = np.log(p / (1 - p))
        d = 0.0
        for _ in range(8):
            q = sigmoid(z + d)
            d += float(np.sum(events.e - events.n * q)) / (float(np.sum(events.n * q * (1 - q))) + 1e-9)
        out.calib = float(out.calib + d)
    out.meta = {**out.meta, "role": "global_only baseline (own calibration intercept)"}
    return out
