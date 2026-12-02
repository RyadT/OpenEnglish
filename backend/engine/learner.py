"""Individual layer: a learner's Gaussian posterior over the K latent skills and its
closed-form online update.

Each session's evidence about skill k is a binomial-logistic likelihood that depends on theta only
through the coordinate theta_k (rank-1 in the K-dimensional state). The update is the exact
Laplace / assumed-density step for such a likelihood:

  1. 1-D Laplace: find the mode theta_k* of  loglik(theta_k) + log N(theta_k; m_k, P_kk)  with a few
     Newton steps, and its curvature s^2 = 1 / (sum n p (1 - p) + 1 / P_kk).
  2. Propagate to every other skill by Gaussian conditioning on theta_k (this is the cross-skill
     spillover through Sigma):
        m  <- m + P[:, k] / P_kk * (theta_k* - m_k)
        P  <- P - P[:, k] P[k, :] * (P_kk - s^2) / P_kk^2

With n = 0 the posterior is exactly the L1 cohort prior N(mu_L1, Sigma); as evidence accumulates
the data term dominates the prior, which gives the smooth cold-start -> warm blend. Each session's
evidence is tempered by a session-level overdispersion variance tau2 (see ``temper``). Between
sessions P <- P + kappa * log(1 + gap_hours) * Sigma re-inflates uncertainty.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .model import GlobalModel, drift_feature, expected_sigmoid, sigmoid

NEWTON_ITERS = 4
MAX_STEP = 3.0


def laplace_scalar(m: float, v: float, a: np.ndarray, n: np.ndarray, e: np.ndarray) -> tuple[float, float]:
    """Mode and variance of  prod_r Bin(e_r; n_r, sigmoid(a_r - t)) * N(t; m, v)."""
    t = m
    for _ in range(NEWTON_ITERS):
        p = sigmoid(a - t)
        g = float(np.sum(n * p - e)) - (t - m) / v
        h = float(np.sum(n * p * (1.0 - p))) + 1.0 / v
        t = t + float(np.clip(g / h, -MAX_STEP, MAX_STEP))
    p = sigmoid(a - t)
    s2 = 1.0 / (float(np.sum(n * p * (1.0 - p))) + 1.0 / v)
    return t, s2


def temper(m: float | np.ndarray, v: float | np.ndarray, t_star, s2, tau2: float):
    """Session-level overdispersion. The Laplace step is equivalent to a Gaussian pseudo-observation of
    theta_k with precision w = 1/s2 - 1/v; adding tau2 to its variance gives precision w / (1 + w tau2)."""
    if tau2 <= 0:
        return t_star, s2
    w = np.maximum(1.0 / s2 - 1.0 / v, 0.0)
    shrink = 1.0 / (1.0 + w * tau2)
    s2_new = 1.0 / (1.0 / v + w * shrink)
    t_new = s2_new * (m / v + (t_star / s2 - m / v) * shrink)
    return t_new, s2_new


def condition_on_skill(m: np.ndarray, P: np.ndarray, k: int, t_star: float, s2: float) -> tuple[np.ndarray, np.ndarray]:
    """Gaussian update after the marginal of theta_k moved from N(m_k, P_kk) to N(t_star, s2)."""
    col = P[:, k].copy()
    pkk = col[k]
    m_new = m + col / pkk * (t_star - m[k])
    P_new = P - np.outer(col, col) * ((pkk - s2) / (pkk * pkk))
    P_new = 0.5 * (P_new + P_new.T)
    return m_new, P_new


@dataclass
class SkillUpdate:
    skill: int
    prior_mean: float
    prior_var: float
    post_mean: float
    post_var: float
    attempts: float
    errors: float


@dataclass
class LearnerState:
    """Posterior N(m, P) over a learner's latent skills."""

    l1: int
    m: np.ndarray
    P: np.ndarray
    last_ts: float | None = None
    n_events: int = 0
    n_sessions: int = 0
    n_attempts: float = 0.0
    practice: np.ndarray | None = None  # attempts already made per skill (drives the practice effect)
    history: list = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.practice is None:
            self.practice = np.zeros(len(self.m))

    @classmethod
    def cold_start(cls, model: GlobalModel, l1: int) -> "LearnerState":
        return cls(l1=l1, m=model.mu[l1].copy(), P=model.Sigma.copy())

    def effective_mean(self, model: GlobalModel) -> np.ndarray:
        """Current skill level including the practice effect gamma_k log(1 + N_k)."""
        return self.m + model.gamma * np.log1p(self.practice)

    def copy(self) -> "LearnerState":
        return LearnerState(
            l1=self.l1, m=self.m.copy(), P=self.P.copy(), last_ts=self.last_ts,
            n_events=self.n_events, n_sessions=self.n_sessions, n_attempts=self.n_attempts,
            practice=self.practice.copy(), history=list(self.history),
        )

    # ------------------------------------------------------------------ prediction
    def predict_error(self, model: GlobalModel, item: np.ndarray, delta_h: np.ndarray) -> np.ndarray:
        """Posterior-predictive P(error) per attempt (theta uncertainty integrated out)."""
        item = np.asarray(item)
        k = model.item_skill[item]
        eta = model.offset(item, np.asarray(delta_h, dtype=float), self.practice[k]) - self.m[k]
        return expected_sigmoid(eta, np.diag(self.P)[k])

    def predict_error_point(self, model: GlobalModel, item: np.ndarray, delta_h: np.ndarray, theta: np.ndarray) -> np.ndarray:
        k = model.item_skill[np.asarray(item)]
        return sigmoid(model.offset(np.asarray(item), np.asarray(delta_h, dtype=float), self.practice[k]) - theta[k])

    # ------------------------------------------------------------------ dynamics
    def drift_to(self, model: GlobalModel, ts: float) -> None:
        """Inflate uncertainty for the time elapsed since the previous session."""
        if self.last_ts is not None and model.kappa > 0 and ts > self.last_ts:
            gap_h = (ts - self.last_ts) / 3600.0
            self.P = self.P + (model.kappa * float(drift_feature(gap_h))) * model.Sigma

    def update_session(
        self,
        model: GlobalModel,
        item: np.ndarray,
        delta_h: np.ndarray,
        n: np.ndarray,
        e: np.ndarray,
        ts: float | None = None,
        skill_override: np.ndarray | None = None,
        offset_override: np.ndarray | None = None,
        count_practice: bool = True,
    ) -> list[SkillUpdate]:
        """Absorb one session of evidence (all rows simultaneous). Skills are updated in ascending
        index order, one rank-1 Laplace step each. Call ``drift_to`` first when time has passed.

        ``skill_override``/``offset_override`` let callers feed evidence that is not an HLR item
        (a curated exercise, or a teacher's post-class observation on a skill). ``count_practice``
        adds the attempts to the practice counter that drives the practice effect (off for teacher
        observations, which are evidence about the learner, not practice).
        """
        item = np.asarray(item)
        n = np.asarray(n, dtype=float)
        e = np.asarray(e, dtype=float)
        k_rows = model.item_skill[item] if skill_override is None else np.asarray(skill_override)
        a_rows = (
            model.offset(item, np.asarray(delta_h, dtype=float), self.practice[k_rows])
            if offset_override is None
            else np.asarray(offset_override, dtype=float)
        )
        updates: list[SkillUpdate] = []
        for k in np.unique(k_rows):
            sel = k_rows == k
            mk, vk = float(self.m[k]), float(self.P[k, k])
            t_star, s2 = laplace_scalar(mk, vk, a_rows[sel], n[sel], e[sel])
            t_star, s2 = temper(mk, vk, t_star, s2, model.tau2)
            self.m, self.P = condition_on_skill(self.m, self.P, int(k), t_star, s2)
            updates.append(SkillUpdate(int(k), mk, vk, t_star, s2, float(n[sel].sum()), float(e[sel].sum())))
        if count_practice:
            np.add.at(self.practice, k_rows, n)
        self.n_events += int(len(item))
        self.n_sessions += 1
        self.n_attempts += float(n.sum())
        if ts is not None:
            self.last_ts = float(ts)
        return updates
