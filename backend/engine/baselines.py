"""External baseline: a Performance Factors Analysis (PFA)-style logistic regression.

PFA (Pavlik, Cen & Koedinger, 2009) is the standard "is a fancy learner model better than a
logistic regression on each learner's past right/wrong counts?" baseline. This version gets the
same inputs as the hierarchical model, plus learner-level history counts:

    logit P(error) = b0 + beta_i + mu_{L1,k} + lam_k log(1 + dt)
                     + a_k log(1 + prior successes_uk) + b_k log(1 + prior failures_uk)
                     + a log(1 + prior successes_u)    + b log(1 + prior failures_u)

with item difficulties beta_i, L1 x skill intercepts mu, per-skill forgetting slopes lam_k, and
per-skill (u, k) plus learner-wide (u) success/failure counts. Counts come from the learner's
*earlier sessions* only, so every row is scored with exactly the information the hierarchical
filter has when it scores that row (prequential, no within-session lookahead). It is fitted on
training learners with L2 regularisation chosen on validation learners.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression

from .data import Events
from .evaluate import SessionStructure, session_structure
from .skills import K as N_SKILLS
from .skills import L1S


def prior_counts(ev: Events, st: SessionStructure) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per row: (attempts, errors) the learner made in *earlier* sessions, per (learner, skill)
    ("skill") and over all skills ("learner")."""
    n_sess = int(st.sid.max()) + 1
    keys = {
        "skill": st.inv.astype(np.int64) * N_SKILLS + ev.skill.astype(np.int64),
        "learner": st.inv.astype(np.int64),
    }
    out = {}
    for name, key in keys.items():
        g = key * n_sess + st.sid
        uniq, ginv = np.unique(g, return_inverse=True)
        Gn = np.bincount(ginv, weights=ev.n)
        Ge = np.bincount(ginv, weights=ev.e)
        gkey = uniq // n_sess
        start = np.r_[True, np.diff(gkey) != 0]
        first = np.maximum.accumulate(np.where(start, np.arange(len(uniq)), 0))
        cN = np.cumsum(Gn) - Gn
        cE = np.cumsum(Ge) - Ge
        out[name] = ((cN - cN[first])[ginv], (cE - cE[first])[ginv])
    return out


def pfa_design(ev: Events, st: SessionStructure, n_items: int) -> sp.csr_matrix:
    c = prior_counts(ev, st)
    (Ns, Es), (Nl, El) = c["skill"], c["learner"]
    K, R = N_SKILLS, len(ev)
    rows = np.arange(R)
    k = ev.skill.astype(np.int64)

    def onehot(col: np.ndarray, width: int, val: np.ndarray | None = None) -> sp.csr_matrix:
        return sp.csr_matrix((np.ones(R) if val is None else val, (rows, col)), shape=(R, width))

    return sp.hstack([
        onehot(ev.item.astype(np.int64), n_items),                 # item difficulty
        onehot(ev.l1.astype(np.int64) * K + k, len(L1S) * K),      # L1 x skill intercept
        onehot(k, K, np.log1p(ev.delta_h)),                         # per-skill forgetting
        onehot(k, K, np.log1p(Ns - Es)),                            # prior successes on this skill
        onehot(k, K, np.log1p(Es)),                                 # prior failures on this skill
        sp.csr_matrix(np.c_[np.log1p(Nl - El), np.log1p(El)]),      # learner-wide prior successes / failures
    ]).tocsr()


@dataclass
class PFABaseline:
    n_items: int
    C: float
    clf: LogisticRegression | None = None

    def fit(self, ev: Events, st: SessionStructure | None = None) -> "PFABaseline":
        st = st or session_structure(ev)
        X = pfa_design(ev, st, self.n_items)
        # each binomial row -> an "error" row weighted e and a "correct" row weighted n - e
        Xb = sp.vstack([X, X]).tocsr()
        y = np.r_[np.ones(len(ev)), np.zeros(len(ev))]
        w = np.r_[ev.e, ev.n - ev.e]
        keep = w > 0
        # ~3k features: an exact Newton solver converges in a few steps where lbfgs needs >1000
        self.clf = LogisticRegression(C=self.C, solver="newton-cholesky", max_iter=100, tol=1e-6)
        self.clf.fit(Xb[keep], y[keep], sample_weight=w[keep])
        return self

    def predict(self, ev: Events, st: SessionStructure | None = None) -> np.ndarray:
        st = st or session_structure(ev)
        return self.clf.predict_proba(pfa_design(ev, st, self.n_items))[:, 1]


def fit_pfa_tuned(train: Events, valid: Events, n_items: int, grid: tuple[float, ...]) -> tuple[PFABaseline, list[dict]]:
    """Fit on ``train`` for each L2 strength in ``grid``; keep the one with the best validation log-loss."""
    from .metrics import log_loss, weighted_auc

    st_va = session_structure(valid)
    st_tr = session_structure(train)
    best, rows = None, []
    for C in grid:
        m = PFABaseline(n_items, C).fit(train, st_tr)
        p = m.predict(valid, st_va)
        rows.append({"C": C, "valid_logloss": log_loss(p, valid.n, valid.e), "valid_auc": weighted_auc(p, valid.n, valid.e),
                     "iterations": int(m.clf.n_iter_[0])})
        if best is None or rows[-1]["valid_logloss"] < best[0]:
            best = (rows[-1]["valid_logloss"], m)
    return best[1], rows
