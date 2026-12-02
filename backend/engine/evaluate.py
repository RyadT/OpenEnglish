"""Prequential (predict-then-update) evaluation on held-out learners.

Protocol, per held-out learner, in timestamp order:
    for each session:  1) drift the state for the time elapsed since the previous session,
                       2) score every row of the session with the pre-session state,
                       3) absorb the session's outcomes.
No outcome is ever used before it is predicted, and rows inside a session (which share a timestamp)
never inform each other.

``prequential_filter`` runs the exact same arithmetic as ``LearnerState`` but batched across all
learners (lock-step by session rank, skills in ascending order), which makes evaluating thousands
of learners take seconds. A unit test checks it against the per-learner reference implementation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import Events
from .learner import MAX_STEP, NEWTON_ITERS, temper
from .model import GlobalModel, drift_feature, expected_sigmoid, sigmoid


@dataclass
class SessionStructure:
    users: np.ndarray  # unique global user ids (U,)
    inv: np.ndarray  # row -> local user index
    sid: np.ndarray  # row -> session id
    sess_user: np.ndarray  # session -> local user
    sess_rank: np.ndarray  # session -> 0-based session index within learner
    sess_gap_h: np.ndarray  # session -> hours since the learner's previous session (0 for first)
    row_rank: np.ndarray  # row -> session rank
    n_prior: np.ndarray  # row -> number of the learner's events absorbed before this row's session
    attempts_prior: np.ndarray  # row -> number of attempts absorbed before this row's session


def session_structure(ev: Events) -> SessionStructure:
    users, inv = np.unique(ev.user, return_inverse=True)
    sid = ev.session_ids()
    n_sess = int(sid[-1]) + 1 if len(sid) else 0
    first_row = np.flatnonzero(np.r_[True, np.diff(sid) != 0])
    sess_user = inv[first_row]
    sess_ts = ev.ts[first_row]
    new_user = np.r_[True, np.diff(sess_user) != 0]
    user_first_sess = np.maximum.accumulate(np.where(new_user, np.arange(n_sess), 0))
    sess_rank = np.arange(n_sess) - user_first_sess
    gap = np.zeros(n_sess)
    gap[1:] = (sess_ts[1:] - sess_ts[:-1]) / 3600.0
    gap[new_user] = 0.0
    size = np.bincount(sid, minlength=n_sess).astype(np.int64)
    att = np.bincount(sid, weights=ev.n, minlength=n_sess)
    cum = np.cumsum(size) - size
    cum_att = np.cumsum(att) - att
    n_prior_sess = cum - cum[user_first_sess]
    att_prior_sess = cum_att - cum_att[user_first_sess]
    return SessionStructure(
        users=users,
        inv=inv,
        sid=sid,
        sess_user=sess_user,
        sess_rank=sess_rank,
        sess_gap_h=gap,
        row_rank=sess_rank[sid],
        n_prior=n_prior_sess[sid],
        attempts_prior=att_prior_sess[sid],
    )


def prior_skill_attempts(ev: Events, st: SessionStructure) -> np.ndarray:
    """Per row: attempts the learner made on the row's skill in *earlier* sessions."""
    K = int(ev.skill.max()) + 1
    key = st.inv.astype(np.int64) * K + ev.skill.astype(np.int64)
    n_sess = int(st.sid.max()) + 1
    g = key * n_sess + st.sid
    uniq, ginv = np.unique(g, return_inverse=True)
    Gn = np.bincount(ginv, weights=ev.n)
    gkey = uniq // n_sess
    start = np.r_[True, np.diff(gkey) != 0]
    first_idx = np.maximum.accumulate(np.where(start, np.arange(len(uniq)), 0))
    cN = np.cumsum(Gn) - Gn
    return (cN - cN[first_idx])[ginv]


def predict_global_only(model: GlobalModel, ev: Events) -> np.ndarray:
    """L1 cohort prior + item difficulty + forgetting; never looks at the learner's own history."""
    k = ev.skill.astype(np.int64)
    eta = model.offset(ev.item, ev.delta_h) - model.mu[ev.l1.astype(np.int64), k]
    return expected_sigmoid(eta, np.diag(model.Sigma)[k])


def predict_individual_only(ev: Events, st: SessionStructure, a0: float = 1.0, b0: float = 1.0) -> np.ndarray:
    """Unpooled per-learner, per-skill Beta-Binomial with a weak flat Beta(a0, b0) prior."""
    K = int(ev.skill.max()) + 1
    key = st.inv.astype(np.int64) * K + ev.skill.astype(np.int64)
    n_sess = int(st.sid.max()) + 1
    g = key * n_sess + st.sid
    uniq, ginv = np.unique(g, return_inverse=True)
    Ge = np.bincount(ginv, weights=ev.e)
    Gn = np.bincount(ginv, weights=ev.n)
    gkey = uniq // n_sess
    start = np.r_[True, np.diff(gkey) != 0]
    first_idx = np.maximum.accumulate(np.where(start, np.arange(len(uniq)), 0))
    cE = np.cumsum(Ge) - Ge
    cN = np.cumsum(Gn) - Gn
    prevE = cE - cE[first_idx]
    prevN = cN - cN[first_idx]
    return (a0 + prevE[ginv]) / (a0 + b0 + prevN[ginv])


def prequential_filter(
    model: GlobalModel,
    ev: Events,
    st: SessionStructure | None = None,
    return_state: bool = False,
):
    """Batched online Laplace filter. Returns per-row posterior-predictive P(error)."""
    st = st or session_structure(ev)
    K = model.K
    U = len(st.users)
    k = ev.skill.astype(np.int64)
    a = model.offset(ev.item, ev.delta_h, prior_skill_attempts(ev, st))
    l1u = np.zeros(U, dtype=np.int64)
    l1u[st.inv] = ev.l1
    M = model.mu[l1u].copy()
    P = np.broadcast_to(model.Sigma, (U, K, K)).copy()
    pred = np.empty(len(ev))

    order = np.lexsort((st.inv, k, st.row_rank))
    blk_key = st.row_rank[order] * K + k[order]
    blk_start = np.r_[0, np.flatnonzero(np.diff(blk_key)) + 1]
    blk_end = np.r_[blk_start[1:], len(order)]
    blk_rank = st.row_rank[order][blk_start]
    blk_skill = k[order][blk_start]

    sess_order = np.argsort(st.sess_rank, kind="stable")
    s_rank_sorted = st.sess_rank[sess_order]
    s_bounds = np.r_[0, np.flatnonzero(np.diff(s_rank_sorted)) + 1, len(sess_order)]

    rank_bounds = np.r_[0, np.flatnonzero(np.diff(blk_rank)) + 1, len(blk_start)]
    for r_i in range(len(rank_bounds) - 1):
        b0, b1 = rank_bounds[r_i], rank_bounds[r_i + 1]
        r = int(blk_rank[b0])
        # 1) drift for learners starting their r-th session
        if r > 0 and model.kappa > 0:
            sess = sess_order[s_bounds[r] : s_bounds[r + 1]]
            u_s = st.sess_user[sess]
            P[u_s] += (model.kappa * drift_feature(st.sess_gap_h[sess]))[:, None, None] * model.Sigma
        # 2) predict all rows of rank r with the pre-session state
        rows = order[blk_start[b0] : blk_end[b1 - 1]]
        u_r = st.inv[rows]
        k_r = k[rows]
        pred[rows] = expected_sigmoid(a[rows] - M[u_r, k_r], P[u_r, k_r, k_r])
        # 3) rank-1 Laplace update per skill, ascending skill order
        for b in range(b0, b1):
            rows_b = order[blk_start[b] : blk_end[b]]
            kk = int(blk_skill[b])
            uniq_u, ginv = np.unique(st.inv[rows_b], return_inverse=True)
            ab, nb, eb = a[rows_b], ev.n[rows_b], ev.e[rows_b]
            m0 = M[uniq_u, kk]
            v0 = P[uniq_u, kk, kk]
            G = len(uniq_u)
            t = m0.copy()
            for _ in range(NEWTON_ITERS):
                p = sigmoid(ab - t[ginv])
                g = np.bincount(ginv, weights=nb * p - eb, minlength=G) - (t - m0) / v0
                h = np.bincount(ginv, weights=nb * p * (1.0 - p), minlength=G) + 1.0 / v0
                t = t + np.clip(g / h, -MAX_STEP, MAX_STEP)
            p = sigmoid(ab - t[ginv])
            s2 = 1.0 / (np.bincount(ginv, weights=nb * p * (1.0 - p), minlength=G) + 1.0 / v0)
            t, s2 = temper(m0, v0, t, s2, model.tau2)
            col = P[uniq_u, :, kk]
            M[uniq_u] += col / v0[:, None] * (t - m0)[:, None]
            P[uniq_u] -= col[:, :, None] * col[:, None, :] * ((v0 - s2) / (v0 * v0))[:, None, None]
    if return_state:
        return pred, M, P, l1u
    return pred
