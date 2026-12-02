"""The batched prequential evaluator must (1) reproduce the per-learner reference implementation
exactly and (2) never let an outcome influence its own or any earlier prediction."""

import numpy as np

from backend.engine.evaluate import (
    predict_individual_only,
    prequential_filter,
    prior_skill_attempts,
    session_structure,
)
from backend.engine.learner import LearnerState


def _configured(truth):
    m = truth.with_sigma(truth.Sigma)
    m.kappa, m.tau2, m.calib = 0.03, 1.5, -0.1
    m.gamma = np.linspace(0.0, 0.05, m.K)
    return m


def _reference(model, ev, user_l1):
    st = session_structure(ev)
    out = np.empty(len(ev))
    for u in st.users:
        rows = np.flatnonzero(ev.user == u)
        s = LearnerState.cold_start(model, int(user_l1[u]))
        sids = st.sid[rows]
        for sv in np.unique(sids):
            r = rows[sids == sv]
            s.drift_to(model, float(ev.ts[r[0]]))
            out[r] = s.predict_error(model, ev.item[r], ev.delta_h[r])
            s.update_session(model, ev.item[r], ev.delta_h[r], ev.n[r], ev.e[r], ts=float(ev.ts[r[0]]))
    return out


def test_batched_filter_equals_per_learner_reference(truth, small_stream):
    ev, user_l1, _ = small_stream
    model = _configured(truth)
    assert np.allclose(prequential_filter(model, ev), _reference(model, ev, user_l1), atol=1e-10)


def test_no_lookahead_outcomes_never_affect_own_or_earlier_predictions(truth, small_stream):
    ev, _, _ = small_stream
    model = _configured(truth)
    st = session_structure(ev)
    base = prequential_filter(model, ev, st)
    rng = np.random.default_rng(0)
    for _ in range(5):
        s_cut = int(rng.integers(0, st.sid.max() + 1))
        user = st.sess_user[s_cut]
        flipped = ev.take(np.arange(len(ev)))
        sel = st.sid >= s_cut  # flip outcomes of this session and everything after it
        flipped.e = np.where(sel, flipped.n - flipped.e, flipped.e)
        pred = prequential_filter(model, flipped, st)
        same_user = st.inv == user
        upto = same_user & (st.sid <= s_cut)
        assert np.allclose(pred[upto], base[upto])  # this session itself included: no peeking
        other = ~same_user & (st.sid < s_cut)
        assert np.allclose(pred[other], base[other])


def test_session_structure_counts(small_stream):
    ev, _, _ = small_stream
    st = session_structure(ev)
    for u in st.users[:10]:
        rows = np.flatnonzero(ev.user == u)
        sids = st.sid[rows]
        seen = 0
        for rank, sv in enumerate(np.unique(sids)):
            r = rows[sids == sv]
            assert np.all(st.n_prior[r] == seen) and np.all(st.row_rank[r] == rank)
            seen += len(r)


def test_individual_only_and_practice_counts_match_naive_loop(small_stream):
    ev, _, _ = small_stream
    st = session_structure(ev)
    p = predict_individual_only(ev, st, 1.0, 1.0)
    prac = prior_skill_attempts(ev, st)
    for u in st.users[:10]:
        rows = np.flatnonzero(ev.user == u)
        E, N = np.zeros(18), np.zeros(18)
        for sv in np.unique(st.sid[rows]):
            r = rows[st.sid[rows] == sv]
            k = ev.skill[r]
            assert np.allclose(p[r], (1 + E[k]) / (2 + N[k]))
            assert np.allclose(prac[r], N[k])
            np.add.at(E, k, ev.e[r])
            np.add.at(N, k, ev.n[r])
