"""External logistic (PFA) baseline: same no-lookahead guarantee as the hierarchical filter."""

import numpy as np

from backend.engine.baselines import PFABaseline, pfa_design, prior_counts
from backend.engine.evaluate import session_structure
from backend.engine.metrics import log_loss


def test_prior_counts_use_only_earlier_sessions(small_stream):
    ev, _, _ = small_stream
    st = session_structure(ev)
    c = prior_counts(ev, st)
    for u in st.users[:15]:
        rows = np.flatnonzero(ev.user == u)
        for r in rows:
            earlier = rows[st.sid[rows] < st.sid[r]]
            same_skill = earlier[ev.skill[earlier] == ev.skill[r]]
            assert c["skill"][0][r] == ev.n[same_skill].sum() and c["skill"][1][r] == ev.e[same_skill].sum()
            assert c["learner"][0][r] == ev.n[earlier].sum() and c["learner"][1][r] == ev.e[earlier].sum()


def test_no_lookahead_outcomes_never_affect_own_or_earlier_features(small_stream):
    ev, _, _ = small_stream
    st = session_structure(ev)
    n_items = int(ev.item.max()) + 1
    base = pfa_design(ev, st, n_items).toarray()
    s_cut = int(st.sid.max() // 2)
    flipped = ev.take(np.arange(len(ev)))
    sel = st.sid >= s_cut
    flipped.e = np.where(sel, flipped.n - flipped.e, flipped.e)
    X = pfa_design(flipped, st, n_items).toarray()
    upto = st.sid <= s_cut  # the cut session itself included: rows of a session never see each other
    assert np.array_equal(X[upto], base[upto])


def test_fit_beats_constant_rate(small_stream):
    ev, _, _ = small_stream
    st = session_structure(ev)
    m = PFABaseline(n_items=int(ev.item.max()) + 1, C=1.0).fit(ev, st)
    p = m.predict(ev, st)
    const = np.full(len(ev), ev.e.sum() / ev.n.sum())
    assert log_loss(p, ev.n, ev.e) < log_loss(const, ev.n, ev.e)
