import numpy as np
import pandas as pd

from backend.engine.data import split_users
from backend.engine.learner import LearnerState
from backend.engine.selector import CONTEXT_DIM, ExerciseSelector, FormatBandit, format_context


def test_split_is_deterministic_disjoint_and_proportional():
    users = pd.DataFrame({"user_id": [f"u:{i:05d}" for i in range(20_000)]})
    a, b = split_users(users), split_users(users)
    assert np.array_equal(a, b)
    frac = np.bincount(a, minlength=3) / len(a)
    assert abs(frac[0] - 0.7) < 0.02 and abs(frac[1] - 0.1) < 0.02 and abs(frac[2] - 0.2) < 0.02


def test_selector_targets_zpd_items(truth):
    state = LearnerState.cold_start(truth, 0)
    state.P = state.P * 1e-6  # remove Thompson randomness to test the scoring shape
    sel = ExerciseSelector(truth, target_success=0.725, w_info=0.0)
    items = np.zeros(300, dtype=int)  # candidates of one skill (equal need) ...
    # ... with offsets chosen so success probabilities sweep 0.3 -> 0.99 for the learner
    k = truth.item_skill[items]
    target_succ = np.linspace(0.3, 0.99, items.size)
    offsets = state.m[k] + np.log((1 - target_succ) / target_succ)
    rec = sel.recommend(state, items, np.full(items.size, 24.0), np.random.default_rng(0), offsets=offsets)
    assert abs(rec.p_success_draw - 0.725) < 0.03


def test_selector_deprioritises_mastered_skills(truth):
    state = LearnerState.cold_start(truth, 0)
    state.m = state.m.copy()
    state.m[:] = 6.0  # every skill mastered ...
    state.m[3] = 0.5  # ... except skill 3
    state.P = state.P * 1e-4
    sel = ExerciseSelector(truth)
    items = np.arange(truth.n_items)
    picks = [sel.recommend(state, items, np.full(items.size, 24.0), np.random.default_rng(s)).skill_idx for s in range(20)]
    assert np.mean(np.array(picks) == 3) > 0.9


def test_recommendation_carries_rationale(truth):
    state = LearnerState.cold_start(truth, 1)
    rec = ExerciseSelector(truth).recommend(state, np.arange(truth.n_items), np.full(truth.n_items, 24.0), np.random.default_rng(1))
    d = rec.to_dict()
    for key in ("p_error_predictive", "p_success_draw", "zpd_score", "info_gain", "theta_sd", "spillover"):
        assert key in d
    assert 0 < d["p_error_predictive"] < 1 and len(d["spillover"]) == 3


def test_format_bandit_learns_contextual_best_arm():
    rng = np.random.default_rng(0)
    bandit = FormatBandit()
    x_a = format_context(0, 0, 0.9)  # function words, ES, high mastery
    x_b = format_context(1, 9, 0.7)  # verbs, PT, low mastery
    truth = {0: np.array([0.8, 0.5, 0.3]), 1: np.array([0.3, 0.5, 0.8])}
    for t in range(1500):
        ctx = t % 2
        x = x_a if ctx == 0 else x_b
        f, _ = bandit.choose(x, rng)
        bandit.update(f, x, float(rng.random() < truth[ctx][f]))
    assert bandit.choose(x_a, rng, thompson=False)[0] == 0
    assert bandit.choose(x_b, rng, thompson=False)[0] == 2
    assert bandit.m.shape == (3, CONTEXT_DIM)
