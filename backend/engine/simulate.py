"""Real-data-calibrated counterfactual simulations.

Everything the simulator knows about learners comes from the fitted global model: abilities are
drawn from N(mu_L1, Sigma), items carry their real HLR difficulties beta_i and forgetting slopes
lam_k, and outcomes follow the fitted IRT + forgetting likelihood. Only two ingredients are
*assumptions*, made explicit here and swept in the benchmark:

  * learning dynamics - the n-th practice item on skill k raises theta_k by
        learn_rate * g(success prob) * [log(1 + n) - log(n)]      (power law of practice)
    and transfers a fraction  transfer * corr(j, k)  of that to skill j. ``gain_shape='zpd'`` makes
    g peak at ~72.5% success (desirable difficulty, floor 0.25); ``'flat'`` makes every practice
    item equally useful (removes any built-in advantage for ZPD targeting). The HLR data itself
    shows only a tiny within-window practice effect (gamma ~ 0.015 logit per log-attempt over 12
    days), so learning speed is an explicit assumption here, not a fitted quantity.
  * the engine's practice-effect parameter gamma is set to the simulator's learn_rate, i.e. we
    assume the platform's periodic global refit has already learned how fast learners improve.
    ``engine_knows_learning=False`` keeps the real-data gamma instead (robustness check).
  * remediation-format effects for the format bandit (synthetic ground truth; the HLR data has no
    format information).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .learner import LearnerState
from .model import REF_RECALL_HOURS, GlobalModel, forgetting_feature, sigmoid
from .selector import CONTEXT_DIM, FORMATS, ExerciseSelector, FormatBandit, format_context

POLICIES = ("random", "weakest_skill", "hierarchical_ts_zpd")


@dataclass
class SimConfig:
    n_learners: int = 200
    n_sessions: int = 60
    exercises_per_session: int = 10
    candidates_per_skill: int = 12
    mastery_threshold: float = 0.95
    learn_rate: float = 0.6
    engine_knows_learning: bool = True
    transfer: float = 0.3
    gain_shape: str = "zpd"  # 'zpd' | 'flat'
    zpd_peak: float = 0.725
    zpd_width: float = 0.15
    gain_floor: float = 0.25
    session_gap_h: float = 24.0
    initial_gap_h: float = 48.0
    pt_share: float = 0.21  # real ES/PT mix of the HLR slice
    seed: int = 7


def _true_mastery(model: GlobalModel, theta: np.ndarray) -> np.ndarray:
    return 1.0 - sigmoid(model.calib + model.lam * forgetting_feature(REF_RECALL_HOURS) - theta)


def _gain(cfg: SimConfig, p_succ: float) -> float:
    if cfg.gain_shape == "flat":
        return 1.0
    return cfg.gain_floor + (1 - cfg.gain_floor) * float(np.exp(-((p_succ - cfg.zpd_peak) ** 2) / (2 * cfg.zpd_width**2)))


def simulate_policy(model: GlobalModel, policy: str, cfg: SimConfig) -> dict:
    """Run ``cfg.n_learners`` simulated learners under one policy. Learners, candidate pools and
    outcome noise use per-learner seeds shared across policies (paired comparison)."""
    K = model.K
    R = model.correlation()
    items_by_skill = [np.flatnonzero(model.item_skill == k) for k in range(K)]
    engine = model.with_sigma(model.Sigma)
    if cfg.engine_knows_learning:
        engine.gamma = np.full(K, cfg.learn_rate)
    selector = ExerciseSelector(engine, mastery_threshold=cfg.mastery_threshold)
    curves = np.zeros((cfg.n_learners, cfg.n_sessions + 1))
    mastery_curves = np.zeros((cfg.n_learners, cfg.n_sessions + 1))
    sessions_to_all = np.full(cfg.n_learners, np.nan)
    practice_on_mastered = 0
    total_practice = 0
    success_rates = []

    for u in range(cfg.n_learners):
        base = np.random.default_rng([cfg.seed, u])
        l1 = int(base.random() < cfg.pt_share)
        theta = base.multivariate_normal(model.mu[l1], model.Sigma)
        pool_rng = np.random.default_rng([cfg.seed, u, 1])
        out_rng = np.random.default_rng([cfg.seed, u, 2, POLICIES.index(policy)])
        pol_rng = np.random.default_rng([cfg.seed, u, 3, POLICIES.index(policy)])
        last_seen = np.full(model.n_items, -cfg.initial_gap_h)
        state = LearnerState.cold_start(engine, l1)
        n_prac = np.zeros(K)
        err_counts = np.zeros(K)
        att_counts = np.zeros(K)
        m0 = _true_mastery(model, theta)
        curves[u, 0] = np.mean(m0 >= cfg.mastery_threshold)
        mastery_curves[u, 0] = m0.mean()
        if curves[u, 0] == 1.0:
            sessions_to_all[u] = 0
        for s in range(cfg.n_sessions):
            cands = np.concatenate([pool_rng.choice(ix, min(cfg.candidates_per_skill, len(ix)), replace=False) for ix in items_by_skill if len(ix)])
            for j in range(cfg.exercises_per_session):
                now = s * cfg.session_gap_h + j / 60.0
                dt = now - last_seen[cands]
                if policy == "random":
                    pick = int(pol_rng.integers(len(cands)))
                elif policy == "weakest_skill":
                    est = (err_counts + 2.0) / (att_counts + 20.0)  # smoothed observed error rate
                    est = est + 1e-6 * pol_rng.random(K)
                    kk = int(np.argmax(est))
                    in_k = np.flatnonzero(model.item_skill[cands] == kk)
                    pick = int(pol_rng.choice(in_k))
                else:
                    sc = selector.score(state, cands, dt, pol_rng)
                    pick = int(np.argmax(sc["score"]))
                item = int(cands[pick])
                k = int(model.item_skill[item])
                a = float(model.offset(np.array([item]), np.array([dt[pick]]))[0])  # true theta already includes learning
                p_err = float(sigmoid(a - theta[k]))
                err = float(out_rng.random() < p_err)
                if np.isnan(sessions_to_all[u]):  # only count while the curriculum is unfinished
                    total_practice += 1
                    practice_on_mastered += int(_true_mastery(model, theta)[k] >= cfg.mastery_threshold)
                success_rates.append(1 - p_err)
                # learning dynamics (assumption, see module docstring)
                n_prac[k] += 1
                d = cfg.learn_rate * _gain(cfg, 1 - p_err) * (np.log1p(n_prac[k]) - np.log(n_prac[k]))
                theta = theta + cfg.transfer * R[:, k] * d
                theta[k] += d * (1 - cfg.transfer)
                last_seen[item] = now
                err_counts[k] += err
                att_counts[k] += 1
                if policy == "hierarchical_ts_zpd":
                    state.update_session(engine, np.array([item]), np.array([dt[pick]]), np.array([1.0]), np.array([err]), ts=now * 3600.0)
            mt = _true_mastery(model, theta)
            curves[u, s + 1] = np.mean(mt >= cfg.mastery_threshold)
            mastery_curves[u, s + 1] = mt.mean()
            if np.isnan(sessions_to_all[u]) and curves[u, s + 1] == 1.0:
                sessions_to_all[u] = s + 1
    reached = ~np.isnan(sessions_to_all)
    capped = np.where(reached, sessions_to_all, cfg.n_sessions + 1)

    def sessions_to(frac: float) -> np.ndarray:
        hit = curves >= frac - 1e-9
        return np.where(hit.any(axis=1), hit.argmax(axis=1), cfg.n_sessions + 1).astype(float)

    s50, s80 = sessions_to(0.5), sessions_to(0.8)
    return {
        "policy": policy,
        "sessions_to_50pct_mastered_median": float(np.median(s50)),
        "sessions_to_80pct_mastered_median": float(np.median(s80)),
        "sessions_to_80pct_mastered_mean_capped": float(s80.mean()),
        "_s80": s80.tolist(),
        "frac_skills_mastered_curve": curves.mean(axis=0).round(5).tolist(),
        "mean_true_mastery_curve": mastery_curves.mean(axis=0).round(5).tolist(),
        "sessions_to_all_mastered_median": float(np.median(capped)),
        "sessions_to_all_mastered_mean_capped": float(capped.mean()),
        "share_reaching_all_mastered": float(reached.mean()),
        "share_practice_on_already_mastered": practice_on_mastered / max(total_practice, 1),
        "mean_success_rate_during_practice": float(np.mean(success_rates)),
        "mean_true_mastery_after_20_sessions": float(mastery_curves[:, min(20, cfg.n_sessions)].mean()),
        "frac_skills_mastered_after_20_sessions": float(curves[:, min(20, cfg.n_sessions)].mean()),
        "_sessions_to_all": capped.tolist(),
    }


def run_policy_comparison(model: GlobalModel, cfg: SimConfig) -> dict:
    res = {p: simulate_policy(model, p, cfg) for p in POLICIES}
    base = np.array(res["random"]["_sessions_to_all"], dtype=float)
    base80 = np.array(res["random"]["_s80"], dtype=float)
    for p in POLICIES:
        arr = np.array(res[p].pop("_sessions_to_all"), dtype=float)
        arr80 = np.array(res[p].pop("_s80"), dtype=float)
        res[p]["paired_mean_sessions_saved_vs_random_all"] = float(np.mean(base - arr))
        res[p]["paired_mean_sessions_saved_vs_random_80pct"] = float(np.mean(base80 - arr80))
        res[p]["paired_share_faster_than_random_80pct"] = float(np.mean(arr80 < base80))
    return {"config": asdict(cfg), "policies": res}


# --------------------------------------------------------------------------- format bandit sim
@dataclass
class FormatSimConfig:
    n_rounds: int = 4000
    n_runs: int = 20
    pt_share: float = 0.21
    seed: int = 11


def _true_format_weights(rng: np.random.Generator) -> np.ndarray:
    """Synthetic ground truth: P(no recurrence | format, context) = sigmoid(w_f . x).
    Context x = [1, is_pt, low_mastery, fam_pronouns_det, fam_verbs, fam_vocab]."""
    w = np.zeros((len(FORMATS), CONTEXT_DIM))
    w[:, 0] = 0.3
    # error_spot: best for function words (baseline family); worse for low-mastery learners
    w[0] += [0.5, 0.0, -0.4, -0.3, -0.5, -0.4]
    # fill_blank: solid all-rounder, best for vocab
    w[1] += [0.2, 0.0, 0.1, 0.0, 0.0, 0.4]
    # mini_dialogue: best for verbs and low-mastery learners, and for PT learners on pronouns
    w[2] += [0.0, 0.2, 0.4, 0.3, 0.6, -0.2]
    return w + rng.normal(0, 0.15, w.shape)


def run_format_bandit_sim(model: GlobalModel, skill_freq: np.ndarray, cfg: FormatSimConfig) -> dict:
    policies = ("uniform_random", "non_contextual_ts", "contextual_ts")
    regret = {p: np.zeros((cfg.n_runs, cfg.n_rounds)) for p in policies}
    reward = {p: np.zeros(cfg.n_runs) for p in policies}
    prob = skill_freq / skill_freq.sum()
    for r in range(cfg.n_runs):
        truth = _true_format_weights(np.random.default_rng([cfg.seed, r]))
        ctx_rng = np.random.default_rng([cfg.seed, r, 1])
        l1s = (ctx_rng.random(cfg.n_rounds) < cfg.pt_share).astype(int)
        ks = ctx_rng.choice(len(prob), cfg.n_rounds, p=prob)
        thetas = model.mu[l1s, ks] + ctx_rng.standard_normal(cfg.n_rounds) * np.sqrt(np.diag(model.Sigma)[ks])
        mast = 1.0 - sigmoid(model.calib + model.lam[ks] * forgetting_feature(REF_RECALL_HOURS) - thetas)
        X = np.stack([format_context(int(l1s[t]), int(ks[t]), float(mast[t])) for t in range(cfg.n_rounds)])
        P_true = sigmoid(X @ truth.T)  # (T, F)
        best = P_true.max(axis=1)
        for p in policies:
            rng = np.random.default_rng([cfg.seed, r, 2, policies.index(p)])
            bandit = FormatBandit(dim=CONTEXT_DIM if p == "contextual_ts" else 1)
            tot = 0.0
            for t in range(cfg.n_rounds):
                if p == "uniform_random":
                    f = int(rng.integers(len(FORMATS)))
                else:
                    x = X[t] if p == "contextual_ts" else X[t, :1]
                    f, _ = bandit.choose(x, rng)
                y = float(rng.random() < P_true[t, f])
                if p != "uniform_random":
                    bandit.update(f, x, y)
                regret[p][r, t] = best[t] - P_true[t, f]
                tot += y
            reward[p][r] = tot / cfg.n_rounds
    checkpoints = np.unique(np.geomspace(10, cfg.n_rounds, 25).astype(int))
    out = {"config": asdict(cfg), "checkpoints": checkpoints.tolist(), "policies": {}}
    for p in policies:
        cum = np.cumsum(regret[p], axis=1).mean(axis=0)
        out["policies"][p] = {
            "cumulative_regret": cum[checkpoints - 1].round(3).tolist(),
            "final_cumulative_regret": float(cum[-1]),
            "mean_reward": float(reward[p].mean()),
            "last_1000_regret_per_round": float(regret[p][:, -1000:].mean()),
        }
    return out
