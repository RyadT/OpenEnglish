#!/usr/bin/env python
"""Strict zero-leakage benchmark suite for the Adaptive Learner Intelligence Engine.

Protocol
  * Learners are split by a salted hash of their id: 70% train (global fit), 10% validation
    (hyper-parameters), 20% test (reported numbers). No event of a validation or test learner ever
    reaches the population layer (priors, covariance, item difficulties, forgetting/practice slopes,
    calibration intercept).
  * Test learners are scored prequentially: each session is predicted with the state from before
    the session, then absorbed. Rows sharing a timestamp never inform each other.
  * Temporal-forward check: population fitted only on train-learner events before day 6; scored on
    test learners who first appear after day 6 (the model is frozen before they arrive).
  * Flywheel: the population layer is refit on 25 -> 28k training learners; the same fixed test
    cohort is scored at cold start.

Usage:  uv run python scripts/run_benchmarks.py [--quick]
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.engine.baselines import fit_pfa_tuned  # noqa: E402
from backend.engine.data import Events, load_dataset, split_users  # noqa: E402
from backend.engine.evaluate import (  # noqa: E402
    SessionStructure,
    predict_global_only,
    predict_individual_only,
    prequential_filter,
    session_structure,
)
from backend.engine.fit import FitConfig, calibrate_by_replay, calibrate_global_only, fit_global  # noqa: E402
from backend.engine.metrics import all_metrics, log_loss, reliability_curve, weighted_auc  # noqa: E402
from backend.engine.model import GlobalModel  # noqa: E402
from backend.engine.simulate import FormatSimConfig, SimConfig, run_format_bandit_sim, run_policy_comparison  # noqa: E402
from backend.engine.skills import L1S, SKILL_LABELS, SKILLS  # noqa: E402

OUT = ROOT / "results" / "benchmarks"
MODELS = ROOT / "models"
ABLATIONS = ("global_only", "individual_only", "hierarchical_independent", "hierarchical_correlated")
# External baseline: PFA-style logistic regression on past right/wrong counts (backend/engine/baselines.py).
EXTERNAL = "logistic_pfa"
PFA_GRID = (0.01, 0.1, 1.0, 10.0)  # inverse L2 strength, chosen on validation learners
REPORTED = ("global_only", "individual_only", "hierarchical_independent", EXTERNAL, "hierarchical_correlated")

# n = 1 + number of the learner's events the model had absorbed when it scored the row.
BUCKETS = {
    "cold_n1_5": (0, 4),
    "cold_n6_15": (5, 14),
    "mid_n16_50": (15, 49),
    "warm_n51_plus": (50, 10**12),
    "first_session_only": (0, 0),
    "cold_after_first_contact": (1, 14),
    "all": (0, 10**12),
}
CURVE_BINS = [(0, 0), (1, 2), (3, 5), (6, 10), (11, 20), (21, 50), (51, 100), (101, 200), (201, 500), (501, 10**12)]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def configure(model: GlobalModel, alpha: float, tau2: float, kappa: float, diagonal: bool) -> GlobalModel:
    m = model.diagonal() if diagonal else (model.shrink_correlation(alpha) if alpha > 0 else model.with_sigma(model.Sigma))
    m.tau2, m.kappa = float(tau2), float(kappa)
    return m


def tune(base: GlobalModel, pool: Events, valid: Events, grid: dict, label: str) -> tuple[dict, list]:
    """Pick (alpha, tau2, kappa) by prequential log-loss on validation learners."""
    st = session_structure(valid)
    rows = []
    for diagonal in (False, True):
        alphas = [0.0] if diagonal else grid["alpha"]
        for alpha, tau2, kappa in itertools.product(alphas, grid["tau2"], grid["kappa"]):
            m = calibrate_by_replay(configure(base, alpha, tau2, kappa, diagonal), pool)
            p = prequential_filter(m, valid, st)
            rows.append({
                "structure": "diagonal" if diagonal else "full",
                "alpha": alpha, "tau2": tau2, "kappa": kappa, "calib": m.calib,
                "valid_logloss": log_loss(p, valid.n, valid.e),
                "valid_auc": weighted_auc(p, valid.n, valid.e),
            })
            log(f"  [{label}] {rows[-1]['structure']:8s} alpha={alpha} tau2={tau2} kappa={kappa} -> logloss {rows[-1]['valid_logloss']:.5f} auc {rows[-1]['valid_auc']:.4f}")
    best = {}
    for s in ("full", "diagonal"):
        cand = [r for r in rows if r["structure"] == s]
        best[s] = dict(min(cand, key=lambda r: r["valid_logloss"]))
        best[s]["tau2_at_grid_edge"] = best[s]["tau2"] in (min(grid["tau2"]), max(grid["tau2"]))
        if best[s]["tau2_at_grid_edge"] and len(grid["tau2"]) > 1:
            log(f"  WARNING [{label}] {s}: selected tau2={best[s]['tau2']} is at the edge of the grid")
    return best, rows


def build_models(base: GlobalModel, best: dict, pool: Events) -> dict[str, GlobalModel]:
    b = best["full"]
    corr = calibrate_by_replay(configure(base, b["alpha"], b["tau2"], b["kappa"], False), pool)
    d = best["diagonal"]
    diag = calibrate_by_replay(configure(base, 0.0, d["tau2"], d["kappa"], True), pool)
    glob = calibrate_global_only(configure(base, b["alpha"], b["tau2"], b["kappa"], False), pool)
    return {"hierarchical_correlated": corr, "hierarchical_independent": diag, "global_only": glob}


def predict_all(models: dict[str, GlobalModel], ev: Events, st: SessionStructure) -> dict[str, np.ndarray]:
    return {
        "global_only": predict_global_only(models["global_only"], ev),
        "individual_only": predict_individual_only(ev, st, 1.0, 1.0),
        "hierarchical_independent": prequential_filter(models["hierarchical_independent"], ev, st),
        "hierarchical_correlated": prequential_filter(models["hierarchical_correlated"], ev, st),
    }


def _row_ll(p: np.ndarray, ev: Events) -> np.ndarray:
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return -(ev.e * np.log(p) + (ev.n - ev.e) * np.log1p(-p))


def evaluate_predictions(preds: dict, ev: Events, st: SessionStructure, n_boot: int = 1000, seed: int = 0, detailed: bool = True) -> dict:
    out: dict = {"buckets": {}, "bucket_definition": "n = 1 + learner events absorbed before the row's session; ranges below are on that n-1"}
    U = len(st.users)
    rng = np.random.default_rng(seed)
    W = rng.poisson(1.0, size=(n_boot, U)).astype(np.float32)  # Poisson bootstrap over learners (paired)
    row_ll = {k: _row_ll(p, ev) for k, p in preds.items()}
    for name, (lo, hi) in BUCKETS.items():
        s = (st.n_prior >= lo) & (st.n_prior <= hi)
        if not s.any():
            continue
        res = {k: all_metrics(p[s], ev.n[s], ev.e[s]) for k, p in preds.items()}
        res["_n_learners"] = int(len(np.unique(st.inv[s])))
        A = np.bincount(st.inv[s], weights=ev.n[s], minlength=U)
        L = {k: np.bincount(st.inv[s], weights=row_ll[k][s], minlength=U) for k in preds}
        ci = {}
        pairs = [("hierarchical_correlated", "global_only"), ("hierarchical_correlated", "hierarchical_independent"),
                 ("hierarchical_correlated", "individual_only"), ("hierarchical_independent", "global_only")]
        if EXTERNAL in preds:
            pairs.append(("hierarchical_correlated", EXTERNAL))
        for a, b in pairs:
            diff = (W @ (L[b] - L[a])) / (W @ A)  # positive = a has lower log-loss than b
            rel = diff / ((W @ L[b]) / (W @ A))
            ci[f"{a}_vs_{b}"] = {
                "logloss_reduction": float((L[b] - L[a]).sum() / A.sum()),
                "logloss_reduction_ci95": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))],
                "relative_reduction_pct": float(100 * (L[b] - L[a]).sum() / L[b].sum()),
                "relative_reduction_pct_ci95": [float(100 * np.percentile(rel, 2.5)), float(100 * np.percentile(rel, 97.5))],
                "p_value_one_sided": float(np.mean(diff <= 0)),
            }
        res["_paired_bootstrap"] = ci
        out["buckets"][name] = res
    if not detailed:
        return out
    # learning curve over absorbed history
    curve = []
    for lo, hi in CURVE_BINS:
        s = (st.n_prior >= lo) & (st.n_prior <= hi)
        if s.sum() < 200:
            continue
        curve.append({"n_prior_lo": lo, "n_prior_hi": hi if hi < 10**12 else None, "rows": int(s.sum()),
                      **{k: {"logloss": log_loss(p[s], ev.n[s], ev.e[s]), "auc": weighted_auc(p[s], ev.n[s], ev.e[s])} for k, p in preds.items()}})
    out["learning_curve"] = curve
    # by session index
    sess = []
    for r in list(range(10)) + [10, 20]:
        s = (st.row_rank == r) if r < 10 else ((st.row_rank >= r) & (st.row_rank < (20 if r == 10 else 10**9)))
        if s.sum() < 200:
            continue
        sess.append({"session": r + 1 if r < 10 else ("11-20" if r == 10 else "21+"), "rows": int(s.sum()),
                     **{k: {"logloss": log_loss(p[s], ev.n[s], ev.e[s]), "auc": weighted_auc(p[s], ev.n[s], ev.e[s])} for k, p in preds.items()}})
    out["by_session_index"] = sess
    out["reliability"] = {k: reliability_curve(p, ev.n, ev.e) for k, p in preds.items()}
    out["by_l1"] = {}
    for j, l1 in enumerate(L1S):
        s = ev.l1 == j
        out["by_l1"][l1] = {k: all_metrics(p[s], ev.n[s], ev.e[s]) for k, p in preds.items()}
    return out


def flywheel(train_users: np.ndarray, ds, tr: Events, te: Events, best: dict, sizes: list, seeds: dict, fit_iters: int) -> dict:
    st_te = session_structure(te)
    cold = st_te.n_prior <= 9  # n <= 10
    indiv = predict_individual_only(te, st_te)
    results = []
    for N in sizes:
        for sd in range(seeds.get(N, 1)):
            t0 = time.time()
            if N >= len(train_users):
                pool_users = train_users
            else:
                pool_users = np.random.default_rng([2026, N, sd]).choice(train_users, N, replace=False)
            mask = np.zeros(ds.n_users, dtype=bool)
            mask[pool_users] = True
            pool = tr.take(np.flatnonzero(mask[tr.user]))
            base, _ = fit_global(pool, ds.user_l1, ds.item_skill, FitConfig(n_iter=fit_iters))
            models = build_models(base, best, pool)
            preds = predict_all(models, te, st_te)
            preds["individual_only"] = indiv
            row = {"n_learners": int(len(pool_users)), "seed": sd, "n_events": int(len(pool)), "fit_seconds": round(time.time() - t0, 1)}
            for k, p in preds.items():
                row[k] = {
                    "cold_logloss": log_loss(p[cold], te.n[cold], te.e[cold]),
                    "cold_auc": weighted_auc(p[cold], te.n[cold], te.e[cold]),
                    "all_logloss": log_loss(p, te.n, te.e),
                    "all_auc": weighted_auc(p, te.n, te.e),
                }
            results.append(row)
            log(f"  flywheel N={N:>6} seed={sd}: cold logloss corr={row['hierarchical_correlated']['cold_logloss']:.4f} "
                f"indep={row['hierarchical_independent']['cold_logloss']:.4f} global={row['global_only']['cold_logloss']:.4f} "
                f"| cold auc corr={row['hierarchical_correlated']['cold_auc']:.4f} ({row['fit_seconds']}s)")
    summary = []
    for N in sorted({r["n_learners"] for r in results}):
        rs = [r for r in results if r["n_learners"] == N]
        agg = {"n_learners": N, "n_seeds": len(rs)}
        for k in ABLATIONS:
            for met in ("cold_logloss", "cold_auc", "all_logloss", "all_auc"):
                v = np.array([r[k][met] for r in rs])
                agg.setdefault(k, {})[met] = float(v.mean())
                agg[k][met + "_sd"] = float(v.std(ddof=1)) if len(v) > 1 else 0.0
        summary.append(agg)
    return {"test_cohort_learners": int(len(st_te.users)), "cold_definition": "rows scored with <= 9 absorbed events (n <= 10)",
            "cold_rows": int(cold.sum()), "runs": results, "summary": summary}


def demo_learners(ds, te: Events, st: SessionStructure, per_cell: int = 6) -> list[dict]:
    n_sess = np.bincount(st.sess_user, minlength=len(st.users))
    rows = np.bincount(st.inv, minlength=len(st.users))
    out = []
    rng = np.random.default_rng(3)
    for j, l1 in enumerate(L1S):
        for lo, hi, tag in [(3, 6, "short"), (7, 15, "medium"), (16, 60, "long")]:
            idx = np.flatnonzero((n_sess >= lo) & (n_sess <= hi) & (ds.user_l1[st.users] == j) & (rows <= 600))
            for u in rng.choice(idx, min(per_cell, len(idx)), replace=False):
                gu = int(st.users[u])
                out.append({"user_id": str(ds.users["user_id"].iloc[gu]), "l1": l1, "sessions": int(n_sess[u]), "events": int(rows[u]), "history_tag": tag})
    return out


def export_demo_artifacts(ds, demo: list[dict]) -> None:
    """Write the small files the API needs (item table + the demo learners' raw events) into
    models/, so the app and API tests run from a fresh clone without the gitignored HLR data."""
    ds.items.to_parquet(MODELS / "items.parquet", index=False)
    uid_to_idx = dict(zip(ds.users["user_id"], range(len(ds.users))))
    keep = np.zeros(ds.n_users, dtype=bool)
    keep[[uid_to_idx[d["user_id"]] for d in demo]] = True
    ev = ds.events.take(np.flatnonzero(keep[ds.events.user]))  # keeps (user, ts) order
    pd.DataFrame({
        "user_id": ds.users["user_id"].to_numpy()[ev.user],
        "ts": ev.ts,
        "item": ev.item,
        "delta_s": np.rint(ev.delta_h * 3600.0).astype(np.int64),
        "n": ev.n.astype(np.int16),
        "c": (ev.n - ev.e).astype(np.int16),
    }).to_parquet(MODELS / "demo_learner_events.parquet", index=False)


def fmt(x: float, nd: int = 4) -> str:
    return f"{x:.{nd}f}"


def simulation_reading_notes(sims: dict) -> list[str]:
    """Plain statement of what the policy simulation does and does not show, with numbers from the run."""
    try:
        d = sims["default (ZPD gains, transfer 0.3)"]["policies"]
        f = sims["flat gains, transfer 0.3"]["policies"]
        z = sims["ZPD gains, no transfer"]["policies"]
    except KeyError:
        return []
    cap = sims["default (ZPD gains, transfer 0.3)"]["config"]["n_sessions"] + 1
    ts, rnd, wk = "hierarchical_ts_zpd", "random", "weakest_skill"
    out = ["", "How to read this: the simulation shows the policy behaves as designed, not that it beats the alternatives. "
           f"The default scenario ({d[ts]['sessions_to_80pct_mastered_median']:.1f} sessions to master 80% of skills vs "
           f"{d[rnd]['sessions_to_80pct_mastered_median']:.1f} for random) assumes learning gains peak at the same ~72.5% success rate the policy targets, "
           "and gives the engine the true learning rate. With flat gains the advantage mostly disappears: "
           f"{f[ts]['sessions_to_80pct_mastered_median']:.1f} vs {f[rnd]['sessions_to_80pct_mastered_median']:.1f} sessions to 80% mastered "
           f"({f[ts]['sessions_to_all_mastered_median']:.1f} vs {f[rnd]['sessions_to_all_mastered_median']:.1f} to master every skill), and "
           f"{100 * f[ts]['paired_share_faster_than_random_80pct']:.0f}% of paired learners finish faster than random. "
           f"Under the default assumptions the policy still spends {100 * d[ts]['share_practice_on_already_mastered']:.0f}% of practice on "
           f"skills that are already mastered (random {100 * d[rnd]['share_practice_on_already_mastered']:.0f}%, "
           f"weakest-skill {100 * d[wk]['share_practice_on_already_mastered']:.0f}%)."]
    if all(z[p]["sessions_to_80pct_mastered_median"] >= cap for p in z):
        out[-1] += (f" Without cross-skill transfer, no policy's median learner reaches 80% mastered within {cap - 1} sessions, "
                    "so those rows say little.")
    out[-1] += " Only a live A/B test can show whether the policy helps real learners."
    return out


def write_markdown(summary: dict, ablation: dict, temporal: dict, fly: dict, sims: dict, fmt_sim: dict, hp: dict) -> str:
    L = ["# Benchmark report: Adaptive Learner Intelligence Engine", ""]
    L += [f"Data: Duolingo HLR traces, English learners with Spanish/Portuguese L1 ({summary['data']['events']:,} events, {summary['data']['learners']:,} learners).",
          f"Split by learner: {summary['split']['train']:,} train / {summary['split']['valid']:,} validation / {summary['split']['test']:,} test. "
          "Test learners never touch the population fit, tuning or calibration; every row is scored with pre-session state only.", ""]
    L += ["## 1. Ablation on held-out test learners (prequential)", "",
          "Attempt-level log-loss (lower is better) / ROC-AUC. n = position in the learner's stream as seen by the model. "
          "`logistic (PFA)` is an external baseline: a logistic regression on item, L1 x skill, forgetting and the learner's past "
          "right/wrong counts per skill and overall (Performance Factors Analysis style, backend/engine/baselines.py), fitted on "
          "training learners with its L2 strength chosen on validation learners and scored with the same session-by-session protocol.", "",
          "| bucket | rows | global_only | individual_only | hier. independent | logistic (PFA) | **hier. correlated** | corr vs global (95% CI) |",
          "|---|---|---|---|---|---|---|---|"]
    for b in ["first_session_only", "cold_n1_5", "cold_n6_15", "cold_after_first_contact", "mid_n16_50", "warm_n51_plus", "all"]:
        r = ablation["buckets"][b]
        ci = r["_paired_bootstrap"]["hierarchical_correlated_vs_global_only"]
        cells = [f"{fmt(r[k]['logloss'])} / {fmt(r[k]['auc'], 3)}" if k in r else "-" for k in REPORTED]
        cells[-1] = f"**{cells[-1]}**"
        L.append(f"| {b} | {r['global_only']['rows']:,} | " + " | ".join(cells) +
                 f" | {ci['relative_reduction_pct']:+.2f}% [{ci['relative_reduction_pct_ci95'][0]:+.2f}, {ci['relative_reduction_pct_ci95'][1]:+.2f}] |")
    allb = ablation["buckets"]["all"]
    shown = [k for k in REPORTED if k in allb]
    L += ["", "Why n=1-5 shows identical pooled models: the model scores a whole session with pre-session state and first sessions "
          "average ~8 rows, so almost every row in that bucket is a first-session row where every pooled model *is* the L1 cohort prior "
          "and ties with global_only by construction. individual_only uses a flat Beta(1,1) prior, i.e. it starts from a 50% error guess "
          "when the real rate is about 10%: it is a no-pooling lower bound, not a serious competitor. `cold_after_first_contact` "
          "(1 <= absorbed events <= 14) isolates the rows where personalisation can act.", "",
          "\"Cold\" means cold to the model, not new to English: HLR traces are review sessions of words Duolingo had already taught, "
          "so these learners have history the model never sees (pre-window counts are deliberately not used). How the cohort prior "
          "works for genuinely new learners is not tested here.", "",
          "Error lift in the top-10% riskiest attempts (all test rows): " + ", ".join(f"{k} {allb[k]['lift_top10']:.2f}x" for k in shown), ""]
    L += ["", "Cross-skill transfer (correlated vs independent), paired bootstrap over learners:", ""]
    L += ["| bucket | log-loss reduction | 95% CI | AUC indep -> corr |", "|---|---|---|---|"]
    for b in ["cold_n1_5", "cold_n6_15", "cold_after_first_contact", "mid_n16_50", "warm_n51_plus", "all"]:
        r = ablation["buckets"][b]
        ci = r["_paired_bootstrap"]["hierarchical_correlated_vs_hierarchical_independent"]
        L.append(f"| {b} | {ci['relative_reduction_pct']:+.2f}% | [{ci['relative_reduction_pct_ci95'][0]:+.2f}, {ci['relative_reduction_pct_ci95'][1]:+.2f}] | "
                 f"{fmt(r['hierarchical_independent']['auc'], 4)} -> {fmt(r['hierarchical_correlated']['auc'], 4)} |")
    L += ["", "Calibration (ECE, adaptive bins) on all test rows: " + ", ".join(f"{k} {allb[k]['ece']:.4f}" for k in shown), ""]
    pair = f"hierarchical_correlated_vs_{EXTERNAL}"
    if pair in allb["_paired_bootstrap"]:
        L += ["Hierarchical correlated vs the logistic (PFA) baseline, paired bootstrap over learners:", "",
              "| bucket | log-loss reduction | 95% CI | AUC logistic -> corr | top-10% lift logistic -> corr |", "|---|---|---|---|---|"]
        for b in ["cold_n1_5", "cold_after_first_contact", "mid_n16_50", "warm_n51_plus", "all"]:
            r = ablation["buckets"][b]
            ci = r["_paired_bootstrap"][pair]
            L.append(f"| {b} | {ci['relative_reduction_pct']:+.2f}% | [{ci['relative_reduction_pct_ci95'][0]:+.2f}, {ci['relative_reduction_pct_ci95'][1]:+.2f}] | "
                     f"{fmt(r[EXTERNAL]['auc'], 4)} -> {fmt(r['hierarchical_correlated']['auc'], 4)} | "
                     f"{r[EXTERNAL]['lift_top10']:.2f}x -> {r['hierarchical_correlated']['lift_top10']:.2f}x |")
        L += ["", "For scale: Settles & Meeder (2016, Table 2) report AUC 0.538 for HLR and 0.542 for Leitner on the full HLR dataset. "
              "Their setup differs (all language pairs, a time-based 90/10 split, session recall rate as the target, and the pre-window "
              "history counts left out here), so the numbers are not directly comparable; they mainly show that AUCs in this range are "
              "normal for this data, where about 90% of answers are correct.", ""]
    L += ["## 2. Temporal-forward robustness (model frozen at day 6, learners arriving afterwards)", "",
          "| bucket | rows | global_only | individual_only | hier. independent | logistic (PFA) | **hier. correlated** |", "|---|---|---|---|---|---|---|"]
    for b in ["cold_n1_5", "cold_after_first_contact", "mid_n16_50", "warm_n51_plus", "all"]:
        r = temporal["ablation"]["buckets"].get(b)
        if r is None:
            continue
        L.append(f"| {b} | {r['global_only']['rows']:,} | " + " | ".join(f"{fmt(r[k]['logloss'])} / {fmt(r[k]['auc'], 3)}" if k in r else "-" for k in REPORTED) + " |")
    L += ["", "## 3. Platform flywheel: cold-start (n <= 10) on a fixed test cohort as the training pool grows", "",
          "| training learners | global_only | hier. independent | **hier. correlated** | corr AUC |", "|---|---|---|---|---|"]
    for row in fly["summary"]:
        hc, k = row["hierarchical_correlated"], row["n_seeds"]
        sd = "" if k < 2 else " ± <0.0001" if hc["cold_logloss_sd"] < 5e-5 else f" ± {fmt(hc['cold_logloss_sd'])}"
        L.append(f"| {row['n_learners']:,} ({k} seed{'s' if k > 1 else ''}) | {fmt(row['global_only']['cold_logloss'])} | {fmt(row['hierarchical_independent']['cold_logloss'])} | "
                 f"**{fmt(hc['cold_logloss'])}**{sd} | {fmt(hc['cold_auc'], 4)} |")
    ind = fly["summary"][0]["individual_only"]["cold_logloss"]
    L += [f"| (individual_only, no pooling) | {fmt(ind)} | | | |", "",
          "± is the standard deviation across seeds (random draws of the training pool); single-seed rows have none.", ""]
    L += ["## 4. Counterfactual policy simulation (real-data-calibrated)", "",
          "Learners drawn from the fitted N(mu_L1, Sigma); real item difficulties, forgetting slopes and calibration. "
          "Learning dynamics are an explicit assumption (see backend/engine/simulate.py).", "",
          "| scenario | policy | sessions to 50% skills mastered | to 80% | all mastered (median, cap=61) | reached all | skills mastered @ session 20 | practice on already-mastered (before finishing) | paired: faster than random (80%) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for name, res in sims.items():
        for p, v in res["policies"].items():
            L.append(f"| {name} | {p} | {v['sessions_to_50pct_mastered_median']:.1f} | {v['sessions_to_80pct_mastered_median']:.1f} | {v['sessions_to_all_mastered_median']:.1f} | "
                     f"{100 * v['share_reaching_all_mastered']:.0f}% | {100 * v['frac_skills_mastered_after_20_sessions']:.0f}% | {100 * v['share_practice_on_already_mastered']:.0f}% | {100 * v['paired_share_faster_than_random_80pct']:.0f}% |")
    L += simulation_reading_notes(sims)
    L += ["", "Remediation-format bandit (synthetic format effects; real L1/skill/mastery context mix):", "",
          "| policy | mean reward (no recurrence) | cumulative regret | regret/round, last 1000 |", "|---|---|---|---|"]
    for p, v in fmt_sim["policies"].items():
        L.append(f"| {p} | {v['mean_reward']:.3f} | {v['final_cumulative_regret']:.1f} | {v['last_1000_regret_per_round']:.4f} |")
    L += ["", "## 5. Selected hyper-parameters (validation learners only)", "",
          f"- full Sigma: correlation shrinkage alpha={hp['full']['alpha']}, session overdispersion tau2={hp['full']['tau2']}, drift kappa={hp['full']['kappa']}",
          f"- diagonal Sigma: tau2={hp['diagonal']['tau2']}, kappa={hp['diagonal']['kappa']}",
          "- tau2 grid 1-12 and correlation-shrinkage grid 0-0.5; selected values are interior unless noted in hyperparameter_search.json",
          "- global_only has its own calibration intercept (fitted on the training pool), since it carries no practice term", ""]
    return "\n".join(L)


def run_simulations(corr_model: GlobalModel, tr_skill_freq: np.ndarray, quick: bool) -> tuple[dict, dict]:
    log("counterfactual policy simulation")
    nl = 40 if quick else 150
    scenarios = {
        "default (ZPD gains, transfer 0.3)": SimConfig(n_learners=nl),
        "ZPD gains, no transfer": SimConfig(n_learners=nl, transfer=0.0),
        "flat gains, transfer 0.3": SimConfig(n_learners=nl, gain_shape="flat"),
        "flat gains, no transfer": SimConfig(n_learners=nl, gain_shape="flat", transfer=0.0),
        "default, engine unaware of learning": SimConfig(n_learners=nl, engine_knows_learning=False),
    }
    sims = {}
    for name, cfg in scenarios.items():
        t0 = time.time()
        sims[name] = run_policy_comparison(corr_model, cfg)
        v = sims[name]["policies"]
        log(f"  {name}: s80 random={v['random']['sessions_to_80pct_mastered_median']} weakest={v['weakest_skill']['sessions_to_80pct_mastered_median']} "
            f"ts_zpd={v['hierarchical_ts_zpd']['sessions_to_80pct_mastered_median']} ({time.time() - t0:.0f}s)")
    log("format bandit simulation")
    fmt_sim = run_format_bandit_sim(corr_model, tr_skill_freq, FormatSimConfig(n_runs=4 if quick else 20))
    return sims, fmt_sim


def run_sims_only(quick: bool) -> None:
    model = GlobalModel.load(MODELS / "global_model")
    ds = load_dataset()
    split = split_users(ds.users)
    tr = ds.subset_users(split == 0)
    sims, fmt_sim = run_simulations(model, np.bincount(tr.skill.astype(int), weights=tr.n, minlength=len(SKILLS)), quick)
    (OUT / "policy_simulation.json").write_text(json.dumps(sims, indent=2, default=float))
    (OUT / "format_bandit_simulation.json").write_text(json.dumps(fmt_sim, indent=2, default=float))
    load = lambda n: json.loads((OUT / n).read_text())  # noqa: E731
    summary = load("summary.json")
    (ROOT / "results" / "BENCHMARKS.md").write_text(
        write_markdown(summary, load("ablation_test.json"), load("temporal_forward.json"), load("flywheel.json"), sims, fmt_sim, summary["model"]["selected"]))
    log("simulations and report rewritten")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="smaller grid, fewer flywheel seeds, smaller simulations")
    ap.add_argument("--skip-sims", action="store_true")
    ap.add_argument("--sims-only", action="store_true", help="re-run simulations with the saved model and rewrite the report")
    ap.add_argument("--export-demo-only", action="store_true", help="rewrite the API's demo data in models/ from models/demo_learners.json")
    args = ap.parse_args()
    if args.sims_only:
        run_sims_only(args.quick)
        return
    if args.export_demo_only:
        export_demo_artifacts(load_dataset(), json.loads((MODELS / "demo_learners.json").read_text()))
        log("wrote models/items.parquet and models/demo_learner_events.parquet")
        return
    T0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)

    log("loading data")
    ds = load_dataset()
    split = split_users(ds.users)
    tr, va, te = (ds.subset_users(split == s) for s in (0, 1, 2))
    train_users = np.flatnonzero(split == 0)
    sets = [set(np.unique(x.user).tolist()) for x in (tr, va, te)]
    assert not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2]), "learner leakage between splits"
    log(f"split: train {len(sets[0])} / valid {len(sets[1])} / test {len(sets[2])} learners; events {len(tr)} / {len(va)} / {len(te)}")

    # ---- 1. population layer on training learners only
    log("fitting population layer (empirical Bayes, Laplace-EM) on training learners")
    base, _ = fit_global(tr, ds.user_l1, ds.item_skill, FitConfig(verbose=True))
    assert set(np.unique(tr.user).tolist()).isdisjoint(sets[2])

    # ---- 2. hyper-parameters on validation learners
    grid = {"alpha": [0.0, 0.3, 0.5], "tau2": [1.0, 2.0, 4.0, 6.0, 8.0, 12.0], "kappa": [0.0, 0.01]}
    if args.quick:
        grid = {"alpha": [0.3], "tau2": [2.0], "kappa": [0.0]}
    log("tuning on validation learners")
    best, hp_rows = tune(base, tr, va, grid, "main")
    models = build_models(base, best, tr)
    log(f"selected full: {best['full']}  diagonal: {best['diagonal']}")

    # ---- 3. ablation on test learners
    log("prequential evaluation on held-out test learners")
    st_te = session_structure(te)
    preds = predict_all(models, te, st_te)
    log("external baseline: PFA-style logistic regression (fit on training learners, L2 chosen on validation learners)")
    pfa, pfa_rows = fit_pfa_tuned(tr, va, ds.n_items, PFA_GRID)
    log(f"  selected C={pfa.C}: " + ", ".join(f"C={r['C']} valid logloss {r['valid_logloss']:.5f}" for r in pfa_rows))
    preds[EXTERNAL] = pfa.predict(te, st_te)
    ablation = evaluate_predictions(preds, te, st_te)
    for b in ["first_session_only", "cold_n1_5", "cold_n6_15", "cold_after_first_contact", "mid_n16_50", "warm_n51_plus", "all"]:
        r = ablation["buckets"][b]
        log(f"  {b:26s} " + "  ".join(f"{k[:12]}={r[k]['logloss']:.4f}/{r[k]['auc']:.3f}" for k in REPORTED))

    # ---- 4. temporal-forward robustness
    log("temporal-forward robustness check")
    t_cut = int(ds.events.ts.min() + 6 * 86400)
    tr_pre = tr.take(np.flatnonzero(tr.ts < t_cut))
    va_pre = va.take(np.flatnonzero(va.ts < t_cut))
    first_ts = np.full(ds.n_users, np.iinfo(np.int64).max)
    np.minimum.at(first_ts, te.user, te.ts)
    late = first_ts >= t_cut
    te_late = te.take(np.flatnonzero(late[te.user]))
    base_pre, _ = fit_global(tr_pre, ds.user_l1, ds.item_skill, FitConfig())
    tgrid = grid if args.quick else {"alpha": [0.0, 0.3, 0.5], "tau2": [1.0, 2.0, 4.0, 6.0, 8.0, 12.0], "kappa": [0.0]}
    best_pre, hp_pre = tune(base_pre, tr_pre, va_pre, tgrid, "temporal")
    models_pre = build_models(base_pre, best_pre, tr_pre)
    st_late = session_structure(te_late)
    pfa_pre, pfa_pre_rows = fit_pfa_tuned(tr_pre, va_pre, ds.n_items, PFA_GRID)
    preds_late = predict_all(models_pre, te_late, st_late)
    preds_late[EXTERNAL] = pfa_pre.predict(te_late, st_late)
    temporal = {
        "t_cut_unix": t_cut,
        "train_events_before_cut": int(len(tr_pre)),
        "train_learners_before_cut": int(len(np.unique(tr_pre.user))),
        "test_learners_arriving_after_cut": int(len(st_late.users)),
        "test_events": int(len(te_late)),
        "selected": best_pre,
        "ablation": evaluate_predictions(preds_late, te_late, st_late, detailed=False),
    }
    for b in ["cold_n1_5", "cold_after_first_contact", "all"]:
        r = temporal["ablation"]["buckets"][b]
        log(f"  [temporal] {b:26s} " + "  ".join(f"{k[:12]}={r[k]['logloss']:.4f}/{r[k]['auc']:.3f}" for k in REPORTED))

    # ---- 5. flywheel
    log("platform flywheel experiment")
    sizes = [25, 100, 500, 2000, 10000, len(train_users)]
    seeds = {25: 5, 100: 5, 500: 3, 2000: 2, 10000: 1}
    if args.quick:
        sizes, seeds = [25, 500, 2000], {25: 2, 500: 1, 2000: 1}
    fly = flywheel(train_users, ds, tr, te, best, sizes, seeds, fit_iters=25)

    # ---- 6. counterfactual simulations
    corr_model = models["hierarchical_correlated"]
    sims, fmt_sim = {}, {"policies": {}}
    if not args.skip_sims:
        sims, fmt_sim = run_simulations(corr_model, np.bincount(tr.skill.astype(int), weights=tr.n, minlength=len(SKILLS)), args.quick)

    # ---- 7. persist
    log("saving artifacts")
    corr_model.meta.update({"tuning": best["full"], "split": "train learners only (70%)", "role": "production model"})
    corr_model.save(MODELS / "global_model", items_table=ds.items)
    models["hierarchical_independent"].meta.update({"tuning": best["diagonal"], "role": "ablation: no cross-skill transfer"})
    models["hierarchical_independent"].save(MODELS / "global_model_independent")
    models["global_only"].save(MODELS / "global_model_prior_only")
    demo = demo_learners(ds, te, st_te)
    (MODELS / "demo_learners.json").write_text(json.dumps(demo, indent=2))
    export_demo_artifacts(ds, demo)

    summary = {
        "data": {"events": int(len(ds.events)), "learners": int(ds.n_users), "items": int(ds.n_items), "skills": len(SKILLS)},
        "split": {"train": len(sets[0]), "valid": len(sets[1]), "test": len(sets[2]), "method": "md5(salt + user_id) % 100: <20 test, 20-29 valid, else train"},
        "leakage_checks": {
            "learner_sets_disjoint": True,
            "population_fit_learners": int(base.meta["n_train_learners"]),
            "test_learners_in_population_fit": 0,
            "calibration": "prequential replay of training learners only",
            "hyperparameters": "validation learners only",
            "scoring": "session-level predict-then-update; within-session rows never inform each other",
            "pre_window_history_features": "not used (history_seen/history_correct predate the window and would leak warm information into cold start)",
        },
        "model": {
            "skills": list(SKILLS),
            "skill_labels": SKILL_LABELS,
            "selected": best,
            "logistic_pfa_C": {"main": pfa.C, "temporal": pfa_pre.C},
            "calib": corr_model.calib,
            "lam": corr_model.lam.tolist(),
            "gamma": corr_model.gamma.tolist(),
            "sigma_beta": base.meta["sigma_beta"],
            "em_iterations": base.meta["em_iterations"],
        },
        "runtime_seconds": round(time.time() - T0, 1),
    }
    files = {
        "summary.json": summary,
        "ablation_test.json": ablation,
        "temporal_forward.json": temporal,
        "hyperparameter_search.json": {"main": hp_rows, "temporal": hp_pre, "grid": grid,
                                       "logistic_pfa": {"grid_C": list(PFA_GRID), "main": pfa_rows, "temporal": pfa_pre_rows}},
        "flywheel.json": fly,
        "policy_simulation.json": sims,
        "format_bandit_simulation.json": fmt_sim,
    }
    for name, obj in files.items():
        (OUT / name).write_text(json.dumps(obj, indent=2, default=float))
    if sims:
        (ROOT / "results" / "BENCHMARKS.md").write_text(write_markdown(summary, ablation, temporal, fly, sims, fmt_sim, best))
    log(f"done in {time.time() - T0:.0f}s -> {OUT}")


if __name__ == "__main__":
    main()
