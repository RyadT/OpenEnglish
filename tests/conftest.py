"""Synthetic fixtures: a small ground-truth global model and learner streams generated from it."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.engine.data import Events  # noqa: E402
from backend.engine.model import GlobalModel, forgetting_feature, sigmoid  # noqa: E402

K = 18


def make_truth(seed: int = 0, n_items_per_skill: int = 12, corr: float = 0.6) -> GlobalModel:
    rng = np.random.default_rng(seed)
    sd = rng.uniform(0.5, 0.9, K)
    # one-factor correlation structure + noise -> realistic positive cross-skill correlation
    load = np.sqrt(corr) * np.ones(K) + rng.normal(0, 0.08, K)
    R = np.outer(load, load)
    np.fill_diagonal(R, 1.0)
    w, V = np.linalg.eigh(R)
    R = V @ np.diag(np.maximum(w, 0.05)) @ V.T
    d = np.sqrt(np.diag(R))
    R = R / np.outer(d, d)
    Sigma = R * np.outer(sd, sd)
    mu = np.stack([rng.normal(2.2, 0.3, K), rng.normal(2.2, 0.3, K)])
    item_skill = np.repeat(np.arange(K), n_items_per_skill)
    beta = rng.normal(0, 0.5, len(item_skill))
    lam = rng.uniform(0.02, 0.08, K)
    return GlobalModel(mu=mu, Sigma=Sigma, beta=beta, lam=lam, item_skill=item_skill)


def simulate_events(truth: GlobalModel, n_users: int, sessions: tuple[int, int] = (1, 12), rows_per_session: tuple[int, int] = (3, 15), seed: int = 1, user_offset: int = 0) -> tuple[Events, np.ndarray, np.ndarray]:
    """Return (events sorted by user/ts, user_l1 for global user ids, true theta per user)."""
    rng = np.random.default_rng(seed)
    cols = {c: [] for c in ("user", "item", "skill", "l1", "ts", "delta_h", "n", "e")}
    user_l1 = np.zeros(user_offset + n_users, dtype=np.int64)
    thetas = np.zeros((user_offset + n_users, truth.K))
    for uu in range(n_users):
        u = user_offset + uu
        l1 = int(rng.random() < 0.3)
        user_l1[u] = l1
        theta = rng.multivariate_normal(truth.mu[l1], truth.Sigma)
        thetas[u] = theta
        ts = 1_360_000_000 + int(rng.integers(0, 86400))
        for _ in range(int(rng.integers(sessions[0], sessions[1] + 1))):
            # a session concentrates on a few skills (as in real lessons)
            focus = rng.choice(truth.K, size=int(rng.integers(1, 5)), replace=False)
            pool = np.flatnonzero(np.isin(truth.item_skill, focus))
            size = min(len(pool), int(rng.integers(rows_per_session[0], rows_per_session[1] + 1)))
            items = rng.choice(pool, size=size, replace=False)
            for i in items:
                dh = float(np.exp(rng.uniform(-3, 6)))
                n = int(rng.integers(1, 5))
                k = int(truth.item_skill[i])
                p = sigmoid(truth.beta[i] + truth.lam[k] * forgetting_feature(dh) - theta[k])
                cols["user"].append(u)
                cols["item"].append(int(i))
                cols["skill"].append(k)
                cols["l1"].append(l1)
                cols["ts"].append(ts)
                cols["delta_h"].append(dh)
                cols["n"].append(float(n))
                cols["e"].append(float(rng.binomial(n, p)))
            ts += int(rng.integers(600, 3 * 86400))
    ev = Events(
        user=np.array(cols["user"], dtype=np.int32),
        item=np.array(cols["item"], dtype=np.int32),
        skill=np.array(cols["skill"], dtype=np.int8),
        l1=np.array(cols["l1"], dtype=np.int8),
        ts=np.array(cols["ts"], dtype=np.int64),
        delta_h=np.array(cols["delta_h"]),
        n=np.array(cols["n"]),
        e=np.array(cols["e"]),
    )
    return ev, user_l1, thetas


@pytest.fixture(scope="session")
def truth() -> GlobalModel:
    return make_truth()


@pytest.fixture(scope="session")
def small_stream(truth):
    return simulate_events(truth, n_users=40, seed=3)
