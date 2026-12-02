"""Global (population / cohort) layer of the hierarchical model and its serialisation.

Generative model for one practice event of learner u on item i (skill k = skill(i)) after a
recall gap of dt hours, with n attempts of which e were errors:

    theta_u ~ N(mu[L1(u)], Sigma)                                  (individual layer)
    logit P(error) = c + beta_i + lam_k log(1 + dt) - gamma_k log(1 + N_uk) - theta_{u,k}
                     (IRT difficulty + HLR-style forgetting + practice effect; N_uk = attempts the
                      learner already made on skill k)
    e ~ Binomial(n, P(error))

A session's evidence about a skill is tempered by a session-level overdispersion variance tau2
(bursty within-session errors are not all attributed to stable ability).
Between sessions the learner's latent skills drift: theta_u(t') = theta_u(t) + w,
w ~ N(0, kappa * log(1 + gap_hours) * Sigma), so uncertainty is re-inflated after time away.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .skills import L1S, SKILLS

REF_RECALL_HOURS = 24.0  # mastery is reported as P(correct) on an average item one day after practice


def forgetting_feature(delta_h: np.ndarray | float) -> np.ndarray | float:
    return np.log1p(np.maximum(delta_h, 0.0))


def drift_feature(gap_h: np.ndarray | float) -> np.ndarray | float:
    return np.log1p(np.maximum(gap_h, 0.0))


def sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 0.5 * (1.0 + np.tanh(0.5 * np.asarray(x)))


_GH_X, _GH_W = np.polynomial.hermite_e.hermegauss(10)
_GH_W = _GH_W / _GH_W.sum()


def expected_sigmoid(eta_mean: np.ndarray | float, eta_var: np.ndarray | float) -> np.ndarray | float:
    """E[sigmoid(eta)] for eta ~ N(eta_mean, eta_var), by 10-node Gauss-Hermite quadrature.

    (MacKay's probit approximation over-predicts by 2-5% in the p ~ 0.05-0.10 error-rate tail where
    this data lives, which shows up directly as miscalibration.)"""
    m = np.asarray(eta_mean, dtype=float)
    sd = np.sqrt(np.maximum(np.asarray(eta_var, dtype=float), 0.0))
    out = np.zeros(np.broadcast(m, sd).shape)
    for x, w in zip(_GH_X, _GH_W):
        out += w * sigmoid(m + sd * x)
    return out if out.ndim else float(out)


@dataclass
class GlobalModel:
    mu: np.ndarray  # (n_l1, K) cohort prior means of theta
    Sigma: np.ndarray  # (K, K) between-learner covariance of theta (shrunk)
    beta: np.ndarray  # (I,) item difficulty (logit, deviation from the skill mean)
    lam: np.ndarray  # (K,) forgetting slope per skill on log(1 + hours since last practice)
    item_skill: np.ndarray  # (I,) skill index of each item
    gamma: np.ndarray | None = None  # (K,) practice effect: ability gain per log(1 + attempts practised)
    calib: float = 0.0  # global logit intercept, fitted by prequential replay of the training pool
    kappa: float = 0.0  # drift scale between sessions
    tau2: float = 0.0  # session-level overdispersion: extra variance on each session's evidence about a skill
    corr_shrinkage: float = 0.0  # correlation shrinkage toward identity applied to Sigma
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.gamma is None:
            self.gamma = np.zeros(self.Sigma.shape[0])

    @property
    def K(self) -> int:
        return int(self.Sigma.shape[0])

    @property
    def n_items(self) -> int:
        return int(self.beta.shape[0])

    def offset(self, item: np.ndarray, delta_h: np.ndarray, practice: np.ndarray | None = None) -> np.ndarray:
        """Known part of the error logit: c + beta_i + lam_k log(1 + dt) - gamma_k log(1 + practice),
        where ``practice`` = attempts the learner already made on skill k (observed history only)."""
        k = self.item_skill[item]
        out = self.calib + self.beta[item] + self.lam[k] * forgetting_feature(delta_h)
        if practice is not None:
            out = out - self.gamma[k] * np.log1p(practice)
        return out

    def correlation(self) -> np.ndarray:
        d = np.sqrt(np.diag(self.Sigma))
        return self.Sigma / np.outer(d, d)

    def with_sigma(self, Sigma: np.ndarray, **meta) -> "GlobalModel":
        return GlobalModel(
            mu=self.mu.copy(),
            Sigma=Sigma.copy(),
            beta=self.beta.copy(),
            lam=self.lam.copy(),
            item_skill=self.item_skill.copy(),
            gamma=self.gamma.copy(),
            calib=self.calib,
            kappa=self.kappa,
            tau2=self.tau2,
            corr_shrinkage=self.corr_shrinkage,
            meta={**self.meta, **meta},
        )

    def diagonal(self) -> "GlobalModel":
        """Same model with all cross-skill covariance removed (no transfer between skills)."""
        return self.with_sigma(np.diag(np.diag(self.Sigma)), structure="diagonal")

    def shrink_correlation(self, alpha: float) -> "GlobalModel":
        """Shrink the correlation matrix toward identity, keeping per-skill variances."""
        d = np.sqrt(np.diag(self.Sigma))
        R = self.Sigma / np.outer(d, d)
        R = (1.0 - alpha) * R + alpha * np.eye(self.K)
        out = self.with_sigma(R * np.outer(d, d))
        out.corr_shrinkage = float(alpha)
        return out

    def mastery(self, theta_mean: np.ndarray, theta_var: np.ndarray | None = None) -> np.ndarray:
        """P(correct) on an average item of each skill, REF_RECALL_HOURS after the last practice."""
        eta = self.calib + self.lam * forgetting_feature(REF_RECALL_HOURS) - theta_mean
        if theta_var is None:
            return 1.0 - sigmoid(eta)
        return 1.0 - expected_sigmoid(eta, theta_var)

    # ------------------------------------------------------------------ serialisation
    def save(self, path: Path, items_table=None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path.with_suffix(".npz"),
            mu=self.mu,
            Sigma=self.Sigma,
            beta=self.beta,
            lam=self.lam,
            item_skill=self.item_skill,
            gamma=self.gamma,
        )
        summary = {
            "skills": list(SKILLS),
            "l1s": list(L1S),
            "calib": self.calib,
            "kappa": self.kappa,
            "tau2": self.tau2,
            "corr_shrinkage": self.corr_shrinkage,
            "mu": {l1: self.mu[j].round(5).tolist() for j, l1 in enumerate(L1S)},
            "prior_mastery": {
                l1: self.mastery(self.mu[j], np.diag(self.Sigma)).round(5).tolist() for j, l1 in enumerate(L1S)
            },
            "Sigma": self.Sigma.round(6).tolist(),
            "correlation": self.correlation().round(5).tolist(),
            "lam": self.lam.round(5).tolist(),
            "gamma": self.gamma.round(5).tolist(),
            "n_items": self.n_items,
            "meta": self.meta,
        }
        if items_table is not None:
            order = np.argsort(-self.beta)
            def rows(idx):
                return [
                    {
                        "item": int(i),
                        "lexeme_id": str(items_table["lexeme_id"].iloc[i]),
                        "surface": str(items_table["surface"].iloc[i]),
                        "lemma": str(items_table["lemma"].iloc[i]),
                        "skill": SKILLS[int(self.item_skill[i])],
                        "beta": round(float(self.beta[i]), 4),
                    }
                    for i in idx
                ]
            summary["hardest_items"] = rows(order[:40])
            summary["easiest_items"] = rows(order[::-1][:40])
        path.with_suffix(".json").write_text(json.dumps(summary, indent=2))

    @classmethod
    def load(cls, path: Path) -> "GlobalModel":
        path = Path(path)
        arr = np.load(path.with_suffix(".npz"))
        summary = json.loads(path.with_suffix(".json").read_text())
        return cls(
            mu=arr["mu"],
            Sigma=arr["Sigma"],
            beta=arr["beta"],
            lam=arr["lam"],
            item_skill=arr["item_skill"],
            gamma=arr["gamma"] if "gamma" in arr else None,
            calib=float(summary.get("calib", 0.0)),
            kappa=float(summary["kappa"]),
            tau2=float(summary.get("tau2", 0.0)),
            corr_shrinkage=float(summary["corr_shrinkage"]),
            meta=summary.get("meta", {}),
        )


def meta_dict(**kw) -> dict:
    return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in kw.items()}


__all__ = [
    "GlobalModel",
    "REF_RECALL_HOURS",
    "drift_feature",
    "forgetting_feature",
    "expected_sigmoid",
    "sigmoid",
    "asdict",
]
