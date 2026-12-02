"""Adaptive exercise selection.

1. ``ExerciseSelector`` - Thompson sampling over the learner posterior + Zone of Proximal
   Development targeting. One draw  theta~ ~ N(m, P)  per decision; every candidate item is scored by

       success~  = 1 - sigmoid(offset_i - theta~_k)                     (sampled P(correct) now)
       zpd       = exp(-(success~ - target)^2 / (2 width^2))            (~70-75% success sweet spot)
       need      = 0.03 if mastery_k(theta~) >= threshold, else rising   (Thompson: is it still
                   from 0.05 to 1 as the draw falls 0.10 below threshold    unmastered in this draw?)
       info      = sum_j Var reduction of theta_j from observing item i  (cross-skill aware:
                   w ||P[:, k]||^2 / (1 + w P_kk),  w = success (1 - success))
       score     = zpd * need  +  w_info * info / trace(Sigma)

   Uncertain skills get explored automatically (wide draws land in the ZPD more often); confident
   ones are exploited. Every recommendation carries its full statistical rationale.

2. ``FormatBandit`` - contextual Thompson sampling over remediation formats (error-spot,
   fill-in-the-blank, mini-dialogue). One Bayesian logistic model per format with a Gaussian
   posterior updated in closed form (the same rank-1 Laplace step the learner model uses), reward =
   the error did not recur on the learner's next attempt at that skill.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .learner import LearnerState, laplace_scalar
from .model import GlobalModel, REF_RECALL_HOURS, expected_sigmoid, forgetting_feature, sigmoid
from .skills import SKILLS

FORMATS: tuple[str, ...] = ("error_spot", "fill_blank", "mini_dialogue")

# Coarse skill families for the format bandit's context.
SKILL_FAMILY = {
    "articles": "function_words", "conjunctions": "function_words", "prepositions": "function_words",
    "determiners_quantifiers": "function_words", "possessive_determiners": "pronouns_det",
    "subject_pronouns": "pronouns_det", "object_pronouns": "pronouns_det",
    "question_relative_words": "pronouns_det", "auxiliaries_modals": "verbs", "be_verb": "verbs",
    "past_tense_verbs": "verbs", "present_verbs": "verbs", "third_person_verbs": "verbs",
    "verb_infinitives_gerunds": "verbs", "core_nouns": "vocab", "plural_nouns": "vocab",
    "modifiers_adj_adv": "vocab", "other_vocab": "vocab",
}
FAMILIES = ("function_words", "pronouns_det", "verbs", "vocab")


@dataclass
class Recommendation:
    item: int
    skill: str
    skill_idx: int
    score: float
    p_error_predictive: float  # posterior-predictive P(error), uncertainty integrated out
    p_success_draw: float  # Thompson-sampled P(correct)
    zpd_score: float
    need: float
    info_gain: float  # expected reduction of total posterior variance (all skills)
    theta_draw: float
    theta_mean: float
    theta_sd: float
    mastery_mean: float
    spillover: list[dict]  # skills whose uncertainty also shrinks from this item
    candidates_considered: int
    candidate_index: int = 0  # position of the chosen item in the candidate list

    def to_dict(self) -> dict:
        return asdict(self)


class ExerciseSelector:
    def __init__(
        self,
        model: GlobalModel,
        target_success: float = 0.725,
        zpd_width: float = 0.12,
        w_info: float = 0.5,
        mastery_threshold: float = 0.95,
        need_span: float = 0.10,
    ):
        self.model = model
        self.need_span = need_span
        self.target = target_success
        self.width = zpd_width
        self.w_info = w_info
        self.mastery_threshold = mastery_threshold
        self.trace_sigma = float(np.trace(model.Sigma))

    def score(
        self,
        state: LearnerState,
        items: np.ndarray,
        delta_h: np.ndarray,
        rng: np.random.Generator,
        offsets: np.ndarray | None = None,
        thompson: bool = True,
    ) -> dict[str, np.ndarray]:
        model = self.model
        items = np.asarray(items)
        k = model.item_skill[items]
        a = None if offsets is None else np.asarray(offsets)
        if offsets is None:
            a = model.offset(items, np.asarray(delta_h, dtype=float), state.practice[k])
        if thompson:
            L = np.linalg.cholesky(state.P + 1e-9 * np.eye(model.K))
            theta = state.m + L @ rng.standard_normal(model.K)
        else:
            theta = state.m.copy()
        succ = 1.0 - sigmoid(a - theta[k])
        zpd = np.exp(-((succ - self.target) ** 2) / (2.0 * self.width**2))
        theta_eff = theta + model.gamma * np.log1p(state.practice)
        mastery_draw = 1.0 - sigmoid(model.calib + model.lam * forgetting_feature(REF_RECALL_HOURS) - theta_eff)
        # Thompson-style need: ~0 if this draw says the skill is already mastered, saturating at 1
        # once the draw is >= need_span below the mastery threshold.
        gap = self.mastery_threshold - mastery_draw
        need = np.where(gap > 0, 0.05 + 0.95 * np.clip(gap / self.need_span, 0.0, 1.0), 0.03)[k]
        w = succ * (1.0 - succ)
        col_sq = np.sum(state.P**2, axis=0)  # ||P[:, k]||^2 for each skill
        info = w * col_sq[k] / (1.0 + w * np.diag(state.P)[k])
        score = zpd * need + self.w_info * info / self.trace_sigma
        return {"score": score, "succ": succ, "zpd": zpd, "need": need, "info": info, "theta": theta, "k": k, "a": a}

    def recommend(
        self,
        state: LearnerState,
        items: np.ndarray,
        delta_h: np.ndarray,
        rng: np.random.Generator,
        offsets: np.ndarray | None = None,
        thompson: bool = True,
    ) -> Recommendation:
        s = self.score(state, items, delta_h, rng, offsets, thompson)
        j = int(np.argmax(s["score"]))
        k = int(s["k"][j])
        model = self.model
        P = state.P
        w = s["succ"][j] * (1 - s["succ"][j])
        red = w * P[:, k] ** 2 / (1.0 + w * P[k, k])  # per-skill variance reduction
        order = [int(x) for x in np.argsort(-red) if int(x) != k][:3]
        mastery = model.mastery(state.effective_mean(model), np.diag(state.P))
        return Recommendation(
            item=int(np.asarray(items)[j]),
            skill=SKILLS[k],
            skill_idx=k,
            score=float(s["score"][j]),
            p_error_predictive=float(expected_sigmoid(s["a"][j] - state.m[k], P[k, k])),
            p_success_draw=float(s["succ"][j]),
            zpd_score=float(s["zpd"][j]),
            need=float(s["need"][j]),
            info_gain=float(s["info"][j]),
            theta_draw=float(s["theta"][k]),
            theta_mean=float(state.m[k]),
            theta_sd=float(np.sqrt(P[k, k])),
            mastery_mean=float(mastery[k]),
            spillover=[
                {"skill": SKILLS[o], "variance_reduction": float(red[o]), "correlation": float(P[o, k] / np.sqrt(P[o, o] * P[k, k]))}
                for o in order
            ],
            candidates_considered=int(len(items)),
            candidate_index=j,
        )


# --------------------------------------------------------------------------- format bandit
def format_context(l1: int, skill_idx: int, mastery: float) -> np.ndarray:
    fam = SKILL_FAMILY[SKILLS[skill_idx]]
    x = [1.0, float(l1 == 1), float(mastery < 0.85)]
    x += [float(fam == f) for f in FAMILIES[1:]]  # function_words is the baseline family
    return np.array(x)


CONTEXT_DIM = 3 + len(FAMILIES) - 1


class FormatBandit:
    """Contextual Thompson sampling with one Bayesian logistic reward model per format."""

    def __init__(self, formats: tuple[str, ...] = FORMATS, dim: int = CONTEXT_DIM, prior_mean_rate: float = 0.6, prior_var: float = 1.0):
        self.formats = formats
        self.m = np.zeros((len(formats), dim))
        self.m[:, 0] = np.log(prior_mean_rate / (1 - prior_mean_rate))
        self.S = np.stack([prior_var * np.eye(dim) for _ in formats])
        self.n_obs = np.zeros(len(formats))

    def choose(self, x: np.ndarray, rng: np.random.Generator, thompson: bool = True) -> tuple[int, dict]:
        draws = np.empty(len(self.formats))
        means = np.empty(len(self.formats))
        for f in range(len(self.formats)):
            mean_z = float(x @ self.m[f])
            var_z = float(x @ self.S[f] @ x)
            means[f] = float(expected_sigmoid(mean_z, var_z))
            z = rng.normal(mean_z, np.sqrt(var_z)) if thompson else mean_z
            draws[f] = float(sigmoid(z))
        j = int(np.argmax(draws))
        return j, {
            "format": self.formats[j],
            "p_no_recurrence": {self.formats[f]: round(float(means[f]), 4) for f in range(len(self.formats))},
            "thompson_draws": {self.formats[f]: round(float(draws[f]), 4) for f in range(len(self.formats))},
            "observations": {self.formats[f]: int(self.n_obs[f]) for f in range(len(self.formats))},
        }

    def update(self, f: int, x: np.ndarray, reward: float) -> None:
        """Rank-1 Laplace update along the context direction x (reward = 1 means no recurrence)."""
        Sx = self.S[f] @ x
        v = float(x @ Sx)
        mz = float(x @ self.m[f])
        # likelihood in terms of 'error recurrence' prob sigmoid(a - z) with a = 0: P(recur) = sigmoid(-z)
        t, s2 = laplace_scalar(mz, v, np.zeros(1), np.ones(1), np.array([1.0 - reward]))
        self.m[f] = self.m[f] + Sx / v * (t - mz)
        self.S[f] = self.S[f] - np.outer(Sx, Sx) * ((v - s2) / (v * v))
        self.n_obs[f] += 1
