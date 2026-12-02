"""Learner service: an in-memory store of learners plus every learner-level operation the API
exposes (state view, next exercise, answer, teacher observation).

Real learners are held-out *test-split* HLR learners whose history is replayed session by session
through the online filter (the population model never saw them). Fresh learners start exactly at
their L1 cohort prior.
"""

from __future__ import annotations

import itertools
import json
import threading
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import norm

from ..engine.data import ITEMS_PATH, PARQUET_PATH, USERS_PATH
from ..engine.learner import LearnerState
from ..engine.model import REF_RECALL_HOURS, GlobalModel, expected_sigmoid, forgetting_feature
from ..engine.selector import FORMATS, ExerciseSelector, FormatBandit, format_context
from ..engine.skills import L1_INDEX, L1S, SKILL_INDEX, SKILL_LABELS, SKILLS
from .config import (
    DEFAULT_GAP_H,
    DEMO_LEARNERS_PATH,
    DEVELOPING_FLOOR,
    EXERCISE_CLOCK_STEP_H,
    MASTERY_TARGET,
    RECENT_EXERCISE_WINDOW,
    TEACHER_EVIDENCE_ATTEMPTS,
    TEACHER_STRUGGLED_ERRORS,
)
from .exercise_bank import Exercise, link_bank

ES_NAMES = ["Valentina", "Mateo", "Camila", "Santiago", "Lucía", "Diego", "Sofía", "Andrés", "Isabella", "Javier", "Daniela", "Carlos", "Mariana", "Felipe", "Gabriela", "Tomás", "Paula", "Emilio"]
PT_NAMES = ["João", "Ana Clara", "Pedro", "Beatriz", "Lucas", "Larissa", "Gabriel", "Juliana", "Rafael", "Fernanda", "Thiago", "Camila", "Bruno", "Letícia", "Gustavo", "Renata", "Felipe", "Aline"]


def _f(x) -> float:
    return float(np.round(float(x), 5))


@dataclass
class Student:
    id: str
    name: str
    l1: str
    kind: str  # 'real' (HLR test split, replayed) | 'new' (cold start)
    state: LearnerState
    clock_h: float
    skill_last_h: np.ndarray
    skill_attempts: np.ndarray
    skill_errors: np.ndarray
    skill_teacher_obs: np.ndarray
    item_last_h: dict = field(default_factory=dict)
    traps: dict = field(default_factory=dict)
    history: dict = field(default_factory=dict)
    log: list = field(default_factory=list)
    recent_exercises: list = field(default_factory=list)
    pending_format: dict = field(default_factory=dict)  # skill -> (format idx, context) awaiting reward
    outstanding: dict | None = None

    @property
    def l1_idx(self) -> int:
        return L1_INDEX[self.l1]


class LearnerService:
    def __init__(self, model: GlobalModel, seed: int = 0):
        self.model = model
        self.items = pd.read_parquet(ITEMS_PATH)
        self.exercises: list[Exercise] = link_bank(self.items, model.beta)
        self.ex_by_id = {e.id: e for e in self.exercises}
        self.selector = ExerciseSelector(model, mastery_threshold=MASTERY_TARGET)
        self.bandit = FormatBandit()  # shared across learners: the format policy learns from everyone
        self.rng = np.random.default_rng(seed)
        self.lock = threading.RLock()
        self.students: dict[str, Student] = {}
        self._new_counter = itertools.count(1)
        self._corr = model.correlation()
        f24 = forgetting_feature(REF_RECALL_HOURS)
        # ability needed for MASTERY_TARGET on an average item a day after practice
        self.theta_star = model.calib + model.lam * f24 - np.log((1 - MASTERY_TARGET) / MASTERY_TARGET)
        # the typical learner: learner-weighted mean of the L1 cohort priors
        w = np.array(model.meta.get("n_train_learners_by_l1") or [1, 1], dtype=float)
        self.theta_typical = (model.mu * w[:, None]).sum(axis=0) / w.sum()
        self._real_cache: list[dict] = []
        self._load_real_learners()

    # ------------------------------------------------------------------ creation
    def _blank(self, sid: str, name: str, l1: str, kind: str, clock_h: float) -> Student:
        K = self.model.K
        return Student(
            id=sid, name=name, l1=l1, kind=kind,
            state=LearnerState.cold_start(self.model, L1_INDEX[l1]),
            clock_h=clock_h, skill_last_h=np.full(K, np.nan),
            skill_attempts=np.zeros(K), skill_errors=np.zeros(K),
            skill_teacher_obs=np.zeros(K, dtype=int),
        )

    def _load_real_learners(self) -> None:
        if not DEMO_LEARNERS_PATH.exists():
            return
        demo = json.loads(DEMO_LEARNERS_PATH.read_text())
        users = pd.read_parquet(USERS_PATH)
        uid_to_idx = dict(zip(users["user_id"], range(len(users))))
        idxs = [uid_to_idx[d["user_id"]] for d in demo if d["user_id"] in uid_to_idx]
        ev = pq.read_table(PARQUET_PATH, filters=[("user", "in", idxs)]).to_pandas()
        counters = {"es": 0, "pt": 0}
        for d in demo:
            u = uid_to_idx.get(d["user_id"])
            if u is None:
                continue
            l1 = d["l1"]
            counters[l1] += 1
            names = ES_NAMES if l1 == "es" else PT_NAMES
            sid = f"real-{l1}-{counters[l1]:02d}"
            rows = ev[ev["user"] == u].sort_values("ts", kind="stable")
            st = self._replay(sid, names[(counters[l1] - 1) % len(names)], l1, rows)
            st.history["history_tag"] = d.get("history_tag")
            self.students[sid] = st
            self._real_cache.append({"id": sid, "l1": l1})

    def _replay(self, sid: str, name: str, l1: str, rows: pd.DataFrame) -> Student:
        m = self.model
        ts_all = rows["ts"].to_numpy()
        st = self._blank(sid, name, l1, "real", clock_h=float(ts_all[-1]) / 3600.0 + 24.0)
        item = rows["item"].to_numpy().astype(int)
        dh = rows["delta_s"].to_numpy() / 3600.0
        n = rows["n"].to_numpy().astype(float)
        e = n - rows["c"].to_numpy().astype(float)
        k_all = m.item_skill[item]
        for ts in np.unique(ts_all):
            sel = ts_all == ts
            st.state.drift_to(m, float(ts))
            p = st.state.predict_error(m, item[sel], dh[sel])
            for i_, n_, e_, p_ in zip(item[sel], n[sel], e[sel], p):
                self._record_trap(st, f"lex:{i_}", int(i_), n_, e_, p_ * n_, "practice history")
            st.state.update_session(m, item[sel], dh[sel], n[sel], e[sel], ts=float(ts))
            np.add.at(st.skill_attempts, k_all[sel], n[sel])
            np.add.at(st.skill_errors, k_all[sel], e[sel])
            st.skill_last_h[np.unique(k_all[sel])] = ts / 3600.0
            for i_ in item[sel]:
                st.item_last_h[int(i_)] = ts / 3600.0
        st.history = {
            "source": "HLR held-out test split (replayed; never seen by the population model)",
            "sessions": int(len(np.unique(ts_all))),
            "events": int(len(rows)),
            "attempts": float(n.sum()),
            "errors": float(e.sum()),
            "span_days": _f((ts_all[-1] - ts_all[0]) / 86400.0),
        }
        return st

    def _record_trap(self, st: Student, key: str, item: int | None, n: float, e: float, expected: float, source: str, label: str | None = None, skill: int | None = None) -> None:
        t = st.traps.get(key)
        if t is None:
            if item is not None:
                row = self.items.iloc[item]
                label = label or str(row["surface"])
                skill = int(row["skill_idx"])
            t = st.traps[key] = {"label": label, "skill": SKILLS[skill], "attempts": 0.0, "errors": 0.0, "expected_errors": 0.0, "source": source}
        t["attempts"] += float(n)
        t["errors"] += float(e)
        t["expected_errors"] += float(expected)

    def create(self, l1: str, name: str | None = None) -> Student:
        with self.lock:
            i = next(self._new_counter)
            names = ES_NAMES if l1 == "es" else PT_NAMES
            sid = f"new-{i:04d}"
            st = self._blank(sid, name or names[(i + 5) % len(names)], l1, "new", clock_h=0.0)
            st.history = {"source": "created live: cold start at the L1 cohort prior", "sessions": 0, "events": 0, "attempts": 0.0, "errors": 0.0, "span_days": 0.0}
            self.students[sid] = st
            return st

    def get(self, sid: str) -> Student:
        st = self.students.get(sid)
        if st is None:
            raise KeyError(sid)
        return st

    def reset(self) -> None:
        with self.lock:
            self.students.clear()
            self.bandit = FormatBandit()
            self._new_counter = itertools.count(1)
            self._load_real_learners()

    # ------------------------------------------------------------------ views
    def skill_rows(self, st: Student) -> list[dict]:
        m = self.model
        s = st.state
        m_eff = s.effective_mean(m)
        sd = np.sqrt(np.diag(s.P))
        prior_sd = np.sqrt(np.diag(m.Sigma))
        mastery = m.mastery(m_eff, np.diag(s.P))
        lo, hi = m.mastery(m_eff - 1.96 * sd), m.mastery(m_eff + 1.96 * sd)
        p_mastered = norm.cdf((m_eff - self.theta_star) / sd)
        data_weight = np.clip(1.0 - np.diag(s.P) / np.diag(m.Sigma), 0.0, 1.0)
        prior_mastery = m.mastery(m.mu[st.l1_idx], np.diag(m.Sigma))
        out = []
        for k in range(m.K):
            h_since = None if np.isnan(st.skill_last_h[k]) else st.clock_h - st.skill_last_h[k]
            gap = DEFAULT_GAP_H if h_since is None else max(h_since, 0.0)
            p_now = expected_sigmoid(m.calib + m.lam[k] * forgetting_feature(gap) - m_eff[k], s.P[k, k])
            p_fresh = expected_sigmoid(m.calib + m.lam[k] * forgetting_feature(1.0) - m_eff[k], s.P[k, k])
            if st.skill_attempts[k] > 0 and st.skill_teacher_obs[k] > 0:
                source = "direct + teacher evidence"
            elif st.skill_teacher_obs[k] > 0:
                source = "teacher observation"
            elif st.skill_attempts[k] > 0:
                source = "direct evidence"
            elif data_weight[k] > 0.02:
                source = "borrowed from correlated skills"
            else:
                source = "cohort prior only"
            band = "solid" if mastery[k] >= MASTERY_TARGET else ("developing" if mastery[k] >= DEVELOPING_FLOOR else "needs work")
            out.append({
                "skill": SKILLS[k], "label": SKILL_LABELS[SKILLS[k]],
                "mastery": _f(mastery[k]), "mastery_ci95": [_f(lo[k]), _f(hi[k])], "p_mastered": _f(p_mastered[k]), "band": band,
                "theta_mean": _f(m_eff[k]), "theta_sd": _f(sd[k]),
                "prior": {"theta_mean": _f(m.mu[st.l1_idx, k]), "theta_sd": _f(prior_sd[k]), "mastery": _f(prior_mastery[k])},
                "shrinkage": {"data_weight": _f(data_weight[k]), "prior_weight": _f(1 - data_weight[k]), "evidence_source": source,
                              "direct_attempts": _f(st.skill_attempts[k]), "direct_errors": _f(st.skill_errors[k]),
                              "teacher_observations": int(st.skill_teacher_obs[k])},
                "forgetting": {"hours_since_practice": None if h_since is None else _f(h_since),
                               "p_error_now": _f(p_now), "p_error_right_after_practice": _f(p_fresh), "recall_drop": _f(p_now - p_fresh)},
            })
        return out

    def error_traps(self, st: Student, top: int = 6) -> list[dict]:
        rows = []
        for key, t in st.traps.items():
            if t["errors"] < 1:
                continue
            excess = t["errors"] - t["expected_errors"]
            rows.append({"key": key, **{k: (_f(v) if isinstance(v, float) else v) for k, v in t.items()},
                         "excess_errors": _f(excess), "skill_label": SKILL_LABELS[t["skill"]]})
        rows.sort(key=lambda r: (r["errors"] >= 2, r["excess_errors"], r["errors"]), reverse=True)
        return rows[:top]

    def summary(self, st: Student) -> dict:
        n_ev = st.state.n_events
        conf = "cold start (cohort prior)" if n_ev == 0 else ("warming up" if n_ev < 15 else ("partially known" if n_ev < 50 else "well known"))
        rows = self.skill_rows(st)
        weakest = sorted(rows, key=lambda r: r["mastery"])[:3]
        return {
            "id": st.id, "name": st.name, "l1": st.l1, "kind": st.kind, "history": st.history,
            "events_absorbed": n_ev, "attempts_absorbed": _f(st.state.n_attempts), "confidence": conf,
            "mean_mastery": _f(np.mean([r["mastery"] for r in rows])),
            "weakest_skills": [{"skill": r["skill"], "label": r["label"], "mastery": r["mastery"]} for r in weakest],
        }

    def state_view(self, st: Student) -> dict:
        return {
            **self.summary(st),
            "mastery_target": MASTERY_TARGET,
            "skills": self.skill_rows(st),
            "error_traps": self.error_traps(st),
            "posterior_correlation": np.round(st.state.P / np.sqrt(np.outer(np.diag(st.state.P), np.diag(st.state.P))), 3).tolist(),
            "recent_log": st.log[-10:],
        }

    def _snapshot(self, st: Student) -> dict:
        m_eff = st.state.effective_mean(self.model)
        return {"mean": m_eff.copy(), "sd": np.sqrt(np.diag(st.state.P)), "mastery": self.model.mastery(m_eff, np.diag(st.state.P))}

    def _delta(self, before: dict, after: dict, k: int, top: int = 5) -> dict:
        d_m = after["mastery"] - before["mastery"]
        others = [j for j in np.argsort(-np.abs(d_m)) if j != k][:top]
        def row(j):
            return {"skill": SKILLS[j], "label": SKILL_LABELS[SKILLS[j]], "mastery_before": _f(before["mastery"][j]), "mastery_after": _f(after["mastery"][j]),
                    "delta": _f(d_m[j]), "theta_sd_before": _f(before["sd"][j]), "theta_sd_after": _f(after["sd"][j]), "prior_correlation": _f(self._corr[j, k])}
        return {
            "direct": row(k),
            "spillover": [row(j) for j in others],
            "all_skills": [{"skill": SKILLS[j], "mastery_before": _f(before["mastery"][j]), "mastery_after": _f(after["mastery"][j])} for j in range(self.model.K)],
        }

    # ------------------------------------------------------------------ practice loop
    def _exercise_gap(self, st: Student, ex: Exercise) -> float:
        seen = [st.item_last_h[i] for i in (ex.linked_items or []) if i in st.item_last_h]
        seen += [st.item_last_h[f"ex:{ex.id}"]] if f"ex:{ex.id}" in st.item_last_h else []
        return max(st.clock_h - max(seen), 1.0 / 60.0) if seen else DEFAULT_GAP_H

    def _exercise_offset(self, st: Student, ex: Exercise, gap_h: float) -> float:
        m, k = self.model, ex.skill_idx
        return float(m.calib + ex.beta + m.lam[k] * forgetting_feature(gap_h) - m.gamma[k] * np.log1p(st.state.practice[k]))

    def next_exercise(self, st: Student, seed: int | None = None) -> dict:
        with self.lock:
            rng = np.random.default_rng(seed) if seed is not None else self.rng
            recent = set(st.recent_exercises[-RECENT_EXERCISE_WINDOW:])
            cands = [e for e in self.exercises if e.id not in recent]
            gaps = np.array([self._exercise_gap(st, e) for e in cands])
            offsets = np.array([self._exercise_offset(st, e, g) for e, g in zip(cands, gaps)])
            proxies = np.array([e.proxy_item for e in cands])
            rec = self.selector.recommend(st.state, proxies, gaps, rng, offsets=offsets)
            best = cands[rec.candidate_index]
            k = best.skill_idx
            mastery_k = float(self.model.mastery(st.state.effective_mean(self.model), np.diag(st.state.P))[k])
            x = format_context(st.l1_idx, k, mastery_k)
            f_idx, fmt_info = self.bandit.choose(x, rng)
            chosen = next((e for e in cands if e.skill_idx == k and e.format == FORMATS[f_idx]), best)
            gap = self._exercise_gap(st, chosen)
            off = self._exercise_offset(st, chosen, gap)
            p_err = float(expected_sigmoid(off - st.state.m[k], st.state.P[k, k]))
            st.outstanding = {"exercise_id": chosen.id, "format_idx": FORMATS.index(chosen.format), "context": x.tolist()}
            r = rec.to_dict()
            r["exercise_id"] = best.id
            why = (
                f"Skill: {SKILL_LABELS[best.skill]}, estimated mastery {mastery_k:.0%} (posterior sd {r['theta_sd']:.2f}). "
                f"A Thompson draw from your posterior found its best stretch item here ({best.id}: sampled success "
                f"{r['p_success_draw']:.0%}, ZPD score {r['zpd_score']:.2f}); practising this skill also sharpens "
                + " and ".join(SKILL_LABELS[s['skill']] for s in r["spillover"][:2])
                + f" through cross-skill correlation. Format: the contextual bandit chose '{chosen.format}', so you get "
                f"{chosen.id} (predicted success {1 - p_err:.0%})."
            )
            return {
                "exercise": chosen.public(),
                "rationale": {
                    "summary": why,
                    "skill_choice": {k_: v for k_, v in r.items() if k_ not in ("item", "candidate_index")},
                    "format_choice": fmt_info,
                    "chosen_exercise": {"p_error_predictive": _f(p_err), "difficulty_beta": _f(chosen.beta),
                                        "difficulty_source": f"{len(chosen.linked_items or [])} linked HLR lexeme(s)" if chosen.linked_items else "skill mean (word not in HLR vocabulary)",
                                        "recall_gap_hours": _f(gap)},
                },
            }

    def answer(self, st: Student, exercise_id: str, choice: int) -> dict:
        with self.lock:
            ex = self.ex_by_id[exercise_id]
            m, k = self.model, ex.skill_idx
            correct = int(choice) == ex.answer
            before = self._snapshot(st)
            reward = None
            if k in st.pending_format:  # delayed reward for the format used on this skill last time
                f_prev, x_prev = st.pending_format.pop(k)
                self.bandit.update(f_prev, np.array(x_prev), float(correct))
                reward = {"format": FORMATS[f_prev], "reward": float(correct), "meaning": "next attempt on this skill was correct" if correct else "error recurred on this skill"}
            gap = self._exercise_gap(st, ex)
            off = self._exercise_offset(st, ex, gap)
            p_err = float(expected_sigmoid(off - st.state.m[k], st.state.P[k, k]))
            upd = st.state.update_session(m, np.array([ex.proxy_item]), np.array([gap]), np.array([1.0]), np.array([0.0 if correct else 1.0]),
                                          ts=st.clock_h * 3600.0, skill_override=np.array([k]), offset_override=np.array([off]))
            ctx = st.outstanding["context"] if st.outstanding and st.outstanding.get("exercise_id") == ex.id else format_context(st.l1_idx, k, float(before["mastery"][k])).tolist()
            st.pending_format[k] = (FORMATS.index(ex.format), ctx)
            st.outstanding = None
            st.skill_attempts[k] += 1
            st.skill_errors[k] += 0 if correct else 1
            st.skill_last_h[k] = st.clock_h
            st.item_last_h[f"ex:{ex.id}"] = st.clock_h
            for i in ex.linked_items or []:
                st.item_last_h[i] = st.clock_h
            self._record_trap(st, f"ex:{ex.id}", None, 1.0, 0.0 if correct else 1.0, p_err, "in-app exercise", label=ex.target, skill=k)
            st.recent_exercises.append(ex.id)
            st.clock_h += EXERCISE_CLOCK_STEP_H
            st.history["events"] = st.history.get("events", 0) + 1
            after = self._snapshot(st)
            entry = {"type": "exercise", "exercise_id": ex.id, "skill": ex.skill, "format": ex.format, "correct": correct, "p_error_predicted": _f(p_err),
                     "mastery_before": _f(before["mastery"][k]), "mastery_after": _f(after["mastery"][k])}
            st.log.append(entry)
            return {
                "correct": correct, "answer": ex.answer, "explanation": ex.explanation, "l1_note": ex.l1_note,
                "predicted_p_error": _f(p_err),
                "laplace_update": {"prior_mean": _f(upd[0].prior_mean), "prior_sd": _f(np.sqrt(upd[0].prior_var)),
                                   "posterior_mean": _f(upd[0].post_mean), "posterior_sd": _f(np.sqrt(upd[0].post_var)), "tau2": m.tau2},
                "format_reward": reward,
                "posterior_change": self._delta(before, after, k),
                "student": self.summary(st),
            }

    def teacher_observation(self, st: Student, skill: str, observation: str) -> dict:
        with self.lock:
            m, k = self.model, SKILL_INDEX[skill]
            e = TEACHER_STRUGGLED_ERRORS if observation == "struggled" else 0.0
            before = self._snapshot(st)
            off = float(m.calib + m.lam[k] * forgetting_feature(1.0) - m.gamma[k] * np.log1p(st.state.practice[k]))
            p_err = float(expected_sigmoid(off - st.state.m[k], st.state.P[k, k]))
            st.state.update_session(m, np.array([self.exercises[0].proxy_item]), np.array([1.0]), np.array([TEACHER_EVIDENCE_ATTEMPTS]), np.array([e]),
                                    ts=st.clock_h * 3600.0, skill_override=np.array([k]), offset_override=np.array([off]), count_practice=False)
            st.skill_teacher_obs[k] += 1
            st.skill_last_h[k] = st.clock_h
            if observation == "struggled":
                self._record_trap(st, f"teacher:{skill}", None, TEACHER_EVIDENCE_ATTEMPTS, e, p_err * TEACHER_EVIDENCE_ATTEMPTS,
                                  "live class teacher observation", label=SKILL_LABELS[skill], skill=k)
            after = self._snapshot(st)
            entry = {"type": "teacher_observation", "skill": skill, "observation": observation,
                     "mastery_before": _f(before["mastery"][k]), "mastery_after": _f(after["mastery"][k])}
            st.log.append(entry)
            return {"student_id": st.id, "name": st.name, **entry, "evidence_model": {
                "pseudo_attempts": TEACHER_EVIDENCE_ATTEMPTS, "pseudo_errors": e,
                "note": "a live-class observation is treated as a short burst of evidence on an average item of the skill; tempered like any session (tau2)"},
                "posterior_change": self._delta(before, after, k)}

    def list_students(self) -> list[dict]:
        return [self.summary(st) for st in self.students.values()]

    def student_ids_by_l1(self) -> dict:
        return {l1: [s.id for s in self.students.values() if s.l1 == l1] for l1 in L1S}
