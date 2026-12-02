"""FastAPI backend for the Adaptive Learner Intelligence Engine.

Run:  uv run uvicorn backend.api.main:app --port 8000
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from ..engine.model import GlobalModel
from ..engine.simulate import SimConfig, run_policy_comparison
from ..engine.skills import L1S, SKILL_INDEX, SKILL_LABELS, SKILLS
from .brief import build_brief
from .config import MASTERY_TARGET, MODEL_PATH, RESULTS_DIR, SIM_MAX_LEARNERS
from .llm import ProseAdapter
from .store import LearnerService

STATE: dict = {}


def _load_results() -> dict:
    out = {}
    for name in ("summary", "ablation_test", "temporal_forward", "flywheel", "hyperparameter_search", "policy_simulation", "format_bandit_simulation"):
        p = RESULTS_DIR / f"{name}.json"
        if p.exists():
            out[name] = json.loads(p.read_text())
    return out


def init_state() -> None:
    model = GlobalModel.load(MODEL_PATH)
    STATE["model"] = model
    STATE["svc"] = LearnerService(model)
    STATE["prose"] = ProseAdapter()
    STATE["results"] = _load_results()
    STATE["model_summary"] = json.loads(MODEL_PATH.with_suffix(".json").read_text())


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_state()
    yield


app = FastAPI(title="Open English Adaptive Learner Intelligence Engine", version="0.2.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"], allow_methods=["*"], allow_headers=["*"])


def svc() -> LearnerService:
    return STATE["svc"]


def _student(sid: str):
    try:
        return svc().get(sid)
    except KeyError:
        raise HTTPException(404, f"unknown student '{sid}'")


# ------------------------------------------------------------------ request models
class CreateStudent(BaseModel):
    l1: Literal["es", "pt"]
    name: str | None = Field(default=None, max_length=40)


class NextExercise(BaseModel):
    seed: int | None = None


class Respond(BaseModel):
    exercise_id: str
    choice: int = Field(ge=0, le=9)


class BriefRequest(BaseModel):
    student_ids: list[str] = Field(min_length=2, max_length=8)
    use_llm: bool = False


class Observation(BaseModel):
    student_id: str
    skill: str
    observation: Literal["struggled", "mastered_in_speech"]


class FeedbackRequest(BaseModel):
    observations: list[Observation] = Field(min_length=1, max_length=40)


class SimRequest(BaseModel):
    gain_shape: Literal["zpd", "flat"] = "zpd"
    transfer: float = Field(default=0.3, ge=0.0, le=0.8)
    n_learners: int = Field(default=40, ge=5, le=SIM_MAX_LEARNERS)
    n_sessions: int = Field(default=40, ge=5, le=60)
    learn_rate: float = Field(default=0.6, gt=0.0, le=2.0)
    engine_knows_learning: bool = True
    seed: int = 7


# ------------------------------------------------------------------ routes
@app.get("/api/health")
async def health():
    await STATE["prose"].available(force=True)
    return {"status": "ok", "students": len(svc().students), "exercises": len(svc().exercises), "llm": STATE["prose"].status()}


@app.get("/api/model/overview")
def model_overview():
    m: GlobalModel = STATE["model"]
    ms = STATE["model_summary"]
    res = STATE["results"]
    prior_m = {l1: m.mastery(m.mu[j], np.diag(m.Sigma)) for j, l1 in enumerate(L1S)}
    abl = res.get("ablation_test", {})
    return {
        "skills": [{"key": s, "label": SKILL_LABELS[s]} for s in SKILLS],
        "mastery_target": MASTERY_TARGET,
        "priors": {
            l1: {"theta_mean": np.round(m.mu[j], 4).tolist(), "mastery": np.round(prior_m[l1], 4).tolist(),
                 "learners_in_fit": m.meta.get("n_train_learners_by_l1", [None, None])[j]}
            for j, l1 in enumerate(L1S)
        },
        "es_minus_pt_mastery": np.round(prior_m["es"] - prior_m["pt"], 4).tolist(),
        "prior_sd": np.round(np.sqrt(np.diag(m.Sigma)), 4).tolist(),
        "correlation": np.round(m.correlation(), 4).tolist(),
        "forgetting_slope": np.round(m.lam, 5).tolist(),
        "practice_effect": np.round(m.gamma, 5).tolist(),
        "hyperparameters": {"calib": m.calib, "tau2": m.tau2, "kappa": m.kappa, "corr_shrinkage": m.corr_shrinkage, "sigma_beta": m.meta.get("sigma_beta")},
        "population_fit": {k: m.meta.get(k) for k in ("n_train_learners", "n_train_events", "n_train_attempts", "em_iterations", "fit_seconds")},
        "items": {"hardest": ms.get("hardest_items", [])[:15], "easiest": ms.get("easiest_items", [])[:15]},
        "benchmarks": {
            "summary": res.get("summary"),
            "buckets": abl.get("buckets"),
            "learning_curve": abl.get("learning_curve"),
            "by_session_index": abl.get("by_session_index"),
            "reliability": abl.get("reliability"),
            "by_l1": abl.get("by_l1"),
            "temporal_forward": res.get("temporal_forward"),
            "flywheel": res.get("flywheel", {}).get("summary"),
            "flywheel_runs": res.get("flywheel", {}).get("runs"),
            "policy_simulation": res.get("policy_simulation"),
            "format_bandit_simulation": res.get("format_bandit_simulation"),
        },
    }


@app.get("/api/exercises")
def exercises():
    return [e.public() for e in svc().exercises]


@app.get("/api/students")
def list_students():
    return svc().list_students()


@app.post("/api/students", status_code=201)
def create_student(req: CreateStudent):
    st = svc().create(req.l1, req.name)
    return svc().state_view(st)


@app.get("/api/students/{sid}/state")
def student_state(sid: str):
    st = _student(sid)
    with svc().lock:
        return svc().state_view(st)


@app.post("/api/students/{sid}/next-exercise")
def next_exercise(sid: str, req: NextExercise | None = None):
    return svc().next_exercise(_student(sid), seed=(req.seed if req else None))


@app.post("/api/students/{sid}/respond")
def respond(sid: str, req: Respond):
    st = _student(sid)
    ex = svc().ex_by_id.get(req.exercise_id)
    if ex is None:
        raise HTTPException(404, f"unknown exercise '{req.exercise_id}'")
    if not (0 <= req.choice < len(ex.options)):
        raise HTTPException(422, f"choice must be between 0 and {len(ex.options) - 1}")
    return svc().answer(st, req.exercise_id, req.choice)


@app.post("/api/teacher/brief")
async def teacher_brief(req: BriefRequest):
    if len(set(req.student_ids)) != len(req.student_ids):
        raise HTTPException(422, "duplicate student_ids are not allowed")
    for s in req.student_ids:
        _student(s)
    return await build_brief(svc(), req.student_ids, req.use_llm, STATE["prose"])


@app.post("/api/teacher/feedback")
def teacher_feedback(req: FeedbackRequest):
    out = []
    for ob in req.observations:
        if ob.skill not in SKILL_INDEX:
            raise HTTPException(422, f"unknown skill '{ob.skill}'")
        out.append(svc().teacher_observation(_student(ob.student_id), ob.skill, ob.observation))
    return {"updates": out}


@app.get("/api/simulate/bandit")
def simulation_results():
    res = STATE["results"]
    return {"policy_simulation": res.get("policy_simulation"), "format_bandit_simulation": res.get("format_bandit_simulation")}


@app.post("/api/simulate/bandit")
async def simulate(req: SimRequest):
    cfg = SimConfig(n_learners=req.n_learners, n_sessions=req.n_sessions, gain_shape=req.gain_shape, transfer=req.transfer,
                    learn_rate=req.learn_rate, engine_knows_learning=req.engine_knows_learning, seed=req.seed)
    return await run_in_threadpool(run_policy_comparison, STATE["model"], cfg)


@app.post("/api/reset")
def reset():
    svc().reset()
    return {"status": "reset", "students": len(svc().students)}
