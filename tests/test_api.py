"""End-to-end API tests on the real fitted model and real held-out learners (LLM forced offline)."""

import asyncio
import os

import httpx
import numpy as np
import pytest

os.environ["OE_LLM_URL"] = "http://127.0.0.1:9"  # closed port: exercises the template fallback

from fastapi.testclient import TestClient  # noqa: E402

from backend.api.config import MODEL_PATH  # noqa: E402
from backend.api.llm import ProseAdapter  # noqa: E402

pytestmark = pytest.mark.skipif(not MODEL_PATH.with_suffix(".npz").exists(), reason="run scripts/run_benchmarks.py first")


@pytest.fixture(scope="module")
def client():
    from backend.api.main import app

    with TestClient(app) as c:
        yield c


def test_health_and_overview(client):
    h = client.get("/api/health").json()
    assert h["status"] == "ok" and h["exercises"] == 54 and h["llm"]["available"] is False
    ov = client.get("/api/model/overview").json()
    assert len(ov["skills"]) == 18 and len(ov["correlation"]) == 18
    assert set(ov["priors"]) == {"es", "pt"}
    assert ov["benchmarks"]["buckets"]["all"]["hierarchical_correlated"]["auc"] > 0.6


def test_real_learners_are_test_split_replays(client):
    students = client.get("/api/students").json()
    real = [s for s in students if s["kind"] == "real"]
    assert len(real) >= 20 and {s["l1"] for s in real} == {"es", "pt"}
    st = client.get(f"/api/students/{real[0]['id']}/state").json()
    assert st["events_absorbed"] > 0 and "held-out test split" in st["history"]["source"]
    assert any(r["shrinkage"]["evidence_source"] == "direct evidence" for r in st["skills"])


def test_cold_start_learner_is_exactly_the_cohort_prior(client):
    st = client.post("/api/students", json={"l1": "es"}).json()
    assert st["events_absorbed"] == 0 and st["kind"] == "new"
    for r in st["skills"]:
        assert r["shrinkage"]["evidence_source"] == "cohort prior only"
        assert abs(r["theta_mean"] - r["prior"]["theta_mean"]) < 1e-6


def test_practice_loop_updates_posterior_with_spillover(client):
    sid = client.post("/api/students", json={"l1": "pt", "name": "Test"}).json()["id"]
    nxt = client.post(f"/api/students/{sid}/next-exercise", json={"seed": 1}).json()
    ex = nxt["exercise"]
    assert "answer" not in ex and 0 < nxt["rationale"]["chosen_exercise"]["p_error_predictive"] < 1
    assert nxt["rationale"]["format_choice"]["format"] in ("error_spot", "fill_blank", "mini_dialogue")
    assert any(e["id"] == ex["id"] for e in client.get("/api/exercises").json())
    # answer wrongly on purpose: pick an option that is not the answer
    r = None
    for choice in range(len(ex["options"])):
        r = client.post(f"/api/students/{sid}/respond", json={"exercise_id": ex["id"], "choice": choice}).json()
        if not r["correct"]:
            break
    assert r["correct"] is False
    d = r["posterior_change"]
    assert d["direct"]["delta"] < 0  # an error lowers the practised skill
    assert d["direct"]["theta_sd_after"] < d["direct"]["theta_sd_before"]
    assert any(s["delta"] < 0 for s in d["spillover"])  # ...and correlated skills
    assert r["student"]["events_absorbed"] >= 1


def test_teacher_brief_and_feedback_loop(client):
    students = client.get("/api/students").json()
    es = [s["id"] for s in students if s["l1"] == "es" and s["kind"] == "real"][:3]
    pt = [s["id"] for s in students if s["l1"] == "pt" and s["kind"] == "real"][:2]
    brief = client.post("/api/teacher/brief", json={"student_ids": es + pt, "use_llm": True}).json()
    assert brief["prose_source"] == "template"  # LLM offline -> deterministic fallback
    assert len(brief["cards"]) == 5 and len(brief["blind_spots"]) == 3
    assert brief["class"]["l1_mix"] == {"es": 3, "pt": 2}
    card = brief["cards"][0]
    skill = card["focus"]["skill"]
    before = card["focus"]["mastery"]
    fb = client.post("/api/teacher/feedback", json={"observations": [
        {"student_id": card["student_id"], "skill": skill, "observation": "struggled"},
        {"student_id": brief["cards"][1]["student_id"], "skill": skill, "observation": "mastered_in_speech"},
    ]}).json()["updates"]
    assert fb[0]["mastery_after"] < fb[0]["mastery_before"] and abs(fb[0]["mastery_before"] - before) < 1e-6
    assert fb[1]["mastery_after"] > fb[1]["mastery_before"]


def test_simulation_endpoint_small(client):
    r = client.post("/api/simulate/bandit", json={"n_learners": 6, "n_sessions": 8}).json()
    assert set(r["policies"]) == {"random", "weakest_skill", "hierarchical_ts_zpd"}


def test_unknown_ids_are_404(client):
    assert client.get("/api/students/nope/state").status_code == 404
    sid = client.get("/api/students").json()[0]["id"]
    assert client.post(f"/api/students/{sid}/respond", json={"exercise_id": "zzz", "choice": 0}).status_code == 404


def test_teacher_observation_evidence_source_and_brief(client):
    cold = client.post("/api/students", json={"l1": "es", "name": "ColdObs"}).json()
    peer = client.post("/api/students", json={"l1": "pt", "name": "ColdPeer"}).json()
    brief_before = client.post("/api/teacher/brief", json={"student_ids": [cold["id"], peer["id"]]}).json()
    card_before = next(c for c in brief_before["cards"] if c["student_id"] == cold["id"])
    assert "not observed yet" in card_before["tip"]
    focus_skill = card_before["focus"]["skill"]

    fb = client.post("/api/teacher/feedback", json={"observations": [
        {"student_id": cold["id"], "skill": focus_skill, "observation": "struggled"},
    ]})
    assert fb.status_code == 200

    st = client.get(f"/api/students/{cold['id']}/state").json()
    row = next(r for r in st["skills"] if r["skill"] == focus_skill)
    assert row["shrinkage"]["evidence_source"] == "teacher observation"
    assert row["shrinkage"]["teacher_observations"] == 1
    assert any(t["key"] == f"teacher:{focus_skill}" for t in st["error_traps"])

    brief_after = client.post("/api/teacher/brief", json={"student_ids": [cold["id"], peer["id"]]}).json()
    card_after = next(c for c in brief_after["cards"] if c["student_id"] == cold["id"])
    assert card_after["focus"]["skill"] == focus_skill
    assert card_after["focus"]["evidence_source"] == "teacher observation"
    assert "not observed yet" not in card_after["tip"]


def test_next_exercise_rationale_matches_mastery_mean(client):
    sid = client.post("/api/students", json={"l1": "es", "name": "Consistent"}).json()["id"]
    nxt = client.post(f"/api/students/{sid}/next-exercise", json={"seed": 42}).json()
    m_mean = nxt["rationale"]["skill_choice"]["mastery_mean"]
    assert f"estimated mastery {m_mean:.0%}" in nxt["rationale"]["summary"]


def test_out_of_range_choice_returns_422(client):
    sid = client.get("/api/students").json()[0]["id"]
    ex = client.get("/api/exercises").json()[0]
    assert len(ex["options"]) == 4
    r = client.post(f"/api/students/{sid}/respond", json={"exercise_id": ex["id"], "choice": 7})
    assert r.status_code == 422


def test_duplicate_student_ids_in_brief_returns_422(client):
    sid = client.get("/api/students").json()[0]["id"]
    r = client.post("/api/teacher/brief", json={"student_ids": [sid, sid]})
    assert r.status_code == 422


# ---------------------------------------------------------------- LLM adapter guard rails
def _mock(content: str) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/v1/models"):
            return httpx.Response(200, json={"data": [{"id": "lfm2.5-230m"}]})
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})
    return httpx.MockTransport(handler)


def test_llm_output_accepted_when_faithful():
    a = ProseAdapter("http://llm", transport=_mock("Start with prepositions for Ana; she keeps writing 'depend of', so model 'depend on' early."))
    text, src = asyncio.run(a.polish({"student": "Ana", "focus_skill": "Prepositions"}, "Ana (ES): focus on prepositions."))
    assert src == "lfm2.5-230m" and "Ana" in text


def test_llm_hallucinated_numbers_fall_back_to_template():
    a = ProseAdapter("http://llm", transport=_mock("Ana gets 87% of prepositions wrong, focus there for 15 minutes."))
    draft = "Ana (ES): focus on prepositions."
    text, src = asyncio.run(a.polish({"student": "Ana"}, draft))
    assert src == "template" and text == draft
    assert np.isclose(a.stats["rejected"], 1)
