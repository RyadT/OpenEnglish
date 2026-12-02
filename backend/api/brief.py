"""Drop-In Group Class Teacher Brief: a 30-second pre-class cheat sheet for a mixed ES/PT room.

Everything quantitative comes from the learners' posteriors. Prose is a deterministic template;
the optional LFM2.5 adapter may only rephrase it (see llm.py).
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from ..engine.model import REF_RECALL_HOURS, expected_sigmoid, forgetting_feature
from ..engine.skills import SKILL_LABELS, SKILLS
from .config import AT_RISK_PROB, DEFAULT_GAP_H
from .llm import ProseAdapter
from .store import LearnerService, Student

WARMUPS = {
    "articles": "60-second sort: show six nouns from today's topic and have students call 'a / an / the / no article'.",
    "auxiliaries_modals": "Question chain: each student asks the next a 'Can you…?' or 'Do you…?' question; catch any 'Do you can…'.",
    "be_verb": "Age and feelings round ('I'm 25, I'm hungry'); recast any 'I have 25 years'.",
    "conjunctions": "Finish 'I was tired…' three ways, with because, so and but.",
    "core_nouns": "Countable or not? Thumbs up or down for information, advice, news, furniture.",
    "determiners_quantifiers": "Estimate together: 'How many people / How much time…' about the city.",
    "modifiers_adj_adv": "Compare two cities with -er and more; recast 'more tall'.",
    "object_pronouns": "Answer 'Did you see…?' with 'Yes, I saw it / him / her'; no dropped objects.",
    "other_vocab": "Numbers and polite replies: -teen vs -ty, and 'You're welcome'.",
    "past_tense_verbs": "Weekend recap in three sentences using only irregular past verbs.",
    "plural_nouns": "Describe a photo using people, children and shoes (irregular plurals).",
    "possessive_determiners": "His or her? Each student describes a classmate's family member.",
    "prepositions": "Hot seat: depend on, think about, on Monday, at 10.",
    "present_verbs": "Routines round: 'I agree / I eat / I play'; recast 'I am agree'.",
    "question_relative_words": "Answer first: you give the answer, students build the who / where / how question.",
    "subject_pronouns": "Every sentence must start with a subject ('It's raining…', 'He is…').",
    "third_person_verbs": "Gossip round: describe a family member's routine with every verb ending in -s.",
    "verb_infinitives_gerunds": "Likes and plans: one sentence each with 'I enjoy -ing' and 'I want to…'.",
}


def _risk_profile(svc: LearnerService, st: Student) -> tuple[np.ndarray, np.ndarray]:
    """Per skill: P(student is below the typical learner) and excess error probability over a typical
    learner (student at their actual recall gap vs typical learner one day after practice)."""
    m = svc.model
    m_eff = st.state.effective_mean(m)
    sd = np.sqrt(np.diag(st.state.P))
    p_below = norm.cdf((svc.theta_typical - m_eff) / sd)
    gap = np.where(np.isnan(st.skill_last_h), DEFAULT_GAP_H, np.maximum(st.clock_h - st.skill_last_h, 0.0))
    p_student = expected_sigmoid(m.calib + m.lam * forgetting_feature(gap) - m_eff, np.diag(st.state.P))
    p_typical = expected_sigmoid(m.calib + m.lam * forgetting_feature(REF_RECALL_HOURS) - svc.theta_typical, np.diag(m.Sigma))
    return p_below, p_student - p_typical


def _student_card(svc: LearnerService, st: Student) -> dict:
    rows = svc.skill_rows(st)
    p_below, excess = _risk_profile(svc, st)
    order = np.lexsort((-excess, -np.round(p_below, 2)))  # most likely below typical, then largest excess
    focus = rows[int(order[0])]
    second = rows[int(order[1])]
    traps = [t for t in svc.error_traps(st, top=5) if t["errors"] >= 2]
    trap = traps[0] if traps else None
    summ = svc.summary(st)
    conf = summ["confidence"]
    inferred = focus["shrinkage"]["evidence_source"] in ("cohort prior only", "borrowed from correlated skills")
    prior_note = ""
    if inferred:
        prior_note = f" (inferred from the {st.l1.upper()} cohort and correlated skills, not observed yet)"
    trap_txt = f"; recurring trap: '{trap['label']}' ({int(trap['errors'])} errors)" if trap else ""
    draft = (
        f"{st.name} ({st.l1.upper()}, {conf}): focus on {focus['label'].lower()}{prior_note}, "
        f"then {second['label'].lower()}{trap_txt}."
    )
    facts = {
        "student": st.name, "first_language": "Spanish" if st.l1 == "es" else "Portuguese", "how_well_known": conf,
        "focus_skill": focus["label"], "second_skill": second["label"],
        "focus_is_inferred_not_observed": inferred,
        "recurring_trap_word": trap["label"] if trap else None,
        "warmup_idea": WARMUPS[focus["skill"]],
    }
    k0 = int(order[0])
    return {
        "student_id": st.id, "name": st.name, "l1": st.l1, "kind": st.kind, "confidence": conf,
        "events_absorbed": summ["events_absorbed"],
        "focus": {"skill": focus["skill"], "label": focus["label"], "mastery": focus["mastery"],
                  "p_below_typical": round(float(p_below[k0]), 4), "excess_error_vs_typical": round(float(excess[k0]), 4),
                  "evidence_source": focus["shrinkage"]["evidence_source"]},
        "second_focus": {"skill": second["skill"], "label": second["label"], "mastery": second["mastery"]},
        "top_trap": trap,
        "tip_template": draft, "_facts": facts, "_below": p_below, "_excess": excess, "_mastery": np.array([r["mastery"] for r in rows]),
    }


async def build_brief(svc: LearnerService, student_ids: list[str], use_llm: bool, prose: ProseAdapter) -> dict:
    students = [svc.get(s) for s in student_ids]
    with svc.lock:
        cards = [_student_card(svc, st) for st in students]
    B = np.stack([c.pop("_below") for c in cards])  # (students, K) P(below typical learner)
    X = np.stack([c.pop("_excess") for c in cards])  # (students, K) excess error prob vs typical learner
    M = np.stack([c.pop("_mastery") for c in cards])
    class_excess = X.mean(axis=0)
    at_risk = (B > AT_RISK_PROB).sum(axis=0)
    top = np.argsort(-class_excess)[:3]
    l1s = np.array([st.l1 for st in students])
    blind_spots = []
    for k in top:
        es, pt = X[l1s == "es", k], X[l1s == "pt", k]
        l1_note = None
        if es.size and pt.size and abs(es.mean() - pt.mean()) > 0.02:
            l1_note = f"concentrated in the {'Spanish' if es.mean() > pt.mean() else 'Portuguese'} speakers"
        blind_spots.append({
            "skill": SKILLS[k], "label": SKILL_LABELS[SKILLS[k]],
            "class_excess_error_vs_typical": round(float(class_excess[k]), 4),
            "students_at_risk": int(at_risk[k]),
            "who": [students[i].name for i in np.flatnonzero(B[:, k] > AT_RISK_PROB)],
            "mean_mastery": round(float(M[:, k].mean()), 4), "l1_pattern": l1_note, "warmup": WARMUPS[SKILLS[k]],
        })
    n_es, n_pt = int((l1s == "es").sum()), int((l1s == "pt").sum())
    b0 = blind_spots[0]
    mix = f"Mixed class of {len(students)} ({n_es} Spanish, {n_pt} Portuguese speakers). "
    if b0["students_at_risk"] >= 2:
        headline = mix + (f"Shared blind spot: {b0['label'].lower()} ({b0['students_at_risk']} of {len(students)} at risk); "
                          f"open with: {b0['warmup']}")
    else:
        headline = mix + (f"No shared blind spot stands out; the room's smallest margin over a typical learner is "
                          f"{b0['label'].lower()}, so use the per-student cards. Optional opener: {b0['warmup']}")
    prose_source = "template"
    if use_llm:
        jobs = [({"class_size": len(students), "spanish_speakers": n_es, "portuguese_speakers": n_pt,
                  "shared_blind_spot": b0["label"], "students_at_risk": b0["students_at_risk"], "warmup": b0["warmup"]}, headline, 65)]
        jobs += [(c["_facts"], c["tip_template"]) for c in cards]
        polished = await prose.polish_many(jobs)
        headline, src0 = polished[0]
        for c, (txt, src) in zip(cards, polished[1:]):
            c["tip"], c["prose_source"] = txt, src
        sources = {src0, *(c["prose_source"] for c in cards)}
        prose_source = "lfm2.5-230m" if sources == {"lfm2.5-230m"} else ("mixed" if "lfm2.5-230m" in sources else "template")
    else:
        for c in cards:
            c["tip"], c["prose_source"] = c["tip_template"], "template"
    for c in cards:
        c.pop("_facts")
    return {
        "headline": headline,
        "class": {"size": len(students), "l1_mix": {"es": n_es, "pt": n_pt},
                  "known_vs_new": {"well_or_partially_known": sum(c["events_absorbed"] >= 15 for c in cards), "cold_or_warming": sum(c["events_absorbed"] < 15 for c in cards)}},
        "blind_spots": blind_spots,
        "cards": cards,
        "prose_source": prose_source,
        "llm": prose.status(),
        "method": ("Blind spots rank skills by the room's mean excess error probability over a typical learner (student at their "
                   "actual recall gap vs typical learner a day after practice). A student is 'at risk' on a skill when "
                   f"P(below the typical learner) = Phi((theta_typical - theta_eff) / sd) > {AT_RISK_PROB}."),
    }
