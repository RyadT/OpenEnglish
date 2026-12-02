"""Stream the full 13M Duolingo HLR dataset, profile longitudinal user tracking,
and build the filtered Spanish/Portuguese -> English (Open English LATAM) slice.
"""

from __future__ import annotations

import csv
import gzip
import json
import os
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

RAW_PATH = Path("/Users/ryadtaleb/Code/OpenEnglish/data/raw/settles.acl16.learning_traces.13m.csv.gz")
OUT_DIR = Path("/Users/ryadtaleb/Code/OpenEnglish/data/processed")
SLICE_PATH = OUT_DIR / "hlr_en_latam.csv.gz"
PROFILE_PATH = OUT_DIR / "dataset_profile.json"

TAG_RE = re.compile(r"<([^>]+)>")


def parse_lexeme(lexeme_string: str) -> tuple[str, str, str]:
    """Return (surface, lemma, esl_skill) from an Apertium-style lexeme_string."""
    slash_idx = lexeme_string.find("/")
    lt_idx = lexeme_string.find("<")
    if slash_idx != -1 and lt_idx != -1 and slash_idx < lt_idx:
        surface = lexeme_string[:slash_idx]
        lemma = lexeme_string[slash_idx + 1 : lt_idx]
    elif lt_idx != -1:
        surface = lexeme_string[:lt_idx]
        lemma = surface
    else:
        surface = lexeme_string
        lemma = lexeme_string

    tags = TAG_RE.findall(lexeme_string)
    if not tags:
        return surface, lemma, "other_vocab"

    # Strip Apertium surface-form marker '*sf' if present
    clean_tags = [t for t in tags if not t.startswith("*")]
    if not clean_tags:
        return surface, lemma, "other_vocab"

    t0 = clean_tags[0]
    tset = set(clean_tags)

    if t0 == "pr":
        return surface, lemma, "prepositions"
    if t0 == "det":
        if "pos" in tset:
            return surface, lemma, "possessive_determiners"
        if "ind" in tset or "def" in tset:
            return surface, lemma, "articles"
        if "itg" in tset or "dem" in tset or "qnt" in tset:
            return surface, lemma, "determiners_quantifiers"
        return surface, lemma, "articles"
    if t0 == "prn":
        if "subj" in tset:
            return surface, lemma, "subject_pronouns"
        if "obj" in tset or "ref" in tset:
            return surface, lemma, "object_pronouns"
        if "pos" in tset:
            return surface, lemma, "possessive_determiners"
        if "itg" in tset or "rel" in tset:
            return surface, lemma, "question_relative_words"
        return surface, lemma, "subject_pronouns"
    if t0 in ("vbdo", "vbhaver", "vaux", "vbmod"):
        return surface, lemma, "auxiliaries_modals"
    if t0 == "vbser":
        return surface, lemma, "be_verb"
    if t0 == "vblex":
        if "past" in tset or "pp" in tset:
            return surface, lemma, "past_tense_verbs"
        if "p3" in tset and "sg" in tset:
            return surface, lemma, "third_person_verbs"
        if "inf" in tset or "ger" in tset or "pprs" in tset:
            return surface, lemma, "verb_infinitives_gerunds"
        return surface, lemma, "present_verbs"
    if t0 == "n":
        if "pl" in tset:
            return surface, lemma, "plural_nouns"
        return surface, lemma, "core_nouns"
    if t0 in ("cnjcoo", "cnjadv", "cnjsub"):
        return surface, lemma, "conjunctions"
    if t0 == "adv" and "itg" in tset:
        return surface, lemma, "question_relative_words"
    if t0 in ("adj", "adv", "predet"):
        return surface, lemma, "modifiers_adj_adv"
    if t0 in ("num", "ij", "np", "rel"):
        if t0 == "rel":
            return surface, lemma, "question_relative_words"
        return surface, lemma, "other_vocab"
    return surface, lemma, "other_vocab"


def quantiles(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {}
    s = sorted(vals)
    n = len(s)
    def q(p: float) -> float:
        idx = min(n - 1, max(0, int(round(p * (n - 1)))))
        return round(float(s[idx]), 3)
    return {"p10": q(0.1), "p25": q(0.25), "p50": q(0.5), "p75": q(0.75), "p90": q(0.9), "p99": q(0.99), "max": round(float(s[-1]), 3)}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    total_rows = 0
    min_ts = 10**18
    max_ts = 0
    lang_pairs: Counter[str] = Counter()

    # Stats for filtered slice (learning_language == 'en', ui_language in ('es', 'pt'))
    slice_rows = 0
    l1_rows: Counter[str] = Counter()
    l1_attempts: Counter[str] = Counter()
    l1_errors: Counter[str] = Counter()

    skill_l1_stats: dict[str, dict[str, list[int]]] = defaultdict(lambda: {"es": [0, 0, 0], "pt": [0, 0, 0]})
    unmapped_tags: Counter[str] = Counter()
    lexeme_cache: dict[str, tuple[str, str, str]] = {}

    # Per-user tracking: uid -> [l1, row_count, min_ts, max_ts, last_ts, distinct_sessions]
    user_l1: dict[str, str] = {}
    user_rows: Counter[str] = Counter()
    user_min_ts: dict[str, int] = {}
    user_max_ts: dict[str, int] = {}
    user_sessions: dict[str, set[int]] = defaultdict(set)
    user_skills: dict[str, set[str]] = defaultdict(set)

    delta_hours_sample: list[float] = []

    with gzip.open(RAW_PATH, "rt", encoding="utf-8", newline="") as fin, \
         gzip.open(SLICE_PATH, "wt", encoding="utf-8", newline="", compresslevel=5) as fout:
        reader = csv.reader(fin)
        header = next(reader)
        assert header == [
            "p_recall", "timestamp", "delta", "user_id", "learning_language",
            "ui_language", "lexeme_id", "lexeme_string", "history_seen",
            "history_correct", "session_seen", "session_correct"
        ], f"Unexpected header: {header}"

        writer = csv.writer(fout)
        writer.writerow([
            "timestamp", "delta", "user_id", "l1", "lexeme_id", "surface", "lemma",
            "skill", "history_seen", "history_correct", "session_seen", "session_correct", "p_recall"
        ])

        for row in reader:
            total_rows += 1
            p_recall, ts_s, delta_s, uid, ll, ui, lex_id, lex_str, h_seen, h_corr, s_seen_s, s_corr_s = row
            ts = int(ts_s)
            if ts < min_ts:
                min_ts = ts
            if ts > max_ts:
                max_ts = ts
            lang_pairs[f"{ui}->{ll}"] += 1

            if ll != "en" or ui not in ("es", "pt"):
                continue

            slice_rows += 1
            cached = lexeme_cache.get(lex_str)
            if cached is None:
                cached = parse_lexeme(lex_str)
                lexeme_cache[lex_str] = cached
            surface, lemma, skill = cached

            if skill == "other_vocab":
                tags = TAG_RE.findall(lex_str)
                unmapped_tags[",".join(tags[:2])] += 1

            s_seen = int(s_seen_s)
            s_corr = int(s_corr_s)
            errs = s_seen - s_corr

            l1_rows[ui] += 1
            l1_attempts[ui] += s_seen
            l1_errors[ui] += errs

            st = skill_l1_stats[skill][ui]
            st[0] += 1
            st[1] += s_seen
            st[2] += errs

            user_l1[uid] = ui
            user_rows[uid] += 1
            if uid not in user_min_ts or ts < user_min_ts[uid]:
                user_min_ts[uid] = ts
            if uid not in user_max_ts or ts > user_max_ts[uid]:
                user_max_ts[uid] = ts
            user_sessions[uid].add(ts)
            user_skills[uid].add(skill)

            if slice_rows % 50 == 0:
                delta_hours_sample.append(int(delta_s) / 3600.0)

            writer.writerow([
                ts_s, delta_s, uid, ui, lex_id, surface, lemma,
                skill, h_seen, h_corr, s_seen_s, s_corr_s, p_recall
            ])

    # Compute longitudinal user stats
    n_users = len(user_rows)
    l1_users = Counter(user_l1.values())
    rows_per_user = list(user_rows.values())
    sessions_per_user = [len(s) for s in user_sessions.values()]
    spans_days = [(user_max_ts[u] - user_min_ts[u]) / 86400.0 for u in user_rows]
    skills_per_user = [len(s) for s in user_skills.values()]

    multi_session_users = sum(1 for c in sessions_per_user if c >= 2)
    five_session_users = sum(1 for c in sessions_per_user if c >= 5)
    ten_session_users = sum(1 for c in sessions_per_user if c >= 10)
    twenty_session_users = sum(1 for c in sessions_per_user if c >= 20)
    warm_users_50rows = sum(1 for c in rows_per_user if c >= 50)
    heavy_users_200rows = sum(1 for c in rows_per_user if c >= 200)
    multi_day_users = sum(1 for d in spans_days if d >= 1.0)
    week_plus_users = sum(1 for d in spans_days if d >= 7.0)

    skill_summary = {}
    for sk in sorted(skill_l1_stats):
        es_r, es_s, es_e = skill_l1_stats[sk]["es"]
        pt_r, pt_s, pt_e = skill_l1_stats[sk]["pt"]
        skill_summary[sk] = {
            "es_rows": es_r,
            "es_attempts": es_s,
            "es_error_rate": round(es_e / es_s, 5) if es_s else None,
            "pt_rows": pt_r,
            "pt_attempts": pt_s,
            "pt_error_rate": round(pt_e / pt_s, 5) if pt_s else None,
            "es_minus_pt_pp": round(100.0 * ((es_e / es_s) - (pt_e / pt_s)), 3) if (es_s and pt_s) else None,
        }

    profile = {
        "raw_total_rows": total_rows,
        "date_range_utc": {
            "start": datetime.fromtimestamp(min_ts, tz=timezone.utc).isoformat(),
            "end": datetime.fromtimestamp(max_ts, tz=timezone.utc).isoformat(),
            "span_days": round((max_ts - min_ts) / 86400.0, 2),
        },
        "language_pairs": dict(lang_pairs.most_common()),
        "filtered_slice": {
            "definition": "learning_language == 'en' AND ui_language in ('es', 'pt')",
            "total_rows": slice_rows,
            "share_of_raw_pct": round(100.0 * slice_rows / total_rows, 2),
            "unique_lexemes": len(lexeme_cache),
            "l1_rows": dict(l1_rows),
            "l1_users": dict(l1_users),
            "l1_overall_error_rate": {
                k: round(l1_errors[k] / l1_attempts[k], 5) for k in ("es", "pt")
            },
            "slice_file_mb": round(os.path.getsize(SLICE_PATH) / 1e6, 2),
        },
        "user_tracking": {
            "unique_users": n_users,
            "users_with_2plus_sessions": multi_session_users,
            "users_with_5plus_sessions": five_session_users,
            "users_with_10plus_sessions": ten_session_users,
            "users_with_20plus_sessions": twenty_session_users,
            "users_with_50plus_rows": warm_users_50rows,
            "users_with_200plus_rows": heavy_users_200rows,
            "users_spanning_1plus_days": multi_day_users,
            "users_spanning_7plus_days": week_plus_users,
            "rows_per_user_quantiles": quantiles([float(x) for x in rows_per_user]),
            "sessions_per_user_quantiles": quantiles([float(x) for x in sessions_per_user]),
            "active_span_days_quantiles": quantiles(spans_days),
            "distinct_skills_per_user_quantiles": quantiles([float(x) for x in skills_per_user]),
            "delta_hours_quantiles_sampled": quantiles(delta_hours_sample),
        },
        "skills": skill_summary,
        "top_other_vocab_tags": dict(unmapped_tags.most_common(10)),
    }

    with open(PROFILE_PATH, "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2)

    print(json.dumps(profile, indent=2))


if __name__ == "__main__":
    main()
