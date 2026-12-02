"""The 18 ESL grammar skills that the HLR lexemes were deterministically mapped to
(see scripts/build_hlr_slice.py). Order is the canonical skill index used everywhere."""

from __future__ import annotations

SKILLS: tuple[str, ...] = (
    "articles",
    "auxiliaries_modals",
    "be_verb",
    "conjunctions",
    "core_nouns",
    "determiners_quantifiers",
    "modifiers_adj_adv",
    "object_pronouns",
    "other_vocab",
    "past_tense_verbs",
    "plural_nouns",
    "possessive_determiners",
    "prepositions",
    "present_verbs",
    "question_relative_words",
    "subject_pronouns",
    "third_person_verbs",
    "verb_infinitives_gerunds",
)

SKILL_INDEX: dict[str, int] = {s: i for i, s in enumerate(SKILLS)}
K: int = len(SKILLS)

SKILL_LABELS: dict[str, str] = {
    "articles": "Articles (a / an / the)",
    "auxiliaries_modals": "Auxiliaries & modals (do / have / can)",
    "be_verb": "Verb 'to be'",
    "conjunctions": "Conjunctions",
    "core_nouns": "Core nouns",
    "determiners_quantifiers": "Determiners & quantifiers",
    "modifiers_adj_adv": "Adjectives & adverbs",
    "object_pronouns": "Object pronouns",
    "other_vocab": "Other vocabulary",
    "past_tense_verbs": "Past tense verbs",
    "plural_nouns": "Plural nouns",
    "possessive_determiners": "Possessives (my / his / their)",
    "prepositions": "Prepositions",
    "present_verbs": "Present simple verbs",
    "question_relative_words": "Question & relative words",
    "subject_pronouns": "Subject pronouns",
    "third_person_verbs": "3rd-person -s",
    "verb_infinitives_gerunds": "Infinitives & gerunds",
}

L1S: tuple[str, ...] = ("es", "pt")
L1_INDEX: dict[str, int] = {s: i for i, s in enumerate(L1S)}
