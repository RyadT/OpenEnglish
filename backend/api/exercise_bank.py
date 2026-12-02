"""Curated Open English-style exercises: 18 skills x 3 remediation formats.

Each item targets a classic Spanish/Portuguese -> English transfer error and names the target
word it exercises. ``link_bank`` ties that word to the fitted HLR lexeme of the same skill, so the
exercise inherits a *data-estimated* difficulty beta (falling back to the skill mean, beta = 0, when
the word is not in the HLR vocabulary).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from ..engine.skills import SKILL_INDEX

# (id, skill, format, prompt, options, answer_index, target_word, explanation, l1_note)
_RAW: list[tuple] = [
    # ---------------------------------------------------------------- articles
    ("art-1", "articles", "error_spot", "Find the error: \"The life is very busy in São Paulo.\"",
     ["The life", "is very busy", "in", "São Paulo"], 0, "the",
     "General ideas take no article in English: \"Life is very busy…\"", "ES/PT use the article with general nouns (la vida / a vida)."),
    ("art-2", "articles", "fill_blank", "She works as ___ engineer at a startup.",
     ["a", "an", "the", "(no article)"], 1, "an",
     "Professions need a/an, and 'engineer' starts with a vowel sound: an engineer.", "ES/PT drop the article with jobs (Es ingeniera / É engenheira)."),
    ("art-3", "articles", "mini_dialogue", "A: \"What do you do?\"  B: …",
     ["I am teacher.", "I am a teacher.", "I am the teacher.", "I teacher."], 1, "a",
     "Use a/an before a singular job: I am a teacher.", "Soy profesor / Sou professor have no article."),
    # ---------------------------------------------------------------- auxiliaries & modals
    ("aux-1", "auxiliaries_modals", "error_spot", "Find the error: \"Do you can help me with the report?\"",
     ["Do you", "can help", "me with", "the report?"], 0, "can",
     "Modals make their own questions: Can you help me…?", "¿Puedes…? / Você pode…? has no auxiliary, so learners add 'do'."),
    ("aux-2", "auxiliaries_modals", "fill_blank", "___ you like coffee or tea?",
     ["Are", "Do", "Does", "Have"], 1, "do",
     "Present-simple questions with 'you' take 'do'.", "ES/PT form questions by intonation only (¿Te gusta…? / Você gosta…?)."),
    ("aux-3", "auxiliaries_modals", "mini_dialogue", "A: \"Have you finished the project?\"  B: …",
     ["Yes, I finished.", "Yes, I have.", "Yes, I did finished.", "Yes, I am."], 1, "have",
     "Short answers echo the auxiliary: Yes, I have.", "Sí, lo terminé / Sim, terminei answer with the main verb."),
    # ---------------------------------------------------------------- be
    ("be-1", "be_verb", "error_spot", "Find the error: \"I have 25 years and I live in Lima.\"",
     ["I have", "25 years", "and I live", "in Lima"], 0, "am",
     "Age uses 'be': I am 25 (years old).", "Tengo 25 años / Tenho 25 anos use 'have'."),
    ("be-2", "be_verb", "fill_blank", "We ___ hungry, let's order something.",
     ["have", "are", "is", "be"], 1, "are",
     "Hunger, thirst, cold use 'be': we are hungry.", "Tenemos hambre / Estamos com fome."),
    ("be-3", "be_verb", "mini_dialogue", "A: \"How old is your brother?\"  B: …",
     ["He has 30 years.", "He is 30 years old.", "He have 30.", "He is 30 years."], 1, "is",
     "He is 30 / He is 30 years old.", "Tiene 30 años / Tem 30 anos."),
    # ---------------------------------------------------------------- conjunctions
    ("cnj-1", "conjunctions", "error_spot", "Find the error: \"I was tired, because I went to bed early.\"",
     ["I was tired,", "because", "I went to bed", "early"], 1, "because",
     "The tiredness caused going to bed: use 'so' for the result.", "'Porque' vs 'por eso' / 'então' get swapped under pressure."),
    ("cnj-2", "conjunctions", "fill_blank", "I like coffee, ___ I don't like tea.",
     ["so", "but", "because", "or"], 1, "but",
     "Contrast takes 'but'.", "Pero / mas map directly; the risk is defaulting to 'and'."),
    ("cnj-3", "conjunctions", "mini_dialogue", "A: \"Do you want pizza or pasta?\"  B: …",
     ["Both, pizza or pasta.", "Either is fine with me.", "Neither pizza and pasta.", "Pizza but pasta."], 1, "or",
     "'Either is fine' accepts any option from an 'or' question.", "O / ou questions often get literal 'pizza or pasta' answers."),
    # ---------------------------------------------------------------- core nouns
    ("nou-1", "core_nouns", "error_spot", "Find the error: \"Can you give me an information about the course?\"",
     ["Can you", "give me", "an information", "about the course?"], 2, "information",
     "'Information' is uncountable: some information / a piece of information.", "Una información / uma informação are countable."),
    ("nou-2", "core_nouns", "fill_blank", "I need some ___ about the visa process.",
     ["advices", "advice", "an advice", "advise"], 1, "advice",
     "'Advice' is uncountable and 'advise' is the verb.", "Consejos / conselhos are plural and countable."),
    ("nou-3", "core_nouns", "mini_dialogue", "A: \"Where can I buy that novel?\"  B: …",
     ["At the library.", "At the bookstore.", "At the librery.", "At the book's."], 1, "library",
     "You buy books at a bookstore; a library lends them.", "False friend: librería / livraria = bookstore."),
    # ---------------------------------------------------------------- determiners & quantifiers
    ("det-1", "determiners_quantifiers", "error_spot", "Find the error: \"There are much people in the station today.\"",
     ["There are", "much people", "in the station", "today"], 1, "much",
     "Countable plurals take 'many' (or 'a lot of'): many people.", "Mucha gente / muita gente are singular, so 'much' feels right."),
    ("det-2", "determiners_quantifiers", "fill_blank", "How ___ money do you need for the trip?",
     ["many", "much", "lot", "few"], 1, "much",
     "Money is uncountable: how much money.", "¿Cuánto dinero? / Quanto dinheiro? use one word for both."),
    ("det-3", "determiners_quantifiers", "mini_dialogue", "A: \"Is there any milk left?\"  B: …",
     ["Yes, there is a few.", "Yes, there is a little.", "Yes, there are many.", "Yes, there is few."], 1, "little",
     "Uncountable nouns take 'a little'.", "Un poco / um pouco cover both 'a little' and 'a few'."),
    # ---------------------------------------------------------------- adjectives & adverbs
    ("mod-1", "modifiers_adj_adv", "error_spot", "Find the error: \"She is more tall than her sister.\"",
     ["She is", "more tall", "than", "her sister"], 1, "tall",
     "Short adjectives take -er: taller than.", "Más alta / mais alta always use 'more'."),
    ("mod-2", "modifiers_adj_adv", "fill_blank", "He speaks English very ___.",
     ["good", "well", "fine", "better"], 1, "well",
     "Verbs take the adverb 'well', not the adjective 'good'.", "Bien / bem vs bueno / bom are often merged into 'good'."),
    ("mod-3", "modifiers_adj_adv", "mini_dialogue", "A: \"What kind of car do you have?\"  B: …",
     ["A car red.", "A red car.", "A car of red.", "A reds car."], 1, "red",
     "Adjectives go before the noun and never take plural -s.", "Un coche rojo / um carro vermelho put the adjective after."),
    # ---------------------------------------------------------------- object pronouns
    ("obj-1", "object_pronouns", "error_spot", "Find the error: \"My boss explained me the problem this morning.\"",
     ["My boss", "explained me", "the problem", "this morning"], 1, "me",
     "'Explain' needs 'to': explained the problem to me.", "Me explicó / me explicou put the pronoun straight after the verb."),
    ("obj-2", "object_pronouns", "fill_blank", "I saw Ana at the mall and talked to ___.",
     ["she", "her", "hers", "herself"], 1, "her",
     "After a preposition use the object form: to her.", "Con ella / com ela keep the subject-like form."),
    ("obj-3", "object_pronouns", "mini_dialogue", "A: \"Did you see the new movie?\"  B: …",
     ["Yes, I saw it last night.", "Yes, I saw last night.", "Yes, I it saw last night.", "Yes, I saw him last night."], 0, "it",
     "English needs the object: I saw it.", "Sí, la vi / Sim, vi drop or move the object pronoun."),
    # ---------------------------------------------------------------- other vocabulary
    ("voc-1", "other_vocab", "error_spot", "Find the error: \"Hello! Nice to meet you to.\"",
     ["Hello!", "Nice", "to meet you", "to."], 3, "hello",
     "'Too' (also) has two o's: Nice to meet you too.", "Tú también / você também map to 'too', spelled like 'to'."),
    ("voc-2", "other_vocab", "fill_blank", "There are ___ students in my class (15).",
     ["fifty", "fifteen", "fiveteen", "five-teen"], 1, "fifteen",
     "15 = fifteen; 50 = fifty.", "Quince / quinze don't help with -teen vs -ty."),
    ("voc-3", "other_vocab", "mini_dialogue", "A: \"Thank you so much for your help!\"  B: …",
     ["Of nothing.", "You're welcome.", "For nothing.", "Is nothing."], 1, "welcome",
     "The standard reply is 'You're welcome' (or 'No problem').", "Literal 'de nada' -> 'of nothing'."),
    # ---------------------------------------------------------------- past tense
    ("pst-1", "past_tense_verbs", "error_spot", "Find the error: \"Yesterday I go to the beach with my friends.\"",
     ["Yesterday", "I go", "to the beach", "with my friends"], 1, "went",
     "Finished past time needs the past form: I went.", "Irregular past forms (fui / fui -> went) are memorised late."),
    ("pst-2", "past_tense_verbs", "fill_blank", "Last year we ___ to Cartagena for vacation.",
     ["go", "went", "have gone", "goes"], 1, "went",
     "'Last year' is finished time: simple past.", "Fuimos / fomos -> went, not 'have gone'."),
    ("pst-3", "past_tense_verbs", "mini_dialogue", "A: \"What did you do last weekend?\"  B: …",
     ["I visit my grandmother.", "I visited my grandmother.", "I have visited my grandmother.", "I did visited my grandmother."], 1, "visit",
     "Answer a 'did' question in the simple past: I visited.", "Visité / visitei; the -ed ending is often dropped in speech."),
    # ---------------------------------------------------------------- plural nouns
    ("plu-1", "plural_nouns", "error_spot", "Find the error: \"The people is very friendly here.\"",
     ["The people", "is", "very friendly", "here"], 1, "people",
     "'People' is plural: people are.", "La gente es / a gente é are singular."),
    ("plu-2", "plural_nouns", "fill_blank", "She has two ___ and a dog.",
     ["child", "childs", "children", "childrens"], 2, "children",
     "Irregular plural: child -> children.", "Regular -s plurals in ES/PT make 'childs' tempting."),
    ("plu-3", "plural_nouns", "mini_dialogue", "A: \"Can I help you?\"  B: …",
     ["I need new shoe.", "I need new shoes.", "I need a new shoes.", "I need news shoes."], 1, "shoes",
     "Pairs are plural, and adjectives never take -s.", "Unos zapatos nuevos / sapatos novos make adjectives plural."),
    # ---------------------------------------------------------------- possessives
    ("pos-1", "possessive_determiners", "error_spot", "Find the error: \"Maria calls his mother every Sunday.\"",
     ["Maria", "calls", "his mother", "every Sunday"], 2, "his",
     "The possessive matches the owner: Maria -> her mother.", "Su madre / sua mãe don't mark the owner's gender."),
    ("pos-2", "possessive_determiners", "fill_blank", "Carlos and ___ wife live in Bogotá.",
     ["her", "his", "their", "its"], 1, "his",
     "Carlos is the owner: his wife.", "Su esposa / sua esposa agree with 'esposa', not with Carlos."),
    ("pos-3", "possessive_determiners", "mini_dialogue", "A: \"Is this your sister's bag?\"  B: …",
     ["Yes, it's her bag.", "Yes, it's his bag.", "Yes, it's she bag.", "Yes, it's hers bag."], 0, "her",
     "Your sister -> her bag.", "The gender of the owner, not of the object, decides his/her."),
    # ---------------------------------------------------------------- prepositions
    ("pre-1", "prepositions", "error_spot", "Find the error: \"It depends of the weather.\"",
     ["It", "depends", "of", "the weather"], 2, "on",
     "Depend on, not depend of.", "Depende de / depende de map 'de' -> 'of'."),
    ("pre-2", "prepositions", "fill_blank", "I'm thinking ___ moving to Canada next year.",
     ["in", "on", "about", "of to"], 2, "about",
     "Think about (considering) a plan.", "Pensar en / pensar em -> 'think in'."),
    ("pre-3", "prepositions", "mini_dialogue", "A: \"When is the meeting?\"  B: …",
     ["In Monday at 10.", "On Monday at 10.", "At Monday in 10.", "In Monday on 10."], 1, "on",
     "Days take 'on', clock times take 'at'.", "El lunes / na segunda use a single preposition (or none)."),
    # ---------------------------------------------------------------- present simple
    ("prs-1", "present_verbs", "error_spot", "Find the error: \"I am agree with your idea.\"",
     ["I", "am agree", "with", "your idea"], 1, "agree",
     "'Agree' is a verb: I agree.", "Estoy de acuerdo / estou de acordo use 'be'."),
    ("prs-2", "present_verbs", "fill_blank", "We usually ___ dinner at 9 pm.",
     ["eat", "eats", "eating", "are eat"], 0, "eat",
     "Habits take the present simple: we eat.", "Cenamos / jantamos are one-word verbs, so the structure is new."),
    ("prs-3", "present_verbs", "mini_dialogue", "A: \"What do you do on weekends?\"  B: …",
     ["I'm play soccer.", "I play soccer.", "I playing soccer.", "I plays soccer."], 1, "play",
     "Routines: I play soccer.", "Mixing 'I'm' + base verb is common after learning the progressive."),
    # ---------------------------------------------------------------- question & relative words
    ("que-1", "question_relative_words", "error_spot", "Find the error: \"The man which lives next door is a doctor.\"",
     ["The man", "which", "lives next door", "is a doctor"], 1, "who",
     "People take 'who' (or 'that').", "Que / que covers who, which and that."),
    ("que-2", "question_relative_words", "fill_blank", "Excuse me, ___ is the bathroom?",
     ["What", "Where", "Which", "Who"], 1, "where",
     "Places: where.", "¿Dónde? / Onde? are rarely confused; 'what' sneaks in under pressure."),
    ("que-3", "question_relative_words", "mini_dialogue", "Which question gets the answer \"By bus, usually.\"?",
     ["How do you get to work?", "What do you get to work?", "Where do you get to work?", "Who do you get to work?"], 0, "how",
     "Means of transport: how.", "¿Cómo? / Como? map well, but 'what' is overused."),
    # ---------------------------------------------------------------- subject pronouns
    ("sub-1", "subject_pronouns", "error_spot", "Find the error: \"Is raining a lot today, so take an umbrella.\"",
     ["Is raining", "a lot today,", "so take", "an umbrella"], 0, "it",
     "English needs a subject: It is raining.", "Pro-drop: Está lloviendo / Está chovendo have no subject."),
    ("sub-2", "subject_pronouns", "fill_blank", "My parents are teachers. ___ work at a public school.",
     ["Them", "They", "Their", "Its"], 1, "they",
     "Subject position: they.", "Trabajan / trabalham carry the subject in the verb ending."),
    ("sub-3", "subject_pronouns", "mini_dialogue", "A: \"Where is Pedro?\"  B: …",
     ["Is in the kitchen.", "He is in the kitchen.", "Him is in the kitchen.", "His is in the kitchen."], 1, "he",
     "Always state the subject: He is…", "Está en la cocina / Está na cozinha drop 'he'."),
    # ---------------------------------------------------------------- 3rd-person -s
    ("thd-1", "third_person_verbs", "error_spot", "Find the error: \"She don't like spicy food.\"",
     ["She", "don't like", "spicy", "food"], 1, "likes",
     "Third person singular: she doesn't like.", "No le gusta / ela não gosta have no 3rd-person 'does'."),
    ("thd-2", "third_person_verbs", "fill_blank", "My brother ___ in a bank downtown.",
     ["work", "works", "working", "is work"], 1, "works",
     "He/she/it + verb-s: works.", "The -s is unstressed and easy to drop in speech."),
    ("thd-3", "third_person_verbs", "mini_dialogue", "A: \"Does your sister speak English?\"  B: …",
     ["Yes, she speak very well.", "Yes, she speaks very well.", "Yes, she speaking very well.", "Yes, she do speak very well."], 1, "speaks",
     "Answer with the -s form: she speaks.", "Habla / fala look like the base form 'speak'."),
    # ---------------------------------------------------------------- infinitives & gerunds
    ("inf-1", "verb_infinitives_gerunds", "error_spot", "Find the error: \"I enjoy to dance salsa on Fridays.\"",
     ["I enjoy", "to dance", "salsa", "on Fridays"], 1, "dance",
     "'Enjoy' takes -ing: I enjoy dancing.", "Disfruto bailar / gosto de dançar use the infinitive."),
    ("inf-2", "verb_infinitives_gerunds", "fill_blank", "I'm looking forward to ___ you next week.",
     ["see", "seeing", "saw", "seen"], 1, "seeing",
     "'Look forward to' + -ing.", "The 'to' looks like an infinitive marker."),
    ("inf-3", "verb_infinitives_gerunds", "mini_dialogue", "A: \"Why did you go to the pharmacy?\"  B: …",
     ["For buy medicine.", "To buy medicine.", "For to buy medicine.", "Buying medicine for."], 1, "buy",
     "Purpose: to + verb.", "Para comprar -> 'for buy'."),
]


@dataclass
class Exercise:
    id: str
    skill: str
    skill_idx: int
    format: str
    prompt: str
    options: list[str]
    answer: int
    target: str
    explanation: str
    l1_note: str
    beta: float = 0.0  # data-estimated difficulty (mean beta of the linked HLR lexemes)
    linked_items: list[int] | None = None  # HLR item indices sharing the target word and skill
    proxy_item: int = 0  # an item of the same skill (for skill lookups in the engine)

    def public(self) -> dict:
        d = asdict(self)
        d.pop("answer")
        d.pop("explanation")
        d.pop("proxy_item")
        d["linked_lexemes"] = len(self.linked_items or [])
        d.pop("linked_items")
        return d


def link_bank(items: pd.DataFrame, beta: np.ndarray) -> list[Exercise]:
    out = []
    surf = items["surface"].str.lower().to_numpy()
    lem = items["lemma"].str.lower().to_numpy()
    skill_idx = items["skill_idx"].to_numpy()
    for (eid, skill, fmt, prompt, options, answer, target, expl, note) in _RAW:
        k = SKILL_INDEX[skill]
        in_k = skill_idx == k
        match = np.flatnonzero(in_k & (surf == target.lower()))
        if match.size == 0:
            match = np.flatnonzero(in_k & (lem == target.lower()))
        out.append(Exercise(
            id=eid, skill=skill, skill_idx=k, format=fmt, prompt=prompt, options=list(options), answer=int(answer),
            target=target, explanation=expl, l1_note=note,
            beta=float(beta[match].mean()) if match.size else 0.0,
            linked_items=[int(x) for x in match],
            proxy_item=int(match[0]) if match.size else int(np.flatnonzero(in_k)[0]),
        ))
    return out
