import type { EvidenceSource, ExerciseFormat, MasteryBand } from './types';

export function pct(v: number, decimals = 1): string {
  return `${(v * 100).toFixed(decimals)}%`;
}

export function pp(v: number, decimals = 1): string {
  const sign = v >= 0 ? '+' : '';
  return `${sign}${(v * 100).toFixed(decimals)} pp`;
}

export function num(v: number, decimals = 3): string {
  return v.toFixed(decimals);
}

export function formatHours(h: number | null): string {
  if (h === null || Number.isNaN(h)) return 'Never practiced';
  if (h < 1) return `${Math.max(1, Math.round(h * 60))}m ago`;
  if (h < 48) return `${h.toFixed(1)}h ago`;
  return `${(h / 24).toFixed(1)}d ago`;
}

export const FORMAT_META: Record<
  ExerciseFormat,
  { label: string; short: string; description: string; badgeClass: string }
> = {
  error_spot: {
    label: 'Error Spot',
    short: 'Error Spot',
    description: 'Identify the L1-transfer error inside a natural sentence',
    badgeClass: 'bg-orange-50 text-orange-700 border-orange-200',
  },
  fill_blank: {
    label: 'Fill in the Blank',
    short: 'Fill Blank',
    description: 'Select the exact grammatical form in context',
    badgeClass: 'bg-blue-50 text-blue-700 border-blue-200',
  },
  mini_dialogue: {
    label: 'Mini-Dialogue',
    short: 'Dialogue',
    description: 'Choose the natural conversational reply',
    badgeClass: 'bg-indigo-50 text-indigo-700 border-indigo-200',
  },
};

export const EVIDENCE_META: Record<
  EvidenceSource,
  { label: string; short: string; badgeClass: string; dotClass: string }
> = {
  'cohort prior only': {
    label: 'Cohort prior only',
    short: 'Prior only',
    badgeClass: 'bg-slate-100 text-slate-600 border-slate-200',
    dotClass: 'bg-slate-400',
  },
  'borrowed from correlated skills': {
    label: 'Borrowed from correlated skills',
    short: 'Borrowed (Σ)',
    badgeClass: 'bg-sky-50 text-sky-700 border-sky-200',
    dotClass: 'bg-sky-500',
  },
  'direct evidence': {
    label: 'Direct evidence',
    short: 'Direct',
    badgeClass: 'bg-emerald-50 text-emerald-700 border-emerald-200',
    dotClass: 'bg-emerald-500',
  },
  'teacher observation': {
    label: 'Teacher observation',
    short: 'Teacher obs',
    badgeClass: 'bg-violet-50 text-violet-700 border-violet-200',
    dotClass: 'bg-violet-500',
  },
  'direct + teacher evidence': {
    label: 'Direct + teacher evidence',
    short: 'Direct + Teacher',
    badgeClass: 'bg-teal-50 text-teal-700 border-teal-200',
    dotClass: 'bg-teal-500',
  },
};

export function bandColors(band: MasteryBand): {
  bar: string;
  text: string;
  pill: string;
} {
  if (band === 'solid') {
    return {
      bar: 'bg-emerald-600',
      text: 'text-emerald-700',
      pill: 'bg-emerald-50 text-emerald-700 border-emerald-200',
    };
  }
  if (band === 'developing') {
    return {
      bar: 'bg-amber-500',
      text: 'text-amber-700',
      pill: 'bg-amber-50 text-amber-700 border-amber-200',
    };
  }
  return {
    bar: 'bg-rose-600',
    text: 'text-rose-700',
    pill: 'bg-rose-50 text-rose-700 border-rose-200',
  };
}

export function masteryColor(m: number): { bar: string; text: string } {
  if (m >= 0.9) return { bar: 'bg-emerald-600', text: 'text-emerald-700' };
  if (m >= 0.8) return { bar: 'bg-amber-500', text: 'text-amber-700' };
  return { bar: 'bg-rose-600', text: 'text-rose-700' };
}

export const SHORT_SKILL_LABELS: Record<string, string> = {
  articles: 'Articles',
  auxiliaries_modals: 'Auxiliaries & modals',
  be_verb: "Verb 'to be'",
  conjunctions: 'Conjunctions',
  core_nouns: 'Core nouns',
  determiners_quantifiers: 'Determiners',
  modifiers_adj_adv: 'Adj & adverbs',
  object_pronouns: 'Object pronouns',
  other_vocab: 'Other vocab',
  past_tense_verbs: 'Past tense',
  plural_nouns: 'Plural nouns',
  possessive_determiners: 'Possessives',
  prepositions: 'Prepositions',
  present_verbs: 'Present simple',
  question_relative_words: 'Questions / rel.',
  subject_pronouns: 'Subject pronouns',
  third_person_verbs: '3rd-person -s',
  verb_infinitives_gerunds: 'Inf. & gerunds',
};
