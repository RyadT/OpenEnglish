import { useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowRight,
  Award,
  Brain,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Clock,
  Globe2,
  Info,
  Loader2,
  Plus,
  Sparkles,
  Target,
  TrendingDown,
  TrendingUp,
  XCircle,
} from 'lucide-react';
import { api } from '../api';
import { FormatBadge, HistoryTagBadge, L1Badge } from '../components/Badges';
import { SkillInspector } from '../components/SkillInspector';
import type {
  ExerciseFormat,
  L1Code,
  NextExerciseResponse,
  RespondResponse,
  StudentState,
  StudentSummary,
} from '../types';
import { FORMAT_META, masteryColor, pct, pp, SHORT_SKILL_LABELS } from '../utils';

interface PracticeViewProps {
  students: StudentSummary[];
  selectedStudentId: string | null;
  onSelectStudent: (id: string) => void;
  onStudentCreated: (student: StudentState) => void;
  onStudentUpdated: (summary: StudentSummary) => void;
  skillLabels: Record<string, string>;
}

const OPTION_LETTERS = ['A', 'B', 'C', 'D'];
const ALL_FORMATS: ExerciseFormat[] = ['error_spot', 'fill_blank', 'mini_dialogue'];

export function PracticeView({
  students,
  selectedStudentId,
  onSelectStudent,
  onStudentCreated,
  onStudentUpdated,
  skillLabels,
}: PracticeViewProps) {
  const [l1Filter, setL1Filter] = useState<'all' | L1Code>('all');
  const [customName, setCustomName] = useState('');
  const [creating, setCreating] = useState<L1Code | null>(null);

  const [studentState, setStudentState] = useState<StudentState | null>(null);
  const [nextEx, setNextEx] = useState<NextExerciseResponse | null>(null);
  const [selectedChoice, setSelectedChoice] = useState<number | null>(null);
  const [answerResult, setAnswerResult] = useState<RespondResponse | null>(null);

  const [loadingStage, setLoadingStage] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [showRationale, setShowRationale] = useState(true);
  const loadSeqRef = useRef(0);

  const filteredStudents = useMemo(() => {
    const list = l1Filter === 'all' ? students : students.filter((s) => s.l1 === l1Filter);
    // Keep newly created cold-start students right at the top for immediate testing
    return [...list].sort((a, b) => {
      if (a.kind !== b.kind) return a.kind === 'new' ? -1 : 1;
      return 0;
    });
  }, [students, l1Filter]);

  useEffect(() => {
    if (!selectedStudentId) return;
    const seq = ++loadSeqRef.current;
    setLoadingStage(true);
    setError(null);
    setAnswerResult(null);
    setSelectedChoice(null);
    void Promise.all([api.studentState(selectedStudentId), api.nextExercise(selectedStudentId)])
      .then(([st, ex]) => {
        if (loadSeqRef.current !== seq) return;
        setStudentState(st);
        setNextEx(ex);
      })
      .catch((err) => {
        if (loadSeqRef.current !== seq) return;
        setError(err instanceof Error ? err.message : 'Failed to load learner state');
      })
      .finally(() => {
        if (loadSeqRef.current === seq) setLoadingStage(false);
      });
  }, [selectedStudentId]);

  const handleCreateColdStart = async (l1: L1Code) => {
    setCreating(l1);
    setError(null);
    try {
      const created = await api.createStudent(l1, customName);
      setCustomName('');
      onStudentCreated(created);
      onSelectStudent(created.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not create cold-start learner');
    } finally {
      setCreating(null);
    }
  };

  const handleChooseOption = async (choiceIdx: number) => {
    if (!selectedStudentId || !nextEx || answerResult || submitting) return;
    setSelectedChoice(choiceIdx);
    setSubmitting(true);
    setError(null);
    try {
      const res = await api.respond(selectedStudentId, nextEx.exercise.id, choiceIdx);
      setAnswerResult(res);
      onStudentUpdated(res.student);
      // Fetch full updated state so the 18-skill inspector and error traps reflect live updates immediately
      const freshState = await api.studentState(selectedStudentId);
      setStudentState(freshState);
    } catch (err) {
      setSelectedChoice(null);
      setError(err instanceof Error ? err.message : 'Failed to submit answer');
    } finally {
      setSubmitting(false);
    }
  };

  const handleNextExercise = async () => {
    if (!selectedStudentId) return;
    setLoadingStage(true);
    setError(null);
    setAnswerResult(null);
    setSelectedChoice(null);
    try {
      const ex = await api.nextExercise(selectedStudentId);
      setNextEx(ex);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to fetch next exercise');
    } finally {
      setLoadingStage(false);
    }
  };

  const ex = nextEx?.exercise;
  const rat = nextEx?.rationale;

  return (
    <div className="grid grid-cols-1 gap-5 xl:grid-cols-12">
      {/* LEFT PANEL: Learner Switcher */}
      <aside className="xl:col-span-3">
        <div className="sticky top-[68px] rounded-xl border border-slate-200/90 bg-white shadow-2xs">
          {/* Cold-Start Creation Block */}
          <div className="border-b border-slate-100 p-3.5">
            <div className="flex items-center justify-between">
              <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                Learners ({students.length})
              </h2>
              <div className="inline-flex rounded-lg border border-slate-200 bg-slate-50 p-0.5 text-[11px]">
                {(['all', 'es', 'pt'] as const).map((f) => (
                  <button
                    key={f}
                    type="button"
                    onClick={() => setL1Filter(f)}
                    className={`rounded-md px-2 py-0.5 font-medium uppercase transition-colors ${
                      l1Filter === f
                        ? 'bg-white text-[#2563EB] shadow-2xs ring-1 ring-slate-200/70'
                        : 'text-slate-500 hover:text-slate-800'
                    }`}
                  >
                    {f}
                  </button>
                ))}
              </div>
            </div>

            <div className="mt-2.5 space-y-2">
              <input
                type="text"
                value={customName}
                onChange={(e) => setCustomName(e.target.value)}
                placeholder="Optional name for new learner…"
                maxLength={40}
                className="w-full rounded-lg border border-slate-200 bg-slate-50/60 px-2.5 py-1.5 text-xs text-slate-900 placeholder:text-slate-400 focus:border-[#2563EB] focus:bg-white focus:outline-none"
              />
              <div className="grid grid-cols-2 gap-1.5">
                <button
                  type="button"
                  disabled={creating !== null}
                  onClick={() => handleCreateColdStart('es')}
                  className="inline-flex items-center justify-center gap-1 rounded-lg border border-blue-200 bg-blue-50 px-2 py-1.5 text-[11px] font-semibold text-blue-700 transition-colors hover:bg-blue-100 disabled:opacity-50"
                >
                  {creating === 'es' ? (
                    <Loader2 className="h-3 w-3 animate-spin" />
                  ) : (
                    <Plus className="h-3 w-3" />
                  )}
                  New Cold-Start ES
                </button>
                <button
                  type="button"
                  disabled={creating !== null}
                  onClick={() => handleCreateColdStart('pt')}
                  className="inline-flex items-center justify-center gap-1 rounded-lg border border-orange-200 bg-orange-50 px-2 py-1.5 text-[11px] font-semibold text-orange-700 transition-colors hover:bg-orange-100 disabled:opacity-50"
                >
                  {creating === 'pt' ? (
                    <Loader2 className="h-3 w-3 animate-spin" />
                  ) : (
                    <Plus className="h-3 w-3" />
                  )}
                  New Cold-Start PT
                </button>
              </div>
            </div>
          </div>

          {/* Scrollable Learner Roster */}
          <div className="max-h-[calc(100vh-240px)] divide-y divide-slate-100 overflow-y-auto">
            {filteredStudents.map((s) => {
              const active = s.id === selectedStudentId;
              const mc = masteryColor(s.mean_mastery);
              return (
                <button
                  key={s.id}
                  type="button"
                  onClick={() => onSelectStudent(s.id)}
                  className={`flex w-full items-center justify-between gap-2 px-3.5 py-2.5 text-left transition-colors ${
                    active ? 'bg-blue-50/75' : 'hover:bg-slate-50'
                  }`}
                >
                  <div className="min-w-0">
                    <div className="flex items-center gap-1.5">
                      <span
                        className={`truncate text-xs font-semibold ${
                          active ? 'text-[#2563EB]' : 'text-slate-900'
                        }`}
                      >
                        {s.name}
                      </span>
                      <L1Badge l1={s.l1} size="xs" />
                      <HistoryTagBadge kind={s.kind} tag={s.history.history_tag} />
                    </div>
                    <div className="mt-1 flex items-center gap-2 text-[10px] text-slate-500 tabular-nums">
                      <span>
                        {s.events_absorbed} {s.events_absorbed === 1 ? 'event' : 'events'}
                      </span>
                      <span>·</span>
                      <span className="truncate">{s.confidence}</span>
                    </div>
                  </div>
                  <div className="shrink-0 text-right tabular-nums">
                    <div className={`text-xs font-bold ${mc.text}`}>{pct(s.mean_mastery)}</div>
                    <div className="text-[10px] text-slate-400">mean</div>
                  </div>
                </button>
              );
            })}
          </div>
        </div>
      </aside>

      {/* CENTER PANEL: Interactive Adaptive Exercise Stage */}
      <div className="space-y-4 xl:col-span-5">
        {error && (
          <div className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-xs text-rose-800">
            {error}
          </div>
        )}

        {/* Active Learner Summary Strip */}
        {studentState && (
          <div className="rounded-xl border border-slate-200/90 bg-white px-4 py-3 shadow-2xs">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <h2 className="text-base font-bold tracking-tight text-slate-900">
                  {studentState.name}
                </h2>
                <L1Badge l1={studentState.l1} />
                <HistoryTagBadge kind={studentState.kind} tag={studentState.history.history_tag} />
              </div>
              <div className="flex items-center gap-3 text-xs tabular-nums">
                <span className="text-slate-500">
                  Events: <strong className="text-slate-900">{studentState.events_absorbed}</strong>
                </span>
                <span className="text-slate-500">
                  Mean mastery:{' '}
                  <strong className={masteryColor(studentState.mean_mastery).text}>
                    {pct(studentState.mean_mastery)}
                  </strong>
                </span>
              </div>
            </div>
            <p className="mt-1 text-[11px] text-slate-500">
              {studentState.history.source}
              {studentState.kind === 'real' && (
                <>
                  {' '}
                  · {studentState.history.sessions} sessions over {studentState.history.span_days.toFixed(1)} days
                </>
              )}
            </p>
          </div>
        )}

        {/* Adaptive Exercise Card */}
        <section className="overflow-hidden rounded-xl border border-slate-200/90 bg-white shadow-2xs">
          {loadingStage && !ex ? (
            <div className="flex h-64 items-center justify-center gap-2 text-xs text-slate-500">
              <Loader2 className="h-4 w-4 animate-spin text-[#2563EB]" />
              Selecting optimal ZPD exercise via Thompson sampling…
            </div>
          ) : ex && rat ? (
            <>
              {/* Exercise Metadata Header */}
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 bg-slate-50/70 px-5 py-3">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="text-xs font-semibold text-slate-900">
                    {skillLabels[ex.skill] ?? ex.skill}
                  </span>
                  <FormatBadge format={ex.format} />
                  <span
                    title={rat.chosen_exercise.difficulty_source}
                    className="inline-flex items-center gap-1 rounded-md border border-slate-200 bg-white px-2 py-0.5 font-mono text-[11px] text-slate-700 tabular-nums"
                  >
                    β = {rat.chosen_exercise.difficulty_beta >= 0 ? '+' : ''}
                    {rat.chosen_exercise.difficulty_beta.toFixed(2)}
                  </span>
                </div>
                <div className="flex items-center gap-3 text-[11px] text-slate-600 tabular-nums">
                  <span
                    className="inline-flex items-center gap-1"
                    title="Hours since this learner last practiced this item or lexeme"
                  >
                    <Clock className="h-3 w-3 text-slate-400" />
                    Gap: {rat.chosen_exercise.recall_gap_hours.toFixed(0)}h
                  </span>
                  <span className="rounded-full bg-blue-50 px-2 py-0.5 font-semibold text-blue-700">
                    Pred. success: {pct(1 - rat.chosen_exercise.p_error_predictive, 0)}
                  </span>
                </div>
              </div>

              {/* Prompt & Options */}
              <div className="p-5">
                <p className="text-[11px] font-medium uppercase tracking-wider text-slate-400">
                  Exercise {ex.id.toUpperCase()}
                  {/* The target word gives the answer away, so reveal it only after answering */}
                  {answerResult && <> · Target “{ex.target}”</>}
                </p>
                <h3 className="mt-1.5 text-lg font-semibold leading-snug text-slate-900">
                  {ex.prompt}
                </h3>

                <div className="mt-4 grid grid-cols-1 gap-2.5 sm:grid-cols-2">
                  {ex.options.map((opt, idx) => {
                    const isChosen = selectedChoice === idx;
                    const isCorrectOpt = answerResult?.answer === idx;
                    let cardCls =
                      'border-slate-200 bg-white text-slate-800 hover:border-[#2563EB] hover:bg-blue-50/40';
                    let badgeCls = 'border-slate-200 bg-slate-50 text-slate-600';

                    if (answerResult) {
                      if (isCorrectOpt) {
                        cardCls = 'border-emerald-400 bg-emerald-50/80 text-emerald-950 ring-1 ring-emerald-200';
                        badgeCls = 'border-emerald-300 bg-emerald-600 text-white';
                      } else if (isChosen && !answerResult.correct) {
                        cardCls = 'border-rose-400 bg-rose-50/80 text-rose-950 ring-1 ring-rose-200';
                        badgeCls = 'border-rose-300 bg-rose-600 text-white';
                      } else {
                        cardCls = 'border-slate-200/70 bg-slate-50/50 text-slate-400';
                        badgeCls = 'border-slate-200 bg-slate-100 text-slate-400';
                      }
                    }

                    return (
                      <button
                        key={`${ex.id}-${idx}`}
                        type="button"
                        disabled={Boolean(answerResult) || submitting}
                        onClick={() => handleChooseOption(idx)}
                        className={`flex items-center gap-3 rounded-xl border px-3.5 py-3 text-left text-sm font-medium transition-all disabled:cursor-default ${cardCls}`}
                      >
                        <span
                          className={`flex h-6 w-6 shrink-0 items-center justify-center rounded-md border text-xs font-bold ${badgeCls}`}
                        >
                          {OPTION_LETTERS[idx]}
                        </span>
                        <span className="flex-1 leading-snug">{opt}</span>
                        {answerResult && isCorrectOpt && (
                          <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-600" />
                        )}
                        {answerResult && isChosen && !answerResult.correct && (
                          <XCircle className="h-4 w-4 shrink-0 text-rose-600" />
                        )}
                      </button>
                    );
                  })}
                </div>

                {/* Post-Answer Feedback, L1 Transfer Note & Live Posterior Spillover */}
                {answerResult && (
                  <div className="mt-5 space-y-3.5 border-t border-slate-100 pt-4">
                    {/* Correct / Incorrect Banner */}
                    <div
                      className={`rounded-xl border p-3.5 ${
                        answerResult.correct
                          ? 'border-emerald-200 bg-emerald-50/75'
                          : 'border-rose-200 bg-rose-50/75'
                      }`}
                    >
                      <div className="flex items-start justify-between gap-2">
                        <div className="flex items-center gap-2">
                          {answerResult.correct ? (
                            <CheckCircle2 className="h-4 w-4 text-emerald-600" />
                          ) : (
                            <XCircle className="h-4 w-4 text-rose-600" />
                          )}
                          <span
                            className={`text-sm font-semibold ${
                              answerResult.correct ? 'text-emerald-900' : 'text-rose-900'
                            }`}
                          >
                            {answerResult.correct ? 'Correct!' : 'Not quite — great signal for the model'}
                          </span>
                        </div>
                        <span className="text-[11px] font-medium text-slate-600 tabular-nums">
                          Model predicted {pct(1 - answerResult.predicted_p_error, 0)} success
                        </span>
                      </div>
                      <p className="mt-1.5 text-xs leading-relaxed text-slate-800">
                        {answerResult.explanation}
                      </p>
                      <div className="mt-2 flex items-start gap-1.5 rounded-lg bg-white/80 px-2.5 py-2 text-[11px] text-slate-700 ring-1 ring-slate-200/60">
                        <Globe2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#F97316]" />
                        <span>
                          <strong className="font-semibold text-slate-900">
                            ES/PT Transfer Note:
                          </strong>{' '}
                          {answerResult.l1_note}
                        </span>
                      </div>
                    </div>

                    {/* Live Posterior Update & Cross-Skill Spillover Card */}
                    <div className="rounded-xl border border-blue-200/80 bg-blue-50/40 p-3.5">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="flex items-center gap-1.5">
                          <Sparkles className="h-4 w-4 text-[#2563EB]" />
                          <h4 className="text-xs font-semibold text-slate-900">
                            Live Laplace Update & Cross-Skill Spillover
                          </h4>
                        </div>
                        <span className="font-mono text-[10px] text-slate-500">
                          τ²={answerResult.laplace_update.tau2} tempered · O(K²) conditioning
                        </span>
                      </div>

                      {/* Direct Skill Change */}
                      <div className="mt-2.5 rounded-lg border border-blue-200/70 bg-white px-3 py-2.5">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div>
                            <span className="text-[10px] font-semibold uppercase tracking-wide text-[#2563EB]">
                              Direct Skill Practiced
                            </span>
                            <div className="text-xs font-semibold text-slate-900">
                              {answerResult.posterior_change.direct.label}
                            </div>
                          </div>
                          <div className="text-right tabular-nums">
                            <div className="flex items-center justify-end gap-1.5 text-xs font-semibold">
                              <span className="text-slate-500">
                                {pct(answerResult.posterior_change.direct.mastery_before)}
                              </span>
                              <ArrowRight className="h-3 w-3 text-slate-400" />
                              <span className="text-slate-900">
                                {pct(answerResult.posterior_change.direct.mastery_after)}
                              </span>
                              <span
                                className={`inline-flex items-center gap-0.5 rounded px-1.5 py-0.5 text-[10px] font-bold ${
                                  answerResult.posterior_change.direct.delta >= 0
                                    ? 'bg-emerald-100 text-emerald-800'
                                    : 'bg-rose-100 text-rose-800'
                                }`}
                              >
                                {answerResult.posterior_change.direct.delta >= 0 ? (
                                  <TrendingUp className="h-2.5 w-2.5" />
                                ) : (
                                  <TrendingDown className="h-2.5 w-2.5" />
                                )}
                                {pp(answerResult.posterior_change.direct.delta)}
                              </span>
                            </div>
                            <div className="mt-0.5 text-[10px] text-slate-500">
                              Posterior SD σ: {answerResult.posterior_change.direct.theta_sd_before.toFixed(3)} →{' '}
                              <strong className="text-slate-700">
                                {answerResult.posterior_change.direct.theta_sd_after.toFixed(3)}
                              </strong>
                            </div>
                          </div>
                        </div>
                      </div>

                      {/* Spillover Skills */}
                      <div className="mt-2.5">
                        <p className="text-[10px] font-semibold uppercase tracking-wide text-slate-500">
                          Correlated skills moved from this single answer (via Σ)
                        </p>
                        <div className="mt-1.5 grid grid-cols-1 gap-1.5 sm:grid-cols-2">
                          {answerResult.posterior_change.spillover.slice(0, 4).map((sp) => (
                            <div
                              key={sp.skill}
                              className="flex items-center justify-between gap-2 rounded-lg border border-slate-200/70 bg-white px-2.5 py-1.5 text-[11px]"
                            >
                              <div className="min-w-0">
                                <div className="truncate font-medium text-slate-800">
                                  {SHORT_SKILL_LABELS[sp.skill] ?? sp.label}
                                </div>
                                <div className="font-mono text-[10px] text-slate-400">
                                  r = {sp.prior_correlation.toFixed(2)}
                                </div>
                              </div>
                              <div className="shrink-0 text-right tabular-nums">
                                <div className="font-semibold text-slate-700">
                                  {pct(sp.mastery_after)}
                                </div>
                                <div
                                  className={`text-[10px] font-semibold ${
                                    sp.delta >= 0 ? 'text-emerald-700' : 'text-rose-700'
                                  }`}
                                >
                                  {pp(sp.delta, 2)}
                                </div>
                              </div>
                            </div>
                          ))}
                        </div>
                      </div>

                      {/* Format Bandit Delayed Reward Badge */}
                      {answerResult.format_reward && (
                        <div className="mt-2.5 flex items-center justify-between gap-2 rounded-lg border border-indigo-200 bg-indigo-50/75 px-3 py-2 text-[11px] text-indigo-900">
                          <div className="flex items-center gap-1.5">
                            <Award className="h-3.5 w-3.5 text-indigo-600" />
                            <span>
                              <strong>Format Bandit Delayed Reward:</strong>{' '}
                              {FORMAT_META[answerResult.format_reward.format].label} received{' '}
                              <span className="font-mono font-semibold">
                                r = {answerResult.format_reward.reward.toFixed(0)}
                              </span>{' '}
                              ({answerResult.format_reward.meaning})
                            </span>
                          </div>
                        </div>
                      )}
                    </div>

                    {/* Next Exercise CTA */}
                    <div className="flex justify-end">
                      <button
                        type="button"
                        onClick={handleNextExercise}
                        disabled={loadingStage}
                        className="inline-flex items-center gap-2 rounded-xl bg-[#2563EB] px-4 py-2.5 text-xs font-semibold text-white shadow-xs transition-colors hover:bg-blue-700 disabled:opacity-50"
                      >
                        {loadingStage ? (
                          <Loader2 className="h-3.5 w-3.5 animate-spin" />
                        ) : (
                          <ArrowRight className="h-3.5 w-3.5" />
                        )}
                        Next Recommended Exercise
                      </button>
                    </div>
                  </div>
                )}

                {!answerResult && (
                  <div className="mt-4 flex items-center justify-between border-t border-slate-100 pt-3">
                    <span className="text-[11px] text-slate-400">
                      Choose an option to trigger the live Laplace posterior update.
                    </span>
                    <button
                      type="button"
                      onClick={handleNextExercise}
                      disabled={loadingStage}
                      className="inline-flex items-center gap-1 text-[11px] font-medium text-[#2563EB] hover:text-blue-800"
                    >
                      Resample Thompson draw
                      <ArrowRight className="h-3 w-3" />
                    </button>
                  </div>
                )}
              </div>
            </>
          ) : null}
        </section>

        {/* Inspectable "Why this exercise?" Statistical Rationale */}
        {rat && (
          <section className="rounded-xl border border-slate-200/90 bg-white shadow-2xs">
            <button
              type="button"
              onClick={() => setShowRationale((v) => !v)}
              className="flex w-full items-center justify-between px-4 py-3 text-left"
            >
              <div className="flex items-center gap-2">
                <Brain className="h-4 w-4 text-[#2563EB]" />
                <h3 className="text-sm font-semibold text-slate-900">
                  Why this exercise? <span className="font-normal text-slate-500">Statistical Rationale</span>
                </h3>
              </div>
              {showRationale ? (
                <ChevronUp className="h-4 w-4 text-slate-400" />
              ) : (
                <ChevronDown className="h-4 w-4 text-slate-400" />
              )}
            </button>

            {showRationale && (
              <div className="space-y-4 border-t border-slate-100 px-4 py-3.5">
                <p className="rounded-lg bg-slate-50 px-3 py-2.5 text-xs leading-relaxed text-slate-700">
                  {rat.summary}
                </p>

                {/* Key Thompson / ZPD Metrics */}
                <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4">
                  <div className="rounded-lg border border-slate-200/80 bg-white p-2.5 tabular-nums">
                    <div className="text-[10px] font-medium text-slate-500">Thompson Draw θ̃</div>
                    <div className="mt-0.5 font-mono text-sm font-bold text-slate-900">
                      {rat.skill_choice.theta_draw.toFixed(2)}
                    </div>
                    <div className="text-[10px] text-slate-400">
                      m={rat.skill_choice.theta_mean.toFixed(2)} ± {rat.skill_choice.theta_sd.toFixed(2)}
                    </div>
                  </div>
                  <div className="rounded-lg border border-slate-200/80 bg-white p-2.5 tabular-nums">
                    <div className="text-[10px] font-medium text-slate-500">ZPD Score (~72.5%)</div>
                    <div className="mt-0.5 font-mono text-sm font-bold text-[#2563EB]">
                      {rat.skill_choice.zpd_score.toFixed(2)}
                    </div>
                    <div className="text-[10px] text-slate-400">
                      draw P(ok)={pct(rat.skill_choice.p_success_draw, 0)}
                    </div>
                  </div>
                  <div className="rounded-lg border border-slate-200/80 bg-white p-2.5 tabular-nums">
                    <div className="text-[10px] font-medium text-slate-500">Cross-Skill Info Gain</div>
                    <div className="mt-0.5 font-mono text-sm font-bold text-emerald-700">
                      {rat.skill_choice.info_gain.toFixed(3)}
                    </div>
                    <div className="text-[10px] text-slate-400">
                      need={rat.skill_choice.need.toFixed(2)}
                    </div>
                  </div>
                  <div className="rounded-lg border border-slate-200/80 bg-white p-2.5 tabular-nums">
                    <div className="text-[10px] font-medium text-slate-500">Mastery Estimate</div>
                    <div className="mt-0.5 font-mono text-sm font-bold text-slate-900">
                      {pct(rat.skill_choice.mastery_mean)}
                    </div>
                    <div className="text-[10px] text-slate-400">
                      {rat.skill_choice.candidates_considered} candidates
                    </div>
                  </div>
                </div>

                {/* Spillover Targets */}
                <div>
                  <div className="flex items-center gap-1.5 text-[11px] font-semibold text-slate-700">
                    <Target className="h-3.5 w-3.5 text-sky-600" />
                    Expected Cross-Skill Uncertainty Reduction
                  </div>
                  <div className="mt-1.5 flex flex-wrap gap-1.5">
                    {rat.skill_choice.spillover.map((sp) => (
                      <span
                        key={sp.skill}
                        className="inline-flex items-center gap-1.5 rounded-full border border-sky-200 bg-sky-50 px-2.5 py-1 text-[11px] text-sky-800 tabular-nums"
                      >
                        <span className="font-medium">
                          {SHORT_SKILL_LABELS[sp.skill] ?? sp.skill}
                        </span>
                        <span className="font-mono text-[10px] text-sky-600">
                          r={sp.correlation.toFixed(2)} · ΔVar {sp.variance_reduction.toFixed(3)}
                        </span>
                      </span>
                    ))}
                  </div>
                </div>

                {/* Contextual Format Bandit */}
                <div>
                  <div className="flex items-center justify-between text-[11px]">
                    <span className="font-semibold text-slate-700">
                      Contextual Format Bandit (Thompson Sampling)
                    </span>
                    <span className="inline-flex items-center gap-1 text-[10px] text-slate-400">
                      <Info className="h-3 w-3" />
                      Reward = no error recurrence on next attempt
                    </span>
                  </div>
                  <div className="mt-2 space-y-2">
                    {ALL_FORMATS.map((fmt) => {
                      const chosen = rat.format_choice.format === fmt;
                      const meanP = rat.format_choice.p_no_recurrence[fmt];
                      const drawP = rat.format_choice.thompson_draws[fmt];
                      const obs = rat.format_choice.observations[fmt];
                      return (
                        <div
                          key={fmt}
                          className={`rounded-lg border px-3 py-2 ${
                            chosen
                              ? 'border-blue-300 bg-blue-50/50'
                              : 'border-slate-200/70 bg-slate-50/40'
                          }`}
                        >
                          <div className="flex items-center justify-between text-[11px]">
                            <div className="flex items-center gap-2">
                              <span className="font-semibold text-slate-900">
                                {FORMAT_META[fmt].label}
                              </span>
                              {chosen && (
                                <span className="rounded bg-[#2563EB] px-1.5 py-0.5 text-[9px] font-bold uppercase text-white">
                                  Selected
                                </span>
                              )}
                            </div>
                            <div className="flex items-center gap-3 font-mono text-[10px] text-slate-600 tabular-nums">
                              <span>mean {pct(meanP, 1)}</span>
                              <span className="font-semibold text-slate-900">
                                draw {pct(drawP, 1)}
                              </span>
                              <span className="text-slate-400">{obs} obs</span>
                            </div>
                          </div>
                          <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-slate-200/70">
                            <div
                              className={`h-full rounded-full transition-all ${
                                chosen ? 'bg-[#2563EB]' : 'bg-slate-400'
                              }`}
                              style={{ width: `${Math.round(drawP * 100)}%` }}
                            />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              </div>
            )}
          </section>
        )}
      </div>

      {/* RIGHT PANEL: 18-Skill Posterior & Error Traps Inspector */}
      <div className="xl:col-span-4">
        {studentState ? (
          <SkillInspector
            student={studentState}
            lastChange={answerResult?.posterior_change ?? null}
          />
        ) : (
          <div className="flex h-64 items-center justify-center rounded-xl border border-slate-200 bg-white text-xs text-slate-500">
            Select a learner to inspect their 18-skill Bayesian posterior.
          </div>
        )}
      </div>
    </div>
  );
}
