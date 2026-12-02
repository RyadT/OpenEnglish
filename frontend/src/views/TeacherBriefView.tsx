import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  AlertCircle,
  ArrowRight,
  CheckCircle2,
  Cpu,
  Flame,
  Info,
  Loader2,
  MessageSquareText,
  Plus,
  Sparkles,
  ThumbsDown,
  ThumbsUp,
  UserPlus,
  Users,
  X,
} from 'lucide-react';
import { api } from '../api';
import { EvidenceBadge, HistoryTagBadge, L1Badge } from '../components/Badges';
import type {
  L1Code,
  StudentState,
  StudentSummary,
  TeacherBriefResponse,
  TeacherFeedbackUpdate,
} from '../types';
import { masteryColor, pct, pp, SHORT_SKILL_LABELS } from '../utils';

interface TeacherBriefViewProps {
  students: StudentSummary[];
  skills: Array<{ key: string; label: string }>;
  llmAvailable: boolean | null;
  onStudentCreated: (student: StudentState) => void;
  onRefreshStudents: () => Promise<void>;
}

const INFERRED_SOURCES = new Set(['cohort prior only', 'borrowed from correlated skills']);

// Default demo room: 3 ES + 2 PT held-out learners with short, medium and long histories. Picked
// because its brief shows what the feature is for: a shared blind spot (subject pronouns, 3 of 5
// at risk) concentrated in the Spanish speakers, a classic pro-drop transfer error. About 60% of
// all possible 3 ES + 2 PT rooms have a shared blind spot; this one makes it easy to see.
// If the demo learners are regenerated and these ids no longer exist, the heuristic below is used.
const DEMO_ROOM_IDS = ['real-es-03', 'real-es-09', 'real-es-10', 'real-pt-05', 'real-pt-17'];

export function TeacherBriefView({
  students,
  skills,
  llmAvailable,
  onStudentCreated,
  onRefreshStudents,
}: TeacherBriefViewProps) {
  const [roomIds, setRoomIds] = useState<string[]>([]);
  const [useLlm, setUseLlm] = useState(false);
  const [brief, setBrief] = useState<TeacherBriefResponse | null>(null);
  const [loadingBrief, setLoadingBrief] = useState(false);
  const [addingCold, setAddingCold] = useState<L1Code | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [showMethod, setShowMethod] = useState(false);

  // Per-card optional skill selector & feedback status
  const [cardSkillOverride, setCardSkillOverride] = useState<Record<string, string>>({});
  const [submittingFeedback, setSubmittingFeedback] = useState<string | null>(null);
  const [lastFeedbackByStudent, setLastFeedbackByStudent] = useState<
    Record<string, TeacherFeedbackUpdate>
  >({});

  const buildMixedRoomIds = useCallback((pool: StudentSummary[]) => {
    if (DEMO_ROOM_IDS.every((id) => pool.some((s) => s.id === id))) return [...DEMO_ROOM_IDS];
    const es = pool.filter((s) => s.l1 === 'es');
    const pt = pool.filter((s) => s.l1 === 'pt');
    const pick = (group: StudentSummary[], count: number) => {
      const chosen: StudentSummary[] = [];
      // Prefer mix of well-known (longer) and short/partially-known
      const known = group.filter((s) => s.events_absorbed >= 50);
      const shorter = group.filter((s) => s.events_absorbed < 50);
      if (known[0]) chosen.push(known[0]);
      if (shorter[0]) chosen.push(shorter[0]);
      for (const s of group) {
        if (chosen.length >= count) break;
        if (!chosen.some((c) => c.id === s.id)) chosen.push(s);
      }
      return chosen.slice(0, count).map((s) => s.id);
    };
    return [...pick(es, 3), ...pick(pt, 2)];
  }, []);

  const buildStrugglingRoomIds = useCallback((pool: StudentSummary[]) => {
    const byMastery = (a: StudentSummary, b: StudentSummary) => a.mean_mastery - b.mean_mastery;
    const es = pool.filter((s) => s.l1 === 'es').sort(byMastery);
    const pt = pool.filter((s) => s.l1 === 'pt').sort(byMastery);
    const chosen = [...es.slice(0, 3), ...pt.slice(0, 2)].map((s) => s.id);
    if (chosen.length < 5) {
      for (const s of [...pool].sort(byMastery)) {
        if (chosen.length >= 5) break;
        if (!chosen.includes(s.id)) chosen.push(s.id);
      }
    }
    return chosen;
  }, []);

  // Pre-select the illustrative mixed drop-in class of 5 students (DEMO_ROOM_IDS, else the heuristic)
  useEffect(() => {
    if (students.length === 0) return;
    setRoomIds((prev) => {
      const valid = prev.filter((id) => students.some((s) => s.id === id));
      if (valid.length >= 2) return valid;
      return buildMixedRoomIds(students);
    });
  }, [students, buildMixedRoomIds]);

  const fetchBrief = useCallback(async (ids: string[], llm: boolean) => {
    if (ids.length < 2) return;
    setLoadingBrief(true);
    setError(null);
    try {
      const res = await api.teacherBrief(ids, llm);
      setBrief(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to build teacher brief');
    } finally {
      setLoadingBrief(false);
    }
  }, []);

  useEffect(() => {
    if (roomIds.length >= 2) {
      void fetchBrief(roomIds, useLlm);
    }
  }, [roomIds, useLlm, fetchBrief]);

  const roomStudents = useMemo(
    () => roomIds.map((id) => students.find((s) => s.id === id)).filter(Boolean) as StudentSummary[],
    [roomIds, students],
  );

  const availableToAdd = useMemo(
    () =>
      students
        .filter((s) => !roomIds.includes(s.id))
        .sort((a, b) => a.mean_mastery - b.mean_mastery),
    [students, roomIds],
  );

  const handleAddStudent = (id: string) => {
    if (!id || roomIds.includes(id) || roomIds.length >= 8) return;
    setRoomIds((prev) => [...prev, id]);
  };

  const handleRemoveStudent = (id: string) => {
    if (roomIds.length <= 2) return;
    setRoomIds((prev) => prev.filter((x) => x !== id));
  };

  const handleAddColdStartToRoom = async (l1: L1Code) => {
    if (roomIds.length >= 8) return;
    setAddingCold(l1);
    setError(null);
    try {
      const created = await api.createStudent(l1);
      onStudentCreated(created);
      setRoomIds((prev) => (prev.length < 8 ? [...prev, created.id] : prev));
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not create cold-start student');
    } finally {
      setAddingCold(null);
    }
  };

  const handleTeacherFeedback = async (
    studentId: string,
    skill: string,
    observation: 'struggled' | 'mastered_in_speech',
  ) => {
    const key = `${studentId}:${observation}`;
    setSubmittingFeedback(key);
    setError(null);
    try {
      const res = await api.teacherFeedback([{ student_id: studentId, skill, observation }]);
      const upd = res.updates[0];
      if (upd) {
        setLastFeedbackByStudent((prev) => ({ ...prev, [studentId]: upd }));
      }
      // Refresh both the student roster and the live Teacher Brief!
      await Promise.all([onRefreshStudents(), fetchBrief(roomIds, useLlm)]);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to log teacher observation');
    } finally {
      setSubmittingFeedback(null);
    }
  };

  return (
    <div className="space-y-5">
      {/* DROP-IN ROOM BUILDER */}
      <section className="rounded-xl border border-slate-200/90 bg-white p-4 shadow-2xs sm:p-5">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <div className="flex items-center gap-2">
              <Users className="h-4 w-4 text-[#2563EB]" />
              <h2 className="text-sm font-semibold text-slate-900">
                Drop-In Live Class Room Builder{' '}
                <span className="font-normal text-slate-500">({roomIds.length}/8 students)</span>
              </h2>
            </div>
            <p className="mt-0.5 text-xs text-slate-500">
              Any teacher can walk into a 24/7 mixed ES/PT group class and get a calibrated 30-second briefing — even when cold-start learners drop in.
            </p>
          </div>

          {/* Local LFM2.5 Toggle */}
          <div className="flex flex-wrap items-center gap-2.5">
            <label
              className="inline-flex cursor-pointer items-center gap-2 rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-100"
              title={
                llmAvailable
                  ? 'Local LFM2.5-230M server detected — rephrases deterministic fact templates with hallucination guard.'
                  : 'Local LFM2.5-230M offline — runs deterministic template fallback cleanly. Start with: mlx_lm.server --model ./LFM2.5-230M-mlx-8bit --port 8092'
              }
            >
              <input
                type="checkbox"
                checked={useLlm}
                onChange={(e) => setUseLlm(e.target.checked)}
                className="h-3.5 w-3.5 rounded border-slate-300 text-[#2563EB] focus:ring-[#2563EB]"
              />
              <Cpu className="h-3.5 w-3.5 text-slate-500" />
              <span>Polish tips with local LFM2.5-230M</span>
            </label>

            {brief && (
              <span
                title={
                  brief.prose_source === 'template'
                    ? 'Deterministic fact-complete templates (start mlx_lm.server on port 8092 to enable LFM2.5 rephrasing)'
                    : 'Prose polished by local LFM2.5-230M with number-hallucination verification'
                }
                className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-1 text-[11px] font-medium ${
                  brief.prose_source === 'lfm2.5-230m'
                    ? 'border-blue-200 bg-blue-50 text-blue-700'
                    : brief.prose_source === 'mixed'
                      ? 'border-amber-200 bg-amber-50 text-amber-700'
                      : 'border-slate-200 bg-slate-100 text-slate-600'
                }`}
              >
                prose: <strong className="font-mono">{brief.prose_source}</strong>
              </span>
            )}
          </div>
        </div>

        {/* Active Room Chips */}
        <div className="mt-3.5 flex flex-wrap items-center gap-2">
          {roomStudents.map((st) => (
            <div
              key={st.id}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50/90 py-1 pl-2.5 pr-1.5 text-xs shadow-2xs"
            >
              <span className="font-semibold text-slate-900">{st.name}</span>
              <L1Badge l1={st.l1} size="xs" />
              <HistoryTagBadge kind={st.kind} tag={st.history.history_tag} />
              <span className={`text-[10px] font-medium tabular-nums ${masteryColor(st.mean_mastery)}`}>
                {pct(st.mean_mastery)}
              </span>
              <span className="text-[10px] text-slate-400 tabular-nums">{st.events_absorbed} ev</span>
              <button
                type="button"
                disabled={roomIds.length <= 2}
                onClick={() => handleRemoveStudent(st.id)}
                title={roomIds.length <= 2 ? 'Minimum 2 students in a group class' : `Remove ${st.name}`}
                className="ml-0.5 rounded p-0.5 text-slate-400 transition-colors hover:bg-slate-200 hover:text-slate-700 disabled:opacity-30"
              >
                <X className="h-3 w-3" />
              </button>
            </div>
          ))}
        </div>

        {/* Room Controls: Add existing student + 1-click Add Cold-Start */}
        <div className="mt-3 flex flex-wrap items-center gap-2 border-t border-slate-100 pt-3">
          <div className="flex items-center gap-1.5">
            <UserPlus className="h-3.5 w-3.5 text-slate-400" />
            <select
              aria-label="Add learner to drop-in room"
              defaultValue=""
              disabled={roomIds.length >= 8 || availableToAdd.length === 0}
              onChange={(e) => {
                handleAddStudent(e.target.value);
                e.target.value = '';
              }}
              className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs text-slate-700 focus:border-[#2563EB] focus:outline-none disabled:opacity-50"
            >
              <option value="" disabled>
                {roomIds.length >= 8 ? 'Room full (8/8 max)' : '+ Add learner from roster…'}
              </option>
              {availableToAdd.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.name} ({s.l1.toUpperCase()} · {pct(s.mean_mastery)} · {s.kind === 'new' ? 'cold start' : `${s.events_absorbed} ev`})
                </option>
              ))}
            </select>
          </div>

          <button
            type="button"
            disabled={students.length < 2}
            onClick={() => setRoomIds(buildStrugglingRoomIds(students))}
            title="Load 5 lowest-mastery learners (3 ES + 2 PT) to inspect shared room blind spots"
            className="inline-flex items-center gap-1 rounded-lg border border-rose-200 bg-rose-50 px-2.5 py-1.5 text-xs font-medium text-rose-700 transition-colors hover:bg-rose-100 disabled:opacity-50"
          >
            <Flame className="h-3 w-3" />
            Struggling Room
          </button>

          <button
            type="button"
            disabled={students.length < 2}
            onClick={() => setRoomIds(buildMixedRoomIds(students))}
            title="Reset to the default mixed ES/PT room"
            className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs font-medium text-slate-700 transition-colors hover:bg-slate-100 disabled:opacity-50"
          >
            <Users className="h-3 w-3" />
            Mixed Room
          </button>

          <button
            type="button"
            disabled={roomIds.length >= 8 || addingCold !== null}
            onClick={() => handleAddColdStartToRoom('es')}
            className="inline-flex items-center gap-1 rounded-lg border border-blue-200 bg-blue-50 px-2.5 py-1.5 text-xs font-medium text-blue-700 transition-colors hover:bg-blue-100 disabled:opacity-50"
          >
            {addingCold === 'es' ? (
              <Loader2 className="h-3 w-3 animate-spin" />
            ) : (
              <Plus className="h-3 w-3" />
            )}
            Add Cold-Start ES to Class
          </button>

          <button
            type="button"
            disabled={roomIds.length >= 8 || addingCold !== null}
            onClick={() => handleAddColdStartToRoom('pt')}
            className="inline-flex items-center gap-1 rounded-lg border border-orange-200 bg-orange-50 px-2.5 py-1.5 text-xs font-medium text-orange-700 transition-colors hover:bg-orange-100 disabled:opacity-50"
          >
            {addingCold === 'pt' ? (
              <Loader2 className="h-3 w-3 animate-spin" />
            ) : (
              <Plus className="h-3 w-3" />
            )}
            Add Cold-Start PT to Class
          </button>

          {!llmAvailable && (
            <span className="ml-auto hidden text-[11px] text-slate-400 lg:inline">
              Optional local LLM: <code className="rounded bg-slate-100 px-1.5 py-0.5 text-[10px]">mlx_lm.server --port 8092</code>
            </span>
          )}
        </div>

        {useLlm && brief?.prose_source === 'template' && (
          <div className="mt-3 flex items-center gap-2 rounded-lg border border-amber-200/80 bg-amber-50/70 px-3 py-2 text-[11px] text-amber-900">
            <Cpu className="h-3.5 w-3.5 shrink-0 text-amber-600" />
            <span>
              Local LFM2.5-230M server not detected at <code className="font-mono">{brief.llm.url}</code> — serving deterministic fact-complete templates. Start{' '}
              <code className="rounded bg-white/80 px-1 py-0.5 font-mono text-[10px]">
                mlx_lm.server --model ./LFM2.5-230M-mlx-8bit --port 8092
              </code>{' '}
              and click <strong>Template Fallback</strong> in the header to reconnect.
            </span>
          </div>
        )}
      </section>

      {error && (
        <div className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-xs text-rose-800">
          {error}
        </div>
      )}

      {loadingBrief && !brief ? (
        <div className="flex h-52 items-center justify-center gap-2 rounded-xl border border-slate-200 bg-white text-xs text-slate-500">
          <Loader2 className="h-4 w-4 animate-spin text-[#2563EB]" />
          Computing calibrated room risk profile…
        </div>
      ) : brief ? (
        <>
          {/* ROOM HEADLINE BANNER */}
          <section className="rounded-xl border border-blue-200/90 bg-gradient-to-r from-blue-50/90 via-white to-orange-50/50 p-5 shadow-2xs">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2">
                <span className="inline-flex items-center gap-1.5 rounded-full bg-[#2563EB] px-2.5 py-0.5 text-[11px] font-semibold text-white">
                  <Sparkles className="h-3 w-3" />
                  30-Second Pre-Class Cheat Sheet
                </span>
                <span className="rounded-full border border-blue-200 bg-white px-2.5 py-0.5 text-[11px] font-medium text-slate-700 tabular-nums">
                  {brief.class.l1_mix.es} Spanish · {brief.class.l1_mix.pt} Portuguese
                </span>
                <span className="rounded-full border border-slate-200 bg-white px-2.5 py-0.5 text-[11px] font-medium text-slate-700 tabular-nums">
                  {brief.class.known_vs_new.well_or_partially_known} known ·{' '}
                  {brief.class.known_vs_new.cold_or_warming} cold/warming
                </span>
              </div>
              <button
                type="button"
                onClick={() => setShowMethod((v) => !v)}
                className="inline-flex items-center gap-1 text-[11px] font-medium text-slate-500 hover:text-slate-800"
              >
                <Info className="h-3.5 w-3.5" />
                {showMethod ? 'Hide methodology' : 'How risk is ranked'}
              </button>
            </div>

            <p className="mt-3 text-[15px] font-medium leading-relaxed text-slate-900">
              {brief.headline}
            </p>

            {showMethod && (
              <p className="mt-2.5 rounded-lg border border-slate-200/80 bg-white/90 px-3 py-2 text-[11px] leading-relaxed text-slate-600">
                {brief.method}
              </p>
            )}
          </section>

          {/* TOP 3 SHARED ROOM BLIND SPOTS */}
          <section className="space-y-3">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <Flame className="h-4 w-4 text-[#F97316]" />
                <h3 className="text-sm font-semibold text-slate-900">
                  Top 3 Shared Room Blind Spots
                </h3>
              </div>
              <span className="text-[11px] text-slate-500">
                Ranked by mean excess error probability over a typical learner
              </span>
            </div>

            <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
              {brief.blind_spots.map((bs, idx) => (
                <div
                  key={bs.skill}
                  className="flex flex-col justify-between rounded-xl border border-slate-200/90 bg-white p-4 shadow-2xs"
                >
                  <div>
                    <div className="flex items-start justify-between gap-2">
                      <div className="flex items-center gap-2">
                        <span
                          className={`flex h-6 w-6 shrink-0 items-center justify-center rounded-full text-xs font-bold ${
                            idx === 0
                              ? 'bg-[#F97316] text-white'
                              : 'bg-slate-100 text-slate-700'
                          }`}
                        >
                          {idx + 1}
                        </span>
                        <h4 className="text-sm font-semibold text-slate-900">{bs.label}</h4>
                      </div>
                      <span
                        className={`shrink-0 rounded-full border px-2 py-0.5 text-[11px] font-semibold tabular-nums ${
                          bs.students_at_risk >= 2
                            ? 'border-rose-200 bg-rose-50 text-rose-700'
                            : 'border-amber-200 bg-amber-50 text-amber-700'
                        }`}
                      >
                        {bs.students_at_risk} of {brief.class.size} at risk
                      </span>
                    </div>

                    {/* Quantitative Metrics */}
                    <div className="mt-3 grid grid-cols-2 gap-2 rounded-lg bg-slate-50 p-2.5 text-xs tabular-nums">
                      <div>
                        <div className="text-[10px] text-slate-500">Excess error vs typical</div>
                        <div
                          className={`font-mono font-bold ${
                            bs.class_excess_error_vs_typical > 0 ? 'text-rose-700' : 'text-emerald-700'
                          }`}
                        >
                          {pp(bs.class_excess_error_vs_typical)}
                        </div>
                      </div>
                      <div>
                        <div className="text-[10px] text-slate-500">Room mean mastery</div>
                        <div className={`font-mono font-bold ${masteryColor(bs.mean_mastery).text}`}>
                          {pct(bs.mean_mastery)}
                        </div>
                      </div>
                    </div>

                    {/* Students at risk */}
                    {bs.who.length > 0 && (
                      <div className="mt-2.5 flex flex-wrap items-center gap-1 text-[11px]">
                        <span className="text-slate-500">Watch:</span>
                        {bs.who.map((name) => (
                          <span
                            key={name}
                            className="rounded-md bg-slate-100 px-1.5 py-0.5 font-medium text-slate-700"
                          >
                            {name}
                          </span>
                        ))}
                      </div>
                    )}

                    {/* L1 Pattern Callout */}
                    {bs.l1_pattern && (
                      <div className="mt-2.5 flex items-center gap-1.5 rounded-lg border border-orange-200/80 bg-orange-50/70 px-2.5 py-1.5 text-[11px] font-medium text-orange-800">
                        <AlertCircle className="h-3.5 w-3.5 shrink-0 text-[#F97316]" />
                        <span>L1 split: {bs.l1_pattern}</span>
                      </div>
                    )}
                  </div>

                  {/* 60-Second Warmup Idea */}
                  <div className="mt-3.5 rounded-lg border border-blue-100 bg-blue-50/45 p-2.5">
                    <div className="text-[10px] font-semibold uppercase tracking-wide text-[#2563EB]">
                      60-Second Warmup
                    </div>
                    <p className="mt-0.5 text-xs leading-relaxed text-slate-700">{bs.warmup}</p>
                  </div>
                </div>
              ))}
            </div>
          </section>

          {/* PER-STUDENT COACHING CARDS + CLOSED-LOOP FEEDBACK */}
          <section className="space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <MessageSquareText className="h-4 w-4 text-[#2563EB]" />
                <h3 className="text-sm font-semibold text-slate-900">
                  Per-Student Coaching Cards & Closed-Loop Post-Class Feedback
                </h3>
              </div>
              <span className="text-[11px] text-slate-500">
                1-click observations feed directly back into the learner&apos;s posterior (3 tempered pseudo-attempts)
              </span>
            </div>

            <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
              {brief.cards.map((card) => {
                const isInferred = INFERRED_SOURCES.has(card.focus.evidence_source);
                const selectedSkill = cardSkillOverride[card.student_id] ?? card.focus.skill;
                const feedbackDelta = lastFeedbackByStudent[card.student_id];
                const busyStruggled = submittingFeedback === `${card.student_id}:struggled`;
                const busyMastered = submittingFeedback === `${card.student_id}:mastered_in_speech`;

                return (
                  <div
                    key={card.student_id}
                    className="flex flex-col justify-between rounded-xl border border-slate-200/90 bg-white p-4 shadow-2xs"
                  >
                    <div>
                      {/* Card Header */}
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="flex items-center gap-2">
                          <h4 className="text-sm font-bold text-slate-900">{card.name}</h4>
                          <L1Badge l1={card.l1} size="xs" />
                          <span className="rounded-full bg-slate-100 px-2 py-0.5 text-[10px] font-medium text-slate-600">
                            {card.confidence}
                          </span>
                        </div>
                        <span
                          className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[10px] font-semibold ${
                            isInferred
                              ? 'border-sky-200 bg-sky-50 text-sky-700'
                              : 'border-emerald-200 bg-emerald-50 text-emerald-700'
                          }`}
                        >
                          {isInferred ? 'Inferred (prior / Σ)' : 'Observed'}
                        </span>
                      </div>

                      {/* Focus & Secondary Skills */}
                      <div className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-2">
                        <div className="rounded-lg border border-slate-200/80 bg-slate-50/70 p-2.5">
                          <div className="flex items-center justify-between text-[10px] text-slate-500">
                            <span className="font-semibold uppercase tracking-wide">Primary Focus</span>
                            <span className="font-mono tabular-nums">
                              P(&lt;typ) {pct(card.focus.p_below_typical, 0)}
                            </span>
                          </div>
                          <div className="mt-0.5 flex items-baseline justify-between gap-2">
                            <span className="truncate text-xs font-semibold text-slate-900">
                              {card.focus.label}
                            </span>
                            <span
                              className={`shrink-0 font-mono text-xs font-bold tabular-nums ${
                                masteryColor(card.focus.mastery).text
                              }`}
                            >
                              {pct(card.focus.mastery)}
                            </span>
                          </div>
                          <div className="mt-1.5">
                            <EvidenceBadge source={card.focus.evidence_source} compact />
                          </div>
                        </div>

                        <div className="rounded-lg border border-slate-200/80 bg-slate-50/40 p-2.5">
                          <div className="text-[10px] font-semibold uppercase tracking-wide text-slate-500">
                            Secondary & Trap
                          </div>
                          <div className="mt-0.5 flex items-baseline justify-between gap-2">
                            <span className="truncate text-xs font-medium text-slate-800">
                              {card.second_focus.label}
                            </span>
                            <span className="shrink-0 font-mono text-xs font-semibold text-slate-600 tabular-nums">
                              {pct(card.second_focus.mastery)}
                            </span>
                          </div>
                          <div className="mt-1.5 text-[11px] text-slate-600">
                            {card.top_trap ? (
                              <span>
                                Trap:{' '}
                                <strong className="font-mono text-rose-700">
                                  “{card.top_trap.label}”
                                </strong>{' '}
                                <span className="text-slate-400">
                                  ({Math.round(card.top_trap.errors)} err)
                                </span>
                              </span>
                            ) : (
                              <span className="text-slate-400">No recurring lexeme trap yet</span>
                            )}
                          </div>
                        </div>
                      </div>

                      {/* 1-Line Coaching Tip */}
                      <div className="mt-3 rounded-lg border border-slate-100 bg-slate-50/80 px-3 py-2 text-xs leading-relaxed text-slate-800">
                        <span className="font-medium text-slate-900">Tip:</span> {card.tip}
                      </div>

                      {/* Inline Live Feedback Confirmation Delta */}
                      {feedbackDelta && (
                        <div className="mt-2.5 rounded-lg border border-violet-200 bg-violet-50/75 px-3 py-2 text-[11px] text-violet-950">
                          <div className="flex flex-wrap items-center justify-between gap-1">
                            <span className="inline-flex items-center gap-1 font-semibold">
                              <CheckCircle2 className="h-3.5 w-3.5 text-violet-600" />
                              Logged “{feedbackDelta.observation === 'struggled' ? 'Struggled' : 'Mastered in speech'}” on{' '}
                              {SHORT_SKILL_LABELS[feedbackDelta.skill] ?? feedbackDelta.skill}
                            </span>
                            <span className="inline-flex items-center gap-1 font-mono font-bold tabular-nums">
                              {pct(feedbackDelta.mastery_before)}
                              <ArrowRight className="h-3 w-3" />
                              {pct(feedbackDelta.mastery_after)}{' '}
                              <span
                                className={
                                  feedbackDelta.posterior_change.direct.delta >= 0
                                    ? 'text-emerald-700'
                                    : 'text-rose-700'
                                }
                              >
                                ({pp(feedbackDelta.posterior_change.direct.delta)})
                              </span>
                            </span>
                          </div>
                          {feedbackDelta.posterior_change.spillover[0] && (
                            <div className="mt-0.5 text-[10px] text-violet-800 tabular-nums">
                              Top spillover:{' '}
                              <strong>{feedbackDelta.posterior_change.spillover[0].label}</strong>{' '}
                              ({pp(feedbackDelta.posterior_change.spillover[0].delta, 2)}, r=
                              {feedbackDelta.posterior_change.spillover[0].prior_correlation.toFixed(2)})
                            </div>
                          )}
                        </div>
                      )}
                    </div>

                    {/* Closed-Loop Post-Class Feedback Bar */}
                    <div className="mt-3.5 flex flex-wrap items-center justify-between gap-2 border-t border-slate-100 pt-3">
                      <select
                        aria-label={`Select skill for ${card.name}`}
                        value={selectedSkill}
                        onChange={(e) =>
                          setCardSkillOverride((prev) => ({
                            ...prev,
                            [card.student_id]: e.target.value,
                          }))
                        }
                        className="max-w-[190px] truncate rounded-lg border border-slate-200 bg-white px-2 py-1.5 text-[11px] font-medium text-slate-700 focus:border-[#2563EB] focus:outline-none"
                      >
                        {skills.map((sk) => (
                          <option key={sk.key} value={sk.key}>
                            {sk.key === card.focus.skill ? `★ ${sk.label}` : sk.label}
                          </option>
                        ))}
                      </select>

                      <div className="flex items-center gap-2">
                        <button
                          type="button"
                          disabled={submittingFeedback !== null}
                          onClick={() =>
                            handleTeacherFeedback(card.student_id, selectedSkill, 'struggled')
                          }
                          className="inline-flex items-center gap-1.5 rounded-lg border border-rose-200 bg-rose-50 px-2.5 py-1.5 text-[11px] font-semibold text-rose-700 transition-colors hover:bg-rose-100 disabled:opacity-50"
                        >
                          {busyStruggled ? (
                            <Loader2 className="h-3 w-3 animate-spin" />
                          ) : (
                            <ThumbsDown className="h-3 w-3" />
                          )}
                          Struggled
                        </button>
                        <button
                          type="button"
                          disabled={submittingFeedback !== null}
                          onClick={() =>
                            handleTeacherFeedback(card.student_id, selectedSkill, 'mastered_in_speech')
                          }
                          className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-200 bg-emerald-50 px-2.5 py-1.5 text-[11px] font-semibold text-emerald-700 transition-colors hover:bg-emerald-100 disabled:opacity-50"
                        >
                          {busyMastered ? (
                            <Loader2 className="h-3 w-3 animate-spin" />
                          ) : (
                            <ThumbsUp className="h-3 w-3" />
                          )}
                          Mastered in speech
                        </button>
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          </section>
        </>
      ) : null}
    </div>
  );
}
