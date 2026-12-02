import { useMemo, useState } from 'react';
import { AlertTriangle, Clock, Layers } from 'lucide-react';
import type { PosteriorChange, SkillRow, StudentState } from '../types';
import { bandColors, formatHours, pct, pp } from '../utils';
import { BandBadge, EvidenceBadge } from './Badges';
import { MasteryBar } from './MasteryBar';

type SortKey = 'mastery' | 'uncertainty' | 'forgetting';

interface SkillInspectorProps {
  student: StudentState;
  lastChange?: PosteriorChange | null;
}

export function SkillInspector({ student, lastChange }: SkillInspectorProps) {
  const [sortBy, setSortBy] = useState<SortKey>('mastery');

  const deltaBySkill = useMemo(() => {
    const map = new Map<string, { delta: number; isDirect: boolean }>();
    if (!lastChange) return map;
    map.set(lastChange.direct.skill, { delta: lastChange.direct.delta, isDirect: true });
    for (const s of lastChange.spillover) {
      if (Math.abs(s.delta) >= 0.0005) {
        map.set(s.skill, { delta: s.delta, isDirect: false });
      }
    }
    return map;
  }, [lastChange]);

  const sortedSkills = useMemo(() => {
    const arr: SkillRow[] = [...student.skills];
    if (sortBy === 'mastery') {
      arr.sort((a, b) => a.mastery - b.mastery);
    } else if (sortBy === 'uncertainty') {
      arr.sort((a, b) => b.theta_sd - a.theta_sd);
    } else {
      arr.sort((a, b) => b.forgetting.recall_drop - a.forgetting.recall_drop);
    }
    return arr;
  }, [student.skills, sortBy]);

  const solidCount = student.skills.filter((s) => s.band === 'solid').length;
  const needsWorkCount = student.skills.filter((s) => s.band === 'needs work').length;

  return (
    <div className="space-y-4">
      {/* Mastery & Shrinkage Card */}
      <section className="rounded-xl border border-slate-200/90 bg-white shadow-2xs">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 px-4 py-3">
          <div>
            <div className="flex items-center gap-2">
              <Layers className="h-4 w-4 text-[#2563EB]" />
              <h3 className="text-sm font-semibold text-slate-900">
                18-Skill Posterior & Bayesian Shrinkage
              </h3>
            </div>
            <p className="mt-0.5 text-[11px] text-slate-500">
              {solidCount} solid (≥90%) · {18 - solidCount - needsWorkCount} developing · {needsWorkCount} needs work
            </p>
          </div>
          <div className="inline-flex rounded-lg border border-slate-200 bg-slate-50 p-0.5 text-[11px]">
            {(
              [
                ['mastery', 'Weakest'],
                ['uncertainty', 'Uncertainty σ'],
                ['forgetting', 'Forgetting'],
              ] as Array<[SortKey, string]>
            ).map(([key, label]) => (
              <button
                key={key}
                type="button"
                onClick={() => setSortBy(key)}
                className={`rounded-md px-2 py-1 font-medium transition-colors ${
                  sortBy === key
                    ? 'bg-white text-slate-900 shadow-2xs ring-1 ring-slate-200/70'
                    : 'text-slate-500 hover:text-slate-800'
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        {/* Visual Legend */}
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1 border-b border-slate-100 bg-slate-50/70 px-4 py-2 text-[10px] text-slate-500">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-blue-600" />
            Posterior mean mastery
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block h-1 w-4 rounded-full bg-slate-400" />
            95% credible interval
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block h-3 w-1 rounded-[1px] bg-slate-800" />
            {student.l1.toUpperCase()} cohort prior
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block h-3 border-l border-dashed border-slate-400" />
            90% solid target
          </span>
        </div>

        {/* Skill Rows */}
        <div className="max-h-[540px] divide-y divide-slate-100 overflow-y-auto px-4">
          {sortedSkills.map((sk) => {
            const c = bandColors(sk.band);
            const change = deltaBySkill.get(sk.skill);
            return (
              <div
                key={sk.skill}
                className={`py-2.5 transition-colors ${
                  change?.isDirect
                    ? '-mx-4 bg-blue-50/50 px-4'
                    : change
                      ? '-mx-4 bg-sky-50/35 px-4'
                      : ''
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="flex min-w-0 items-center gap-2">
                    <span className="truncate text-xs font-medium text-slate-900">{sk.label}</span>
                    {change && (
                      <span
                        className={`shrink-0 rounded px-1.5 py-0.5 text-[10px] font-semibold tabular-nums ${
                          change.delta >= 0
                            ? 'bg-emerald-100 text-emerald-800'
                            : 'bg-rose-100 text-rose-800'
                        }`}
                      >
                        {pp(change.delta)} {change.isDirect ? '(direct)' : '(spillover)'}
                      </span>
                    )}
                  </div>
                  <div className="flex shrink-0 items-center gap-1.5">
                    <BandBadge band={sk.band} />
                    <span className={`text-xs font-semibold tabular-nums ${c.text}`}>
                      {pct(sk.mastery)}
                    </span>
                  </div>
                </div>

                <div className="mt-1">
                  <MasteryBar
                    mastery={sk.mastery}
                    ci95={sk.mastery_ci95}
                    priorMastery={sk.prior.mastery}
                    target={student.mastery_target}
                    band={sk.band}
                  />
                </div>

                <div className="mt-1 flex flex-wrap items-center justify-between gap-x-3 gap-y-1 text-[10px] text-slate-500">
                  <div className="flex flex-wrap items-center gap-1.5">
                    <EvidenceBadge source={sk.shrinkage.evidence_source} compact />
                    <span className="tabular-nums" title="Fraction of prior variance eliminated by individual data">
                      Data wt{' '}
                      <strong className="font-medium text-slate-700">
                        {Math.round(sk.shrinkage.data_weight * 100)}%
                      </strong>
                    </span>
                    <span className="inline-block h-1.5 w-10 overflow-hidden rounded-full bg-slate-100 align-middle">
                      <span
                        className="block h-full rounded-full bg-[#2563EB]/80"
                        style={{ width: `${Math.round(sk.shrinkage.data_weight * 100)}%` }}
                      />
                    </span>
                  </div>
                  <div className="flex items-center gap-2.5 tabular-nums">
                    {sk.shrinkage.direct_attempts > 0 && (
                      <span>
                        {Math.round(sk.shrinkage.direct_errors)}/{Math.round(sk.shrinkage.direct_attempts)} err
                      </span>
                    )}
                    {sk.shrinkage.teacher_observations > 0 && (
                      <span className="text-violet-700">
                        {sk.shrinkage.teacher_observations} teacher obs
                      </span>
                    )}
                    <span title={`Posterior SD on logit ability theta: ${sk.theta_sd.toFixed(2)}`}>
                      σ={sk.theta_sd.toFixed(2)}
                    </span>
                    <span
                      className="inline-flex items-center gap-0.5"
                      title={`Recall drop from forgetting: ${pp(sk.forgetting.recall_drop)}`}
                    >
                      <Clock className="h-2.5 w-2.5 text-slate-400" />
                      {formatHours(sk.forgetting.hours_since_practice)}
                    </span>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      </section>

      {/* Recurring Error Traps Card */}
      <section className="rounded-xl border border-slate-200/90 bg-white shadow-2xs">
        <div className="flex items-center justify-between border-b border-slate-100 px-4 py-3">
          <div className="flex items-center gap-2">
            <AlertTriangle className="h-4 w-4 text-[#F97316]" />
            <h3 className="text-sm font-semibold text-slate-900">Recurring Error Traps</h3>
          </div>
          <span className="text-[11px] text-slate-500">Ranked by excess errors over expectation</span>
        </div>
        <div className="p-4">
          {student.error_traps.length === 0 ? (
            <p className="rounded-lg border border-dashed border-slate-200 bg-slate-50/70 px-3 py-4 text-center text-xs text-slate-500">
              No individual error traps recorded yet — cohort prior & cross-skill correlation guide cold-start practice.
            </p>
          ) : (
            <div className="space-y-2">
              {student.error_traps.map((trap) => (
                <div
                  key={trap.key}
                  className="flex items-center justify-between gap-3 rounded-lg border border-slate-100 bg-slate-50/70 px-3 py-2"
                >
                  <div className="min-w-0">
                    <div className="flex items-center gap-2">
                      <span className="font-mono text-xs font-semibold text-slate-900">
                        “{trap.label}”
                      </span>
                      <span className="truncate text-[11px] text-slate-500">{trap.skill_label}</span>
                    </div>
                    <p className="mt-0.5 text-[10px] text-slate-400">{trap.source}</p>
                  </div>
                  <div className="shrink-0 text-right tabular-nums">
                    <div className="text-xs font-semibold text-rose-700">
                      {trap.errors.toFixed(0)} err{' '}
                      <span className="font-normal text-slate-400">
                        (exp {trap.expected_errors.toFixed(1)})
                      </span>
                    </div>
                    <div className="text-[10px] font-medium text-orange-700">
                      {trap.excess_errors >= 0 ? '+' : ''}
                      {trap.excess_errors.toFixed(1)} excess · {trap.attempts.toFixed(0)} tries
                    </div>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
