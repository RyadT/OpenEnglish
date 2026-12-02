import type { EvidenceSource, ExerciseFormat, L1Code, MasteryBand } from '../types';
import { bandColors, EVIDENCE_META, FORMAT_META } from '../utils';

export function L1Badge({ l1, size = 'sm' }: { l1: L1Code; size?: 'xs' | 'sm' }) {
  const cls =
    l1 === 'es'
      ? 'border-blue-200 bg-blue-50 text-blue-700'
      : 'border-orange-200 bg-orange-50 text-orange-700';
  return (
    <span
      className={`inline-flex items-center rounded border font-semibold uppercase tracking-wide ${cls} ${
        size === 'xs' ? 'px-1.5 py-0.5 text-[10px]' : 'px-2 py-0.5 text-[11px]'
      }`}
    >
      {l1}
    </span>
  );
}

export function EvidenceBadge({
  source,
  compact = false,
}: {
  source: EvidenceSource;
  compact?: boolean;
}) {
  const meta = EVIDENCE_META[source] ?? EVIDENCE_META['cohort prior only'];
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 text-[10px] font-medium ${meta.badgeClass}`}
    >
      <span className={`h-1.5 w-1.5 rounded-full ${meta.dotClass}`} />
      <span>{compact ? meta.short : meta.label}</span>
    </span>
  );
}

export function FormatBadge({ format }: { format: ExerciseFormat }) {
  const meta = FORMAT_META[format];
  return (
    <span
      className={`inline-flex items-center rounded-md border px-2 py-0.5 text-[11px] font-medium ${meta.badgeClass}`}
    >
      {meta.label}
    </span>
  );
}

export function BandBadge({ band }: { band: MasteryBand }) {
  const c = bandColors(band);
  return (
    <span
      className={`inline-flex items-center rounded border px-1.5 py-0.5 text-[10px] font-medium capitalize ${c.pill}`}
    >
      {band}
    </span>
  );
}

export function HistoryTagBadge({ kind, tag }: { kind: 'real' | 'new'; tag?: string | null }) {
  if (kind === 'new') {
    return (
      <span className="inline-flex items-center rounded border border-violet-200 bg-violet-50 px-1.5 py-0.5 text-[10px] font-medium text-violet-700">
        cold start
      </span>
    );
  }
  const label = tag || 'real';
  const cls =
    label === 'short'
      ? 'border-amber-200 bg-amber-50 text-amber-700'
      : label === 'medium'
        ? 'border-slate-200 bg-slate-100 text-slate-600'
        : 'border-emerald-200 bg-emerald-50 text-emerald-700';
  return (
    <span className={`inline-flex items-center rounded border px-1.5 py-0.5 text-[10px] font-medium ${cls}`}>
      {label}
    </span>
  );
}
