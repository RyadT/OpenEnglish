import { useMemo, useState } from 'react';
import { SHORT_SKILL_LABELS } from '../utils';

interface CorrelationHeatmapProps {
  skills: Array<{ key: string; label: string }>;
  matrix: number[][];
}

function cellColor(r: number, isDiag: boolean): string {
  if (isDiag) return '#0F172A';
  const clamped = Math.max(0, Math.min(1, r));
  // Smooth white -> light sky -> Open English cobalt blue (#2563EB)
  const hue = 221;
  const sat = Math.round(25 + clamped * 60);
  const light = Math.round(97 - clamped * 48);
  return `hsl(${hue} ${sat}% ${light}%)`;
}

export function CorrelationHeatmap({ skills, matrix }: CorrelationHeatmapProps) {
  const [hovered, setHovered] = useState<{ i: number; j: number } | null>(null);

  const topPairs = useMemo(() => {
    const pairs: Array<{ i: number; j: number; r: number }> = [];
    for (let i = 0; i < matrix.length; i++) {
      for (let j = i + 1; j < matrix.length; j++) {
        pairs.push({ i, j, r: matrix[i][j] });
      }
    }
    pairs.sort((a, b) => b.r - a.r);
    return pairs.slice(0, 4);
  }, [matrix]);

  const active = hovered ?? (topPairs[0] ? { i: topPairs[0].i, j: topPairs[0].j } : { i: 0, j: 1 });
  const activeR = matrix[active.i]?.[active.j] ?? 0;

  return (
    <div className="space-y-3">
      {/* Quick-click strongest pairs + active readout */}
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-200/80 bg-slate-50 px-3 py-2 text-xs">
        <div>
          <span className="font-semibold text-slate-900">{skills[active.i]?.label}</span>
          <span className="mx-1.5 text-slate-400">↔</span>
          <span className="font-semibold text-slate-900">{skills[active.j]?.label}</span>
        </div>
        <div className="flex items-center gap-2 tabular-nums">
          <span className="rounded-md bg-blue-100 px-2 py-0.5 font-mono text-xs font-semibold text-blue-800">
            r = {activeR.toFixed(3)}
          </span>
          <span className="hidden text-[11px] text-slate-500 sm:inline">
            {active.i === active.j
              ? 'Diagonal (self-correlation)'
              : activeR >= 0.4
                ? 'Strong cold-start transfer pair'
                : 'Moderate cross-skill coupling'}
          </span>
        </div>
      </div>

      {/* Strongest pairs shortcuts */}
      <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
        <span className="text-slate-500">Top learned pairs:</span>
        {topPairs.map((p) => (
          <button
            key={`${p.i}-${p.j}`}
            type="button"
            onClick={() => setHovered({ i: p.i, j: p.j })}
            className={`rounded-full border px-2 py-0.5 transition-colors ${
              active.i === p.i && active.j === p.j
                ? 'border-blue-300 bg-blue-50 font-medium text-blue-800'
                : 'border-slate-200 bg-white text-slate-600 hover:bg-slate-50'
            }`}
          >
            {SHORT_SKILL_LABELS[skills[p.i].key] ?? skills[p.i].key} ↔{' '}
            {SHORT_SKILL_LABELS[skills[p.j].key] ?? skills[p.j].key}{' '}
            <span className="font-mono text-[10px] text-blue-700">{p.r.toFixed(2)}</span>
          </button>
        ))}
      </div>

      {/* 18x18 Grid */}
      <div className="overflow-x-auto pb-1">
        <div className="inline-block min-w-[540px]">
          {/* Column headers */}
          <div className="flex items-end pl-[122px]">
            {skills.map((sk, j) => (
              <div
                key={sk.key}
                className="relative h-24 w-[23px] shrink-0"
              >
                <span
                  className={`absolute bottom-1 left-[11px] origin-bottom-left -rotate-45 whitespace-nowrap text-[10px] leading-none transition-colors ${
                    active.j === j ? 'font-semibold text-[#2563EB]' : 'text-slate-500'
                  }`}
                >
                  {SHORT_SKILL_LABELS[sk.key] ?? sk.label}
                </span>
              </div>
            ))}
          </div>

          {/* Matrix Rows */}
          <div className="space-y-[2px]">
            {skills.map((rowSk, i) => (
              <div key={rowSk.key} className="flex items-center">
                <div
                  className={`w-[120px] shrink-0 pr-2 text-right text-[10px] truncate transition-colors ${
                    active.i === i ? 'font-semibold text-[#2563EB]' : 'text-slate-600'
                  }`}
                >
                  {SHORT_SKILL_LABELS[rowSk.key] ?? rowSk.label}
                </div>
                <div className="flex gap-[2px]">
                  {skills.map((colSk, j) => {
                    const r = matrix[i]?.[j] ?? 0;
                    const isDiag = i === j;
                    const isFocused = active.i === i && active.j === j;
                    const inCrosshair = active.i === i || active.j === j;
                    return (
                      <button
                        key={colSk.key}
                        type="button"
                        onMouseEnter={() => setHovered({ i, j })}
                        onFocus={() => setHovered({ i, j })}
                        aria-label={`${rowSk.label} and ${colSk.label}: correlation ${r.toFixed(2)}`}
                        style={{ backgroundColor: cellColor(r, isDiag) }}
                        className={`h-[21px] w-[21px] shrink-0 rounded-[3px] transition-transform ${
                          isFocused
                            ? 'z-10 scale-110 ring-2 ring-[#F97316]'
                            : inCrosshair
                              ? 'ring-1 ring-blue-400/50'
                              : ''
                        }`}
                      />
                    );
                  })}
                </div>
              </div>
            ))}
          </div>

          {/* Color scale legend */}
          <div className="mt-2.5 flex items-center justify-end gap-2 text-[10px] text-slate-500">
            <span>r = 0.0</span>
            <div
              className="h-2.5 w-32 rounded-full border border-slate-200"
              style={{
                background: 'linear-gradient(90deg, hsl(221 25% 97%), hsl(221 55% 73%), hsl(221 85% 49%))',
              }}
            />
            <span>r = 1.0</span>
          </div>
        </div>
      </div>
    </div>
  );
}
