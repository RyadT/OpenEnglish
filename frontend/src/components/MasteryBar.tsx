import type { MasteryBand } from '../types';
import { bandColors, pct } from '../utils';

interface MasteryBarProps {
  mastery: number;
  ci95: [number, number];
  priorMastery: number;
  target?: number;
  band: MasteryBand;
}

/**
 * Renders posterior-mean mastery on a 0–100% scale along with:
 * - 95% latent credible interval whisker (subtle slate bar + end ticks)
 * - L1 cohort prior marker (dark slate diamond/tick) to visually show Bayesian shrinkage
 * - Mastery target threshold marker (default 90%)
 */
export function MasteryBar({
  mastery,
  ci95,
  priorMastery,
  target = 0.9,
  band,
}: MasteryBarProps) {
  const clamp = (v: number) => Math.max(0, Math.min(100, v * 100));
  const mPos = clamp(mastery);
  const loPos = clamp(ci95[0]);
  const hiPos = clamp(ci95[1]);
  const priorPos = clamp(priorMastery);
  const targetPos = clamp(target);
  const colors = bandColors(band);

  return (
    <div
      className="relative h-5 w-full select-none"
      title={`Posterior mastery: ${pct(mastery)} (95% CI ${pct(ci95[0])}–${pct(ci95[1])}) · L1 cohort prior: ${pct(priorMastery)}`}
    >
      {/* Track */}
      <div className="absolute top-1/2 left-0 right-0 h-2 -translate-y-1/2 rounded-full bg-slate-100 ring-1 ring-inset ring-slate-200/70" />

      {/* Target threshold dashed vertical line (90%) */}
      <div
        className="absolute top-0.5 bottom-0.5 w-px border-l border-dashed border-slate-400/70"
        style={{ left: `${targetPos}%` }}
      />

      {/* Colored mastery fill bar (soft fill) */}
      <div
        className={`absolute top-1/2 left-0 h-2 -translate-y-1/2 rounded-l-full opacity-25 transition-all duration-300 ${colors.bar}`}
        style={{ width: `${mPos}%` }}
      />

      {/* 95% credible interval whisker */}
      <div
        className="absolute top-1/2 h-1 -translate-y-1/2 rounded-full bg-slate-400/70 transition-all duration-300"
        style={{
          left: `${loPos}%`,
          width: `${Math.max(0.8, hiPos - loPos)}%`,
        }}
      />
      <div
        className="absolute top-1/2 h-2.5 w-0.5 -translate-y-1/2 bg-slate-400 transition-all duration-300"
        style={{ left: `${loPos}%` }}
      />
      <div
        className="absolute top-1/2 h-2.5 w-0.5 -translate-y-1/2 bg-slate-400 transition-all duration-300"
        style={{ left: `${hiPos}%` }}
      />

      {/* L1 Cohort Prior tick (crisp slate diamond/bar) */}
      <div
        className="absolute top-1/2 z-10 h-3.5 w-1 -translate-x-1/2 -translate-y-1/2 rounded-[1px] bg-slate-800/80 ring-1 ring-white transition-all duration-300"
        style={{ left: `${priorPos}%` }}
      />

      {/* Posterior mean point */}
      <div
        className={`absolute top-1/2 z-20 h-3 w-3 -translate-x-1/2 -translate-y-1/2 rounded-full ring-2 ring-white shadow-xs transition-all duration-300 ${colors.bar}`}
        style={{ left: `${mPos}%` }}
      />
    </div>
  );
}
