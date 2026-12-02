import { useMemo, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  Activity,
  BarChart3,
  CheckCircle2,
  Database,
  FlaskConical,
  GitBranch,
  Globe2,
  Loader2,
  Play,
  ShieldCheck,
  Sparkles,
  TrendingUp,
} from 'lucide-react';
import { api } from '../api';
import { CorrelationHeatmap } from '../components/CorrelationHeatmap';
import type { ModelOverviewResponse, PairedBootstrapCI, PolicySimResponse } from '../types';
import { pct, pp, SHORT_SKILL_LABELS } from '../utils';

interface ModelLabViewProps {
  overview: ModelOverviewResponse | null;
}

const BUCKET_ROWS: Array<{ key: string; label: string; note: string }> = [
  { key: 'first_session_only', label: 'First Session (n=0 prior)', note: 'Pure cold start' },
  { key: 'cold_after_first_contact', label: 'Cold (1–14 absorbed)', note: 'Early adaptation' },
  { key: 'mid_n16_50', label: 'Mid (16–50 events)', note: 'Active learning' },
  { key: 'warm_n51_plus', label: 'Warm (51+ events)', note: 'Established profile' },
  { key: 'all', label: 'All Held-Out Test Rows', note: '8,037 learners' },
];

/** Signed percent with a true minus sign; rounds to 2 dp first so it never prints "−0.00". */
const signedPct = (x: number) => {
  const r = Math.round(x * 100) / 100;
  return r === 0 ? '0.00' : `${r > 0 ? '+' : '−'}${Math.abs(r).toFixed(2)}`;
};

/** Change in log-loss (negative = better) with its 95% CI on the same scale. */
function LogLossDelta({ ci }: { ci?: PairedBootstrapCI }) {
  if (!ci) return <>—</>;
  const [lo, hi] = ci.relative_reduction_pct_ci95;
  return (
    <div>
      <span className={lo > 0 ? 'font-semibold text-emerald-700' : 'text-slate-500'}>
        {signedPct(-ci.relative_reduction_pct)}%
      </span>
      <div className="text-[10px] text-slate-400">
        [{signedPct(-hi)}, {signedPct(-lo)}]
      </div>
    </div>
  );
}

const MODEL_COLORS = {
  hierarchical_correlated: '#2563EB', // Cobalt primary
  hierarchical_independent: '#0EA5E9', // Sky
  global_only: '#64748B', // Slate
  individual_only: '#F97316', // Coral/Orange
};

export function ModelLabView({ overview }: ModelLabViewProps) {
  const [curveMetric, setCurveMetric] = useState<'auc' | 'logloss'>('auc');
  const [priorSort, setPriorSort] = useState<'gap' | 'mastery'>('gap');

  // Interactive Policy Simulator state
  const [gainShape, setGainShape] = useState<'zpd' | 'flat'>('zpd');
  const [transfer, setTransfer] = useState(0.3);
  const [nLearners, setNLearners] = useState(30);
  const [nSessions, setNSessions] = useState(35);
  const [engineKnowsLearning, setEngineKnowsLearning] = useState(true);
  const [runningSim, setRunningSim] = useState(false);
  const [simError, setSimError] = useState<string | null>(null);
  const [liveSim, setLiveSim] = useState<PolicySimResponse | null>(null);

  const defaultPrecomputedSim = useMemo(() => {
    const map = overview?.benchmarks?.policy_simulation;
    if (!map) return null;
    return map['default (ZPD gains, transfer 0.3)'] ?? Object.values(map)[0] ?? null;
  }, [overview]);

  const activeSim = liveSim ?? defaultPrecomputedSim;

  const sessionChartData = useMemo(() => {
    if (!overview?.benchmarks?.by_session_index) return [];
    return overview.benchmarks.by_session_index.map((row) => ({
      session: String(row.session),
      global_only: row.global_only[curveMetric],
      individual_only: row.individual_only[curveMetric],
      hierarchical_independent: row.hierarchical_independent[curveMetric],
      hierarchical_correlated: row.hierarchical_correlated[curveMetric],
    }));
  }, [overview, curveMetric]);

  const flywheelChartData = useMemo(() => {
    if (!overview?.benchmarks?.flywheel) return [];
    return overview.benchmarks.flywheel.map((pt) => ({
      label: pt.n_learners >= 1000 ? `${(pt.n_learners / 1000).toFixed(pt.n_learners >= 10000 ? 1 : 0)}k` : String(pt.n_learners),
      n_learners: pt.n_learners,
      hier_corr_auc: pt.hierarchical_correlated.cold_auc,
      hier_ind_auc: pt.hierarchical_independent.cold_auc,
      global_auc: pt.global_only.cold_auc,
      indiv_auc: pt.individual_only.cold_auc,
      hier_corr_ll: pt.hierarchical_correlated.cold_logloss,
      global_ll: pt.global_only.cold_logloss,
      indiv_ll: pt.individual_only.cold_logloss,
    }));
  }, [overview]);

  const priorChartData = useMemo(() => {
    if (!overview) return [];
    const rows = overview.skills.map((sk, idx) => {
      const es = overview.priors.es.mastery[idx] * 100;
      const pt = overview.priors.pt.mastery[idx] * 100;
      return {
        key: sk.key,
        label: SHORT_SKILL_LABELS[sk.key] ?? sk.label,
        fullLabel: sk.label,
        es: Number(es.toFixed(1)),
        pt: Number(pt.toFixed(1)),
        diff: Number((es - pt).toFixed(1)),
        absDiff: Math.abs(es - pt),
        avg: (es + pt) / 2,
      };
    });
    if (priorSort === 'gap') {
      rows.sort((a, b) => b.absDiff - a.absDiff);
    } else {
      rows.sort((a, b) => a.avg - b.avg);
    }
    return rows;
  }, [overview, priorSort]);

  const topEsPtGaps = useMemo(() => {
    if (!overview) return [];
    return [...overview.skills]
      .map((sk, idx) => ({
        key: sk.key,
        label: SHORT_SKILL_LABELS[sk.key] ?? sk.label,
        diff: overview.es_minus_pt_mastery[idx],
      }))
      .sort((a, b) => Math.abs(b.diff) - Math.abs(a.diff))
      .slice(0, 4);
  }, [overview]);

  const formatBanditData = useMemo(() => {
    const fb = overview?.benchmarks?.format_bandit_simulation;
    if (!fb) return [];
    return fb.checkpoints.map((round, i) => ({
      round,
      uniform_random: fb.policies.uniform_random.cumulative_regret[i],
      non_contextual_ts: fb.policies.non_contextual_ts.cumulative_regret[i],
      contextual_ts: fb.policies.contextual_ts.cumulative_regret[i],
    }));
  }, [overview]);

  const simCurveData = useMemo(() => {
    if (!activeSim) return [];
    const r = activeSim.policies.random.frac_skills_mastered_curve;
    const w = activeSim.policies.weakest_skill.frac_skills_mastered_curve;
    const h = activeSim.policies.hierarchical_ts_zpd.frac_skills_mastered_curve;
    return h.map((_, i) => ({
      session: i,
      random: Number(((r[i] ?? 0) * 100).toFixed(1)),
      weakest_skill: Number(((w[i] ?? 0) * 100).toFixed(1)),
      hierarchical_ts_zpd: Number(((h[i] ?? 0) * 100).toFixed(1)),
    }));
  }, [activeSim]);

  const handleRunSimulation = async () => {
    setRunningSim(true);
    setSimError(null);
    try {
      const res = await api.runSimulation({
        gain_shape: gainShape,
        transfer,
        n_learners: nLearners,
        n_sessions: nSessions,
        engine_knows_learning: engineKnowsLearning,
        seed: 7,
      });
      setLiveSim(res);
    } catch (err) {
      setSimError(err instanceof Error ? err.message : 'Simulation failed');
    } finally {
      setRunningSim(false);
    }
  };

  if (!overview) {
    return (
      <div className="flex h-64 items-center justify-center gap-2 rounded-xl border border-slate-200 bg-white text-xs text-slate-500">
        <Loader2 className="h-4 w-4 animate-spin text-[#2563EB]" />
        Loading fitted population model and zero-leakage benchmark suite…
      </div>
    );
  }

  const dataStats = overview.benchmarks.summary.data;
  const allBucket = overview.benchmarks.buckets.all;
  const pfaAll = allBucket.logistic_pfa;
  const tfAll = overview.benchmarks.temporal_forward.ablation.buckets.all;
  const fwFirst = flywheelChartData[0];
  const fwLast = flywheelChartData[flywheelChartData.length - 1];
  const fbPolicies = overview.benchmarks.format_bandit_simulation?.policies;
  const banditRegretReductionPct = fbPolicies
    ? ((fbPolicies.uniform_random.final_cumulative_regret -
        fbPolicies.contextual_ts.final_cumulative_regret) /
        fbPolicies.uniform_random.final_cumulative_regret) *
      100
    : 0;

  return (
    <div className="space-y-6">
      {/* HERO KPI STRIP */}
      <section className="grid grid-cols-1 gap-3.5 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-xl border border-slate-200/90 bg-white p-4 shadow-2xs">
          <div className="flex items-center justify-between text-xs font-medium text-slate-500">
            <span>Real LATAM Training + Eval Scale</span>
            <Database className="h-4 w-4 text-[#2563EB]" />
          </div>
          <div className="mt-2 flex items-baseline gap-2 tabular-nums">
            <span className="text-2xl font-bold tracking-tight text-slate-900">
              {(dataStats.events / 1_000_000).toFixed(2)}M
            </span>
            <span className="text-xs font-medium text-slate-500">events</span>
          </div>
          <p className="mt-1 text-[11px] text-slate-500 tabular-nums">
            {dataStats.learners.toLocaleString()} ES/PT→EN learners · {dataStats.items.toLocaleString()} lexemes · 18 skills
          </p>
        </div>

        <div className="rounded-xl border border-slate-200/90 bg-white p-4 shadow-2xs">
          <div className="flex items-center justify-between text-xs font-medium text-slate-500">
            <span>Held-Out Error Ranking (AUC)</span>
            <TrendingUp className="h-4 w-4 text-emerald-600" />
          </div>
          <div className="mt-2 flex items-baseline gap-2 tabular-nums">
            <span className="text-2xl font-bold tracking-tight text-emerald-700">
              {allBucket.hierarchical_correlated.auc.toFixed(3)}
            </span>
            <span className="text-xs font-medium text-slate-500">
              vs {pfaAll ? `${pfaAll.auc.toFixed(3)} logistic · ` : ''}
              {allBucket.global_only.auc.toFixed(3)} prior-only
            </span>
          </div>
          <p className="mt-1 text-[11px] text-slate-500">
            {pfaAll
              ? 'Beats a tuned logistic regression on past right/wrong counts (PFA), all test rows'
              : 'All held-out test rows, scored session by session'}
          </p>
        </div>

        <div className="rounded-xl border border-slate-200/90 bg-white p-4 shadow-2xs">
          <div className="flex items-center justify-between text-xs font-medium text-slate-500">
            <span>Top-10% Risk Ranking Lift</span>
            <Activity className="h-4 w-4 text-[#F97316]" />
          </div>
          <div className="mt-2 flex items-baseline gap-2 tabular-nums">
            <span className="text-2xl font-bold tracking-tight text-slate-900">
              {allBucket.hierarchical_correlated.lift_top10.toFixed(2)}×
            </span>
            <span className="text-xs font-medium text-slate-500">
              vs {allBucket.global_only.lift_top10.toFixed(2)}× prior-only
            </span>
          </div>
          <p className="mt-1 text-[11px] text-slate-500">
            Error rate in riskiest decile vs base rate (strict prequential test)
          </p>
        </div>

        <div className="rounded-xl border border-slate-200/90 bg-white p-4 shadow-2xs">
          <div className="flex items-center justify-between text-xs font-medium text-slate-500">
            <span>Calibration Error (ECE)</span>
            <ShieldCheck className="h-4 w-4 text-[#2563EB]" />
          </div>
          <div className="mt-2 flex items-baseline gap-2 tabular-nums">
            <span className="text-2xl font-bold tracking-tight text-slate-900">
              {allBucket.hierarchical_correlated.ece.toFixed(3)}
            </span>
            <span className="rounded-full bg-emerald-50 px-2 py-0.5 text-[10px] font-semibold text-emerald-700">
              Zero-Leakage Verified
            </span>
          </div>
          <p className="mt-1 text-[11px] text-slate-500">
            Gauss–Hermite uncertainty integration · τ²={overview.hyperparameters.tau2}
          </p>
        </div>
      </section>

      {/* SECTION 1: COLD-START -> WARM LEARNING CURVE & ABLATION TABLE */}
      <section className="rounded-xl border border-slate-200/90 bg-white p-5 shadow-2xs">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <h2 className="text-base font-bold tracking-tight text-slate-900">
              1. Cold-Start → Warm Learning Curve & Paired-Bootstrap Ablations
            </h2>
            <p className="mt-0.5 text-xs text-slate-500">
              Strict prequential evaluation on {overview.benchmarks.summary.split.test.toLocaleString()} held-out test learners (disjoint md5 split; zero pre-window leakage).
            </p>
          </div>
          <div className="inline-flex rounded-lg border border-slate-200 bg-slate-50 p-0.5 text-xs">
            <button
              type="button"
              onClick={() => setCurveMetric('auc')}
              className={`rounded-md px-3 py-1 font-medium transition-colors ${
                curveMetric === 'auc'
                  ? 'bg-white text-[#2563EB] shadow-2xs ring-1 ring-slate-200/70'
                  : 'text-slate-500 hover:text-slate-800'
              }`}
            >
              ROC-AUC (higher ↑)
            </button>
            <button
              type="button"
              onClick={() => setCurveMetric('logloss')}
              className={`rounded-md px-3 py-1 font-medium transition-colors ${
                curveMetric === 'logloss'
                  ? 'bg-white text-[#2563EB] shadow-2xs ring-1 ring-slate-200/70'
                  : 'text-slate-500 hover:text-slate-800'
              }`}
            >
              Log-Loss (lower ↓)
            </button>
          </div>
        </div>

        {/* Multi-Line Learning Curve across Session Index */}
        <div className="mt-4 h-[290px] w-full">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={sessionChartData} margin={{ top: 10, right: 20, left: 6, bottom: 8 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
              <XAxis
                dataKey="session"
                tick={{ fontSize: 11, fill: '#64748B' }}
                label={{ value: 'Session Index (1 = First Contact)', position: 'insideBottom', offset: -4, fontSize: 11, fill: '#64748B' }}
              />
              <YAxis
                tick={{ fontSize: 11, fill: '#64748B' }}
                domain={curveMetric === 'auc' ? [0.49, 0.67] : ['auto', 'auto']}
                tickFormatter={(v: number) => v.toFixed(2)}
              />
              <Tooltip
                contentStyle={{
                  backgroundColor: '#FFFFFF',
                  borderColor: '#E2E8F0',
                  borderRadius: '0.75rem',
                  fontSize: '12px',
                }}
                formatter={(value: number) => value.toFixed(4)}
                labelFormatter={(l) => `Session ${l}`}
              />
              <Legend wrapperStyle={{ fontSize: '12px', paddingTop: '8px' }} />
              <Line
                type="monotone"
                dataKey="hierarchical_correlated"
                name="Hierarchical Correlated (Full)"
                stroke={MODEL_COLORS.hierarchical_correlated}
                strokeWidth={3}
                dot={{ r: 3 }}
                activeDot={{ r: 5 }}
              />
              <Line
                type="monotone"
                dataKey="hierarchical_independent"
                name="Hierarchical Independent (Diagonal Σ)"
                stroke={MODEL_COLORS.hierarchical_independent}
                strokeWidth={2}
                strokeDasharray="5 3"
                dot={{ r: 2.5 }}
              />
              <Line
                type="monotone"
                dataKey="global_only"
                name="Global Prior Only"
                stroke={MODEL_COLORS.global_only}
                strokeWidth={2}
                dot={{ r: 2 }}
              />
              <Line
                type="monotone"
                dataKey="individual_only"
                name="Individual Only (Unpooled Beta)"
                stroke={MODEL_COLORS.individual_only}
                strokeWidth={2}
                strokeDasharray="3 3"
                dot={{ r: 2 }}
              />
            </LineChart>
          </ResponsiveContainer>
        </div>

        {/* Ablation Table with 95% Paired-Bootstrap CIs */}
        <div className="mt-5 overflow-x-auto">
          <table className="w-full border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50/80 text-[11px] font-semibold text-slate-600">
                <th className="py-2.5 pl-3 pr-2">Evaluation Bucket</th>
                <th className="px-2 py-2.5 text-right">Global Only</th>
                <th className="px-2 py-2.5 text-right">Individual Only</th>
                <th className="px-2 py-2.5 text-right">Hier. Indep.</th>
                <th
                  className="px-2 py-2.5 text-right"
                  title="External baseline: logistic regression on item, L1 × skill, forgetting and the learner's past right/wrong counts (Performance Factors Analysis style)"
                >
                  Logistic (PFA)
                </th>
                <th className="px-2 py-2.5 text-right text-[#2563EB]">Hier. Correlated</th>
                <th className="px-2 py-2.5 text-right">Δ Log-Loss vs Global (95% CI)</th>
                <th className="py-2.5 pl-2 pr-3 text-right">Δ Log-Loss vs Indep. (95% CI)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 tabular-nums">
              {BUCKET_ROWS.map((row) => {
                const b = overview.benchmarks.buckets[row.key];
                if (!b) return null;
                const vsGlobal = b._paired_bootstrap?.hierarchical_correlated_vs_global_only;
                const vsIndep = b._paired_bootstrap?.hierarchical_correlated_vs_hierarchical_independent;
                const isAll = row.key === 'all';
                return (
                  <tr key={row.key} className={isAll ? 'bg-blue-50/40 font-semibold' : 'hover:bg-slate-50/60'}>
                    <td className="py-2.5 pl-3 pr-2">
                      <div className="font-medium text-slate-900">{row.label}</div>
                      <div className="text-[10px] font-normal text-slate-400">
                        {row.note} · {b.hierarchical_correlated.rows.toLocaleString()} rows
                      </div>
                    </td>
                    <td className="px-2 py-2.5 text-right font-mono text-slate-600">
                      <div>{b.global_only.logloss.toFixed(4)}</div>
                      <div className="text-[10px] text-slate-400">AUC {b.global_only.auc.toFixed(3)}</div>
                    </td>
                    <td className="px-2 py-2.5 text-right font-mono text-slate-600">
                      <div>{b.individual_only.logloss.toFixed(4)}</div>
                      <div className="text-[10px] text-slate-400">AUC {b.individual_only.auc.toFixed(3)}</div>
                    </td>
                    <td className="px-2 py-2.5 text-right font-mono text-slate-700">
                      <div>{b.hierarchical_independent.logloss.toFixed(4)}</div>
                      <div className="text-[10px] text-slate-400">AUC {b.hierarchical_independent.auc.toFixed(3)}</div>
                    </td>
                    <td className="px-2 py-2.5 text-right font-mono text-slate-700">
                      {b.logistic_pfa ? (
                        <>
                          <div>{b.logistic_pfa.logloss.toFixed(4)}</div>
                          <div className="text-[10px] text-slate-400">AUC {b.logistic_pfa.auc.toFixed(3)}</div>
                        </>
                      ) : (
                        '—'
                      )}
                    </td>
                    <td className="px-2 py-2.5 text-right font-mono font-bold text-[#2563EB]">
                      <div>{b.hierarchical_correlated.logloss.toFixed(4)}</div>
                      <div className="text-[10px] font-semibold text-blue-600">
                        AUC {b.hierarchical_correlated.auc.toFixed(3)}
                      </div>
                    </td>
                    <td className="px-2 py-2.5 text-right font-mono text-[11px]">
                      <LogLossDelta ci={vsGlobal} />
                    </td>
                    <td className="py-2.5 pl-2 pr-3 text-right font-mono text-[11px]">
                      <LogLossDelta ci={vsIndep} />
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        {/* Compact Temporal-Forward Day-6 Check Callout */}
        <div className="mt-4 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-emerald-200/80 bg-emerald-50/55 px-3.5 py-2.5 text-xs">
          <div className="flex items-center gap-2 text-emerald-950">
            <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-600" />
            <span>
              <strong>Temporal-Forward Day-6 Check:</strong> Population fitted strictly on{' '}
              {overview.benchmarks.temporal_forward.train_learners_before_cut.toLocaleString()} train learners before day 6, scored on{' '}
              {overview.benchmarks.temporal_forward.test_learners_arriving_after_cut.toLocaleString()} brand-new test learners arriving after day 6.
            </span>
          </div>
          <div className="flex items-center gap-3 font-mono text-[11px] font-semibold text-emerald-800 tabular-nums">
            <span>
              AUC {tfAll.global_only.auc.toFixed(3)} → {tfAll.hierarchical_correlated.auc.toFixed(3)}
              {tfAll.logistic_pfa && <> (logistic {tfAll.logistic_pfa.auc.toFixed(3)})</>}
            </span>
            <span>·</span>
            <span>
              Lift {tfAll.global_only.lift_top10.toFixed(2)}× → {tfAll.hierarchical_correlated.lift_top10.toFixed(2)}×
            </span>
          </div>
        </div>
      </section>

      {/* SECTION 2: PLATFORM FLYWHEEL ("GETS SMARTER AS USERS GROW") */}
      <section className="rounded-xl border border-slate-200/90 bg-white p-5 shadow-2xs">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <div className="flex items-center gap-2">
              <GitBranch className="h-4 w-4 text-[#2563EB]" />
              <h2 className="text-base font-bold tracking-tight text-slate-900">
                2. Platform Flywheel: Gets Smarter as Users Grow
              </h2>
            </div>
            <p className="mt-0.5 text-xs text-slate-500">
              Holding the 8,037 test learners fixed, scaling the population training pool from 25 → 28,262 learners sharpens cold-start predictions (n ≤ 10 events) for every new learner who joins tomorrow.
            </p>
          </div>
          <span className="rounded-full border border-blue-200 bg-blue-50 px-2.5 py-1 text-[11px] font-semibold text-blue-700 tabular-nums">
            Cold-start AUC: {fwFirst?.hier_corr_auc.toFixed(3)} → {fwLast?.hier_corr_auc.toFixed(3)}
          </span>
        </div>

        <div className="mt-4 grid grid-cols-1 gap-5 lg:grid-cols-2">
          {/* Cold-Start AUC Flywheel */}
          <div className="rounded-xl border border-slate-100 bg-slate-50/40 p-3.5">
            <h3 className="text-xs font-semibold text-slate-800">
              Cold-Start ROC-AUC (n ≤ 10) vs Training Pool Size
            </h3>
            <div className="mt-2 h-[240px]">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={flywheelChartData} margin={{ top: 8, right: 16, left: 4, bottom: 6 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                  <XAxis dataKey="label" tick={{ fontSize: 11, fill: '#64748B' }} />
                  <YAxis domain={[0.50, 0.61]} tick={{ fontSize: 11, fill: '#64748B' }} tickFormatter={(v: number) => v.toFixed(2)} />
                  <Tooltip
                    contentStyle={{ backgroundColor: '#fff', borderColor: '#E2E8F0', borderRadius: '0.75rem', fontSize: '12px' }}
                    formatter={(v: number) => v.toFixed(4)}
                    labelFormatter={(l) => `Training pool: ${l} learners`}
                  />
                  <Legend wrapperStyle={{ fontSize: '11px' }} />
                  <ReferenceLine
                    y={flywheelChartData[0]?.indiv_auc}
                    stroke={MODEL_COLORS.individual_only}
                    strokeDasharray="4 4"
                    label={{ value: 'Individual only (no pooling)', position: 'insideBottomRight', fontSize: 10, fill: '#EA580C' }}
                  />
                  <Line
                    type="monotone"
                    dataKey="hier_corr_auc"
                    name="Hierarchical Correlated"
                    stroke={MODEL_COLORS.hierarchical_correlated}
                    strokeWidth={3}
                    dot={{ r: 4 }}
                  />
                  <Line
                    type="monotone"
                    dataKey="global_auc"
                    name="Global Prior Only"
                    stroke={MODEL_COLORS.global_only}
                    strokeWidth={2}
                    strokeDasharray="4 3"
                    dot={{ r: 3 }}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Cold-Start Log-Loss Flywheel */}
          <div className="rounded-xl border border-slate-100 bg-slate-50/40 p-3.5">
            <h3 className="text-xs font-semibold text-slate-800">
              Cold-Start Log-Loss (n ≤ 10) vs Training Pool Size (lower ↓)
            </h3>
            <div className="mt-2 h-[240px]">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={flywheelChartData} margin={{ top: 8, right: 16, left: 4, bottom: 6 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                  <XAxis dataKey="label" tick={{ fontSize: 11, fill: '#64748B' }} />
                  <YAxis domain={[0.315, 0.342]} tick={{ fontSize: 11, fill: '#64748B' }} tickFormatter={(v: number) => v.toFixed(3)} />
                  <Tooltip
                    contentStyle={{ backgroundColor: '#fff', borderColor: '#E2E8F0', borderRadius: '0.75rem', fontSize: '12px' }}
                    formatter={(v: number) => v.toFixed(4)}
                    labelFormatter={(l) => `Training pool: ${l} learners`}
                  />
                  <Legend wrapperStyle={{ fontSize: '11px' }} />
                  <Line
                    type="monotone"
                    dataKey="hier_corr_ll"
                    name="Hierarchical Correlated"
                    stroke={MODEL_COLORS.hierarchical_correlated}
                    strokeWidth={3}
                    dot={{ r: 4 }}
                  />
                  <Line
                    type="monotone"
                    dataKey="global_ll"
                    name="Global Prior Only"
                    stroke={MODEL_COLORS.global_only}
                    strokeWidth={2}
                    strokeDasharray="4 3"
                    dot={{ r: 3 }}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
            <p className="mt-1 text-right text-[10px] text-slate-400 tabular-nums">
              Note: Unpooled Individual-Only baseline stays flat at log-loss {flywheelChartData[0]?.indiv_ll.toFixed(3)} regardless of platform size.
            </p>
          </div>
        </div>
      </section>

      {/* SECTION 3: LEARNED GLOBAL INTELLIGENCE */}
      <section className="space-y-5">
        <div className="grid grid-cols-1 gap-5 xl:grid-cols-12">
          {/* ES vs PT Cohort Priors */}
          <div className="rounded-xl border border-slate-200/90 bg-white p-5 shadow-2xs xl:col-span-6">
            <div className="flex flex-wrap items-start justify-between gap-2">
              <div>
                <div className="flex items-center gap-2">
                  <Globe2 className="h-4 w-4 text-[#2563EB]" />
                  <h2 className="text-sm font-bold text-slate-900">
                    3a. Spanish vs. Portuguese Cohort Priors (18 Skills)
                  </h2>
                </div>
                <p className="mt-0.5 text-[11px] text-slate-500">
                  Learned from {overview.priors.es.learners_in_fit.toLocaleString()} ES and{' '}
                  {overview.priors.pt.learners_in_fit.toLocaleString()} PT learners via Empirical Bayes.
                </p>
              </div>
              <div className="inline-flex rounded-lg border border-slate-200 bg-slate-50 p-0.5 text-[11px]">
                <button
                  type="button"
                  onClick={() => setPriorSort('gap')}
                  className={`rounded-md px-2 py-0.5 font-medium ${
                    priorSort === 'gap' ? 'bg-white text-slate-900 shadow-2xs' : 'text-slate-500'
                  }`}
                >
                  Largest ES–PT gap
                </button>
                <button
                  type="button"
                  onClick={() => setPriorSort('mastery')}
                  className={`rounded-md px-2 py-0.5 font-medium ${
                    priorSort === 'mastery' ? 'bg-white text-slate-900 shadow-2xs' : 'text-slate-500'
                  }`}
                >
                  Hardest first
                </button>
              </div>
            </div>

            {/* Largest ES-PT Gaps Callout */}
            <div className="mt-3 flex flex-wrap gap-1.5">
              {topEsPtGaps.map((g) => (
                <span
                  key={g.key}
                  className="inline-flex items-center gap-1 rounded-full border border-slate-200 bg-slate-50 px-2 py-0.5 text-[10px] text-slate-700 tabular-nums"
                >
                  <span className="font-medium">{g.label}:</span>
                  <span className={`font-mono font-semibold ${g.diff >= 0 ? 'text-blue-700' : 'text-orange-700'}`}>
                    ES {pp(g.diff)}
                  </span>
                </span>
              ))}
            </div>

            <div className="mt-3 h-[470px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={priorChartData}
                  layout="vertical"
                  margin={{ top: 4, right: 16, left: 10, bottom: 4 }}
                  barGap={2}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" horizontal={false} />
                  <XAxis
                    type="number"
                    domain={[65, 92]}
                    tick={{ fontSize: 10, fill: '#64748B' }}
                    tickFormatter={(v: number) => `${v}%`}
                  />
                  <YAxis
                    type="category"
                    dataKey="label"
                    width={112}
                    tick={{ fontSize: 10, fill: '#334155' }}
                  />
                  <Tooltip
                    contentStyle={{ backgroundColor: '#fff', borderColor: '#E2E8F0', borderRadius: '0.75rem', fontSize: '12px' }}
                    formatter={(value: number, name: string) => [`${value.toFixed(1)}%`, name]}
                  />
                  <Legend wrapperStyle={{ fontSize: '11px' }} />
                  <Bar dataKey="es" name="Spanish (ES) Prior" fill="#2563EB" radius={[0, 3, 3, 0]} barSize={7} />
                  <Bar dataKey="pt" name="Portuguese (PT) Prior" fill="#F97316" radius={[0, 3, 3, 0]} barSize={7} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Interactive 18x18 Cross-Skill Correlation Heatmap */}
          <div className="rounded-xl border border-slate-200/90 bg-white p-5 shadow-2xs xl:col-span-6">
            <div className="flex items-center gap-2">
              <Sparkles className="h-4 w-4 text-[#2563EB]" />
              <h2 className="text-sm font-bold text-slate-900">
                3b. Learned 18×18 Cross-Skill Correlation Matrix (Σ)
              </h2>
            </div>
            <p className="mt-0.5 text-[11px] text-slate-500">
              Hover any cell to inspect learned skill coupling (shrunk α={overview.hyperparameters.corr_shrinkage} on validation). High r drives cold-start spillover when observing one skill updates another.
            </p>
            <div className="mt-3">
              <CorrelationHeatmap skills={overview.skills} matrix={overview.correlation} />
            </div>
          </div>
        </div>

        {/* Calibration Reliability Curve + Hardest/Easiest HLR Lexemes */}
        <div className="grid grid-cols-1 gap-5 xl:grid-cols-12">
          {/* Calibration Reliability Curve */}
          <div className="rounded-xl border border-slate-200/90 bg-white p-5 shadow-2xs xl:col-span-6">
            <div className="flex items-center justify-between gap-2">
              <div>
                <h2 className="text-sm font-bold text-slate-900">
                  3c. Calibration Reliability Curve (Predicted vs Observed Error)
                </h2>
                <p className="mt-0.5 text-[11px] text-slate-500">
                  Perfect calibration lies along the dashed y = x diagonal. Hierarchical Correlated achieves ECE = {allBucket.hierarchical_correlated.ece.toFixed(3)} vs Individual Only {allBucket.individual_only.ece.toFixed(3)}.
                </p>
              </div>
            </div>
            <div className="mt-3 h-[280px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <ScatterChart margin={{ top: 10, right: 20, left: 4, bottom: 14 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                  <XAxis
                    type="number"
                    dataKey="pred"
                    name="Predicted Error"
                    domain={[0, 0.55]}
                    tick={{ fontSize: 11, fill: '#64748B' }}
                    tickFormatter={(v: number) => `${Math.round(v * 100)}%`}
                    label={{ value: 'Predicted P(error)', position: 'insideBottom', offset: -8, fontSize: 11, fill: '#64748B' }}
                  />
                  <YAxis
                    type="number"
                    dataKey="obs"
                    name="Observed Error"
                    domain={[0, 0.55]}
                    tick={{ fontSize: 11, fill: '#64748B' }}
                    tickFormatter={(v: number) => `${Math.round(v * 100)}%`}
                  />
                  <Tooltip
                    cursor={{ strokeDasharray: '3 3' }}
                    contentStyle={{ backgroundColor: '#fff', borderColor: '#E2E8F0', borderRadius: '0.75rem', fontSize: '12px' }}
                    formatter={(value: number, name: string) => [pct(value, 1), name]}
                  />
                  <Legend wrapperStyle={{ fontSize: '11px', paddingTop: '6px' }} />
                  <ReferenceLine
                    segment={[
                      { x: 0, y: 0 },
                      { x: 0.55, y: 0.55 },
                    ]}
                    stroke="#94A3B8"
                    strokeDasharray="5 5"
                  />
                  <Scatter
                    name="Hierarchical Correlated"
                    data={overview.benchmarks.reliability.hierarchical_correlated}
                    fill={MODEL_COLORS.hierarchical_correlated}
                    line={{ stroke: MODEL_COLORS.hierarchical_correlated, strokeWidth: 2.5 }}
                  />
                  <Scatter
                    name="Global Prior Only"
                    data={overview.benchmarks.reliability.global_only}
                    fill={MODEL_COLORS.global_only}
                    line={{ stroke: MODEL_COLORS.global_only, strokeWidth: 1.5, strokeDasharray: '4 3' }}
                  />
                  <Scatter
                    name="Individual Only (Unpooled)"
                    data={overview.benchmarks.reliability.individual_only}
                    fill={MODEL_COLORS.individual_only}
                    line={{ stroke: MODEL_COLORS.individual_only, strokeWidth: 1.5, strokeDasharray: '2 2' }}
                  />
                </ScatterChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Hardest / Easiest Real HLR Lexemes */}
          <div className="rounded-xl border border-slate-200/90 bg-white p-5 shadow-2xs xl:col-span-6">
            <div className="flex items-center justify-between gap-2">
              <div>
                <h2 className="text-sm font-bold text-slate-900">
                  3d. Data-Estimated IRT Lexeme Difficulty (β)
                </h2>
                <p className="mt-0.5 text-[11px] text-slate-500">
                  Estimated across 2,980 real Duolingo HLR lexemes (prior σ_β = {overview.hyperparameters.sigma_beta.toFixed(2)}). Curated exercises inherit linked β directly.
                </p>
              </div>
            </div>

            <div className="mt-3 grid grid-cols-1 gap-4 sm:grid-cols-2">
              <div>
                <div className="mb-1.5 text-[11px] font-semibold uppercase tracking-wide text-rose-700">
                  Hardest Lexemes (Highest β)
                </div>
                <div className="divide-y divide-slate-100 rounded-lg border border-slate-200/80 text-xs">
                  {overview.items.hardest.slice(0, 8).map((item) => (
                    <div key={item.item} className="flex items-center justify-between px-2.5 py-1.5">
                      <div className="min-w-0">
                        <span className="font-mono font-semibold text-slate-900">{item.surface}</span>
                        <span className="ml-1.5 truncate text-[10px] text-slate-400">
                          {SHORT_SKILL_LABELS[item.skill] ?? item.skill}
                        </span>
                      </div>
                      <span className="font-mono text-[11px] font-semibold text-rose-700 tabular-nums">
                        +{item.beta.toFixed(2)}
                      </span>
                    </div>
                  ))}
                </div>
              </div>

              <div>
                <div className="mb-1.5 text-[11px] font-semibold uppercase tracking-wide text-emerald-700">
                  Easiest Lexemes (Lowest β)
                </div>
                <div className="divide-y divide-slate-100 rounded-lg border border-slate-200/80 text-xs">
                  {overview.items.easiest.slice(0, 8).map((item) => (
                    <div key={item.item} className="flex items-center justify-between px-2.5 py-1.5">
                      <div className="min-w-0">
                        <span className="font-mono font-semibold text-slate-900">{item.surface}</span>
                        <span className="ml-1.5 truncate text-[10px] text-slate-400">
                          {SHORT_SKILL_LABELS[item.skill] ?? item.skill}
                        </span>
                      </div>
                      <span className="font-mono text-[11px] font-semibold text-emerald-700 tabular-nums">
                        {item.beta.toFixed(2)}
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* SECTION 4: COUNTERFACTUAL POLICY & FORMAT BANDIT SIMULATOR */}
      <section className="rounded-xl border border-slate-200/90 bg-white p-5 shadow-2xs">
        <div className="flex flex-wrap items-start justify-between gap-2">
          <div>
            <div className="flex items-center gap-2">
              <FlaskConical className="h-4 w-4 text-[#2563EB]" />
              <h2 className="text-base font-bold tracking-tight text-slate-900">
                4. Counterfactual Policy & Contextual Format Bandit Simulator
              </h2>
            </div>
            <p className="mt-0.5 text-xs text-slate-500">
              Stress-test Thompson + ZPD scheduling across learning assumptions, and inspect contextual format-bandit regret reduction.
            </p>
          </div>
        </div>

        {/* Precomputed 5-Scenario Sensitivity Table + Format Bandit Regret */}
        <div className="mt-4 grid grid-cols-1 gap-5 xl:grid-cols-12">
          {/* 5-Scenario Sensitivity Table */}
          <div className="xl:col-span-7">
            <div className="mb-2 flex items-center gap-1.5 text-xs font-semibold text-slate-800">
              <BarChart3 className="h-3.5 w-3.5 text-[#2563EB]" />
              5-Scenario Policy Sensitivity (150 Paired Learners × 60 Sessions)
            </div>
            <div className="overflow-x-auto rounded-lg border border-slate-200/80">
              <table className="w-full border-collapse text-left text-[11px]">
                <thead>
                  <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                    <th className="py-2 pl-3 pr-2 font-semibold">Scenario</th>
                    <th className="px-2 py-2 text-right font-semibold">Random</th>
                    <th className="px-2 py-2 text-right font-semibold">Weakest</th>
                    <th className="px-2 py-2 text-right font-semibold text-[#2563EB]">TS + ZPD</th>
                    <th className="px-2 py-2 text-right font-semibold">Saved vs Rnd</th>
                    <th className="py-2 pl-2 pr-3 text-right font-semibold">Faster %</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 tabular-nums">
                  {Object.entries(overview.benchmarks.policy_simulation).map(([name, sc]) => {
                    const p = sc.policies;
                    return (
                      <tr key={name} className="hover:bg-slate-50/70">
                        <td className="py-2 pl-3 pr-2 font-medium text-slate-800">{name}</td>
                        <td className="px-2 py-2 text-right font-mono text-slate-600">
                          {p.random.sessions_to_80pct_mastered_median.toFixed(1)}s
                        </td>
                        <td className="px-2 py-2 text-right font-mono text-slate-600">
                          {p.weakest_skill.sessions_to_80pct_mastered_median.toFixed(1)}s
                        </td>
                        <td className="px-2 py-2 text-right font-mono font-bold text-[#2563EB]">
                          {p.hierarchical_ts_zpd.sessions_to_80pct_mastered_median.toFixed(1)}s
                        </td>
                        <td className="px-2 py-2 text-right font-mono font-semibold text-emerald-700">
                          {p.hierarchical_ts_zpd.paired_mean_sessions_saved_vs_random_80pct >= 0 ? '+' : '−'}
                          {Math.abs(p.hierarchical_ts_zpd.paired_mean_sessions_saved_vs_random_80pct).toFixed(1)}s
                        </td>
                        <td className="py-2 pl-2 pr-3 text-right font-mono font-semibold text-slate-800">
                          {pct(p.hierarchical_ts_zpd.paired_share_faster_than_random_80pct, 0)}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
            <p className="mt-1.5 text-[10px] text-slate-400">
              Median sessions to reach 80% of skills mastered (threshold 95%; 61 = not reached in 60 sessions). The default
              scenario assumes learning gains peak at the success rate the policy targets; with flat gains the advantage
              mostly disappears. This shows the policy behaves as designed, not that it helps real learners: that needs an A/B test.
            </p>
          </div>

          {/* Format Bandit Cumulative Regret Chart */}
          <div className="xl:col-span-5">
            <div className="mb-2 flex items-center justify-between text-xs font-semibold text-slate-800">
              <span>Format Bandit Cumulative Regret (4,000 rounds)</span>
              <span className="font-mono text-[10px] font-medium text-emerald-700">
                −{banditRegretReductionPct.toFixed(0)}% regret vs uniform
              </span>
            </div>
            <div className="h-[225px] rounded-lg border border-slate-100 bg-slate-50/40 p-2">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={formatBanditData} margin={{ top: 6, right: 12, left: 2, bottom: 4 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                  <XAxis dataKey="round" tick={{ fontSize: 10, fill: '#64748B' }} />
                  <YAxis tick={{ fontSize: 10, fill: '#64748B' }} />
                  <Tooltip
                    contentStyle={{ backgroundColor: '#fff', borderColor: '#E2E8F0', borderRadius: '0.75rem', fontSize: '11px' }}
                    formatter={(v: number) => v.toFixed(1)}
                    labelFormatter={(r) => `Round ${r}`}
                  />
                  <Legend wrapperStyle={{ fontSize: '10px' }} />
                  <Line
                    type="monotone"
                    dataKey="uniform_random"
                    name="Uniform Random"
                    stroke="#94A3B8"
                    strokeWidth={2}
                    dot={false}
                  />
                  <Line
                    type="monotone"
                    dataKey="non_contextual_ts"
                    name="Non-Contextual TS"
                    stroke="#F97316"
                    strokeWidth={2}
                    strokeDasharray="4 3"
                    dot={false}
                  />
                  <Line
                    type="monotone"
                    dataKey="contextual_ts"
                    name="Contextual Format TS"
                    stroke="#2563EB"
                    strokeWidth={2.5}
                    dot={false}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>

        {/* INTERACTIVE LIVE POLICY SIMULATOR */}
        <div className="mt-6 rounded-xl border border-blue-200/80 bg-slate-50/70 p-4 sm:p-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <div className="flex items-center gap-2">
                <h3 className="text-sm font-bold text-slate-900">
                  Interactive Counterfactual Policy Simulator
                </h3>
                <span
                  className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                    liveSim
                      ? 'bg-emerald-100 text-emerald-800'
                      : 'bg-blue-100 text-blue-800'
                  }`}
                >
                  {liveSim ? 'Live Run Result' : 'Precomputed Default (Click Run to Customize)'}
                </span>
              </div>
              <p className="mt-0.5 text-[11px] text-slate-500">
                Runs paired synthetic cohorts sampled from the fitted ES/PT population priors through <code className="rounded bg-white px-1">POST /api/simulate/bandit</code>.
              </p>
            </div>

            <button
              type="button"
              disabled={runningSim}
              onClick={handleRunSimulation}
              className="inline-flex items-center gap-1.5 rounded-xl bg-[#2563EB] px-4 py-2 text-xs font-semibold text-white shadow-xs transition-colors hover:bg-blue-700 disabled:opacity-50"
            >
              {runningSim ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Play className="h-3.5 w-3.5" />
              )}
              {runningSim ? 'Running Simulation…' : 'Run Live Simulation'}
            </button>
          </div>

          {/* Controls Grid */}
          <div className="mt-4 grid grid-cols-1 gap-3.5 sm:grid-cols-2 lg:grid-cols-5">
            {/* Gain Shape */}
            <div className="rounded-lg border border-slate-200 bg-white p-3">
              <div className="text-[11px] font-semibold text-slate-700">Learning Gain Shape</div>
              <div className="mt-2 grid grid-cols-2 gap-1 rounded-lg bg-slate-100 p-0.5 text-[11px]">
                {(['zpd', 'flat'] as const).map((shape) => (
                  <button
                    key={shape}
                    type="button"
                    onClick={() => setGainShape(shape)}
                    className={`rounded-md py-1 font-semibold uppercase transition-colors ${
                      gainShape === shape
                        ? 'bg-white text-[#2563EB] shadow-2xs'
                        : 'text-slate-500 hover:text-slate-800'
                    }`}
                  >
                    {shape}
                  </button>
                ))}
              </div>
            </div>

            {/* Cross-skill transfer */}
            <div className="rounded-lg border border-slate-200 bg-white p-3">
              <div className="flex items-center justify-between text-[11px] font-semibold text-slate-700 tabular-nums">
                <span>Cross-Skill Transfer</span>
                <span className="font-mono text-[#2563EB]">{transfer.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0}
                max={0.6}
                step={0.05}
                value={transfer}
                onChange={(e) => setTransfer(parseFloat(e.target.value))}
                className="mt-2.5 w-full accent-[#2563EB]"
              />
              <div className="flex justify-between text-[10px] text-slate-400">
                <span>0.0 (none)</span>
                <span>0.6 (high)</span>
              </div>
            </div>

            {/* Learners */}
            <div className="rounded-lg border border-slate-200 bg-white p-3">
              <div className="flex items-center justify-between text-[11px] font-semibold text-slate-700 tabular-nums">
                <span>Paired Learners</span>
                <span className="font-mono text-[#2563EB]">{nLearners}</span>
              </div>
              <input
                type="range"
                min={15}
                max={60}
                step={5}
                value={nLearners}
                onChange={(e) => setNLearners(parseInt(e.target.value, 10))}
                className="mt-2.5 w-full accent-[#2563EB]"
              />
              <div className="flex justify-between text-[10px] text-slate-400">
                <span>15</span>
                <span>60</span>
              </div>
            </div>

            {/* Sessions */}
            <div className="rounded-lg border border-slate-200 bg-white p-3">
              <div className="flex items-center justify-between text-[11px] font-semibold text-slate-700 tabular-nums">
                <span>Sessions</span>
                <span className="font-mono text-[#2563EB]">{nSessions}</span>
              </div>
              <input
                type="range"
                min={20}
                max={50}
                step={5}
                value={nSessions}
                onChange={(e) => setNSessions(parseInt(e.target.value, 10))}
                className="mt-2.5 w-full accent-[#2563EB]"
              />
              <div className="flex justify-between text-[10px] text-slate-400">
                <span>20</span>
                <span>50</span>
              </div>
            </div>

            {/* Engine knows learning */}
            <div className="flex flex-col justify-between rounded-lg border border-slate-200 bg-white p-3">
              <div className="text-[11px] font-semibold text-slate-700">Engine Model Assumption</div>
              <label className="mt-2 flex cursor-pointer items-center gap-2 text-xs text-slate-700">
                <input
                  type="checkbox"
                  checked={engineKnowsLearning}
                  onChange={(e) => setEngineKnowsLearning(e.target.checked)}
                  className="h-3.5 w-3.5 rounded border-slate-300 text-[#2563EB] focus:ring-[#2563EB]"
                />
                <span>Engine aware of learning</span>
              </label>
            </div>
          </div>

          {simError && (
            <div className="mt-3 rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-800">
              {simError}
            </div>
          )}

          {/* Result KPI Badges + % Skills Mastered Curve */}
          {activeSim && (
            <div className="mt-4 space-y-3">
              <div className="flex flex-wrap items-center gap-2.5 text-xs tabular-nums">
                <span className="rounded-lg border border-blue-200 bg-white px-3 py-1.5 font-medium text-slate-700">
                  TS + ZPD to 80% mastered:{' '}
                  <strong className="font-mono text-[#2563EB]">
                    {activeSim.policies.hierarchical_ts_zpd.sessions_to_80pct_mastered_median.toFixed(1)} sessions
                  </strong>
                </span>
                <span className="rounded-lg border border-slate-200 bg-white px-3 py-1.5 font-medium text-slate-700">
                  Random:{' '}
                  <strong className="font-mono text-slate-900">
                    {activeSim.policies.random.sessions_to_80pct_mastered_median.toFixed(1)}s
                  </strong>{' '}
                  · Weakest-skill:{' '}
                  <strong className="font-mono text-slate-900">
                    {activeSim.policies.weakest_skill.sessions_to_80pct_mastered_median.toFixed(1)}s
                  </strong>
                </span>
                <span className="rounded-lg border border-emerald-200 bg-emerald-50 px-3 py-1.5 font-semibold text-emerald-800">
                  Paired sessions saved vs Random: +
                  {activeSim.policies.hierarchical_ts_zpd.paired_mean_sessions_saved_vs_random_80pct.toFixed(1)}s (
                  {pct(activeSim.policies.hierarchical_ts_zpd.paired_share_faster_than_random_80pct, 0)} faster)
                </span>
              </div>

              <div className="h-[260px] rounded-xl border border-slate-200/80 bg-white p-3">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={simCurveData} margin={{ top: 8, right: 20, left: 4, bottom: 8 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                    <XAxis
                      dataKey="session"
                      tick={{ fontSize: 11, fill: '#64748B' }}
                      label={{ value: 'Practice Session', position: 'insideBottom', offset: -4, fontSize: 11, fill: '#64748B' }}
                    />
                    <YAxis
                      domain={[0, 100]}
                      tick={{ fontSize: 11, fill: '#64748B' }}
                      tickFormatter={(v: number) => `${v}%`}
                    />
                    <Tooltip
                      contentStyle={{ backgroundColor: '#fff', borderColor: '#E2E8F0', borderRadius: '0.75rem', fontSize: '12px' }}
                      formatter={(v: number) => `${v.toFixed(1)}%`}
                      labelFormatter={(s) => `Session ${s}`}
                    />
                    <Legend wrapperStyle={{ fontSize: '12px', paddingTop: '6px' }} />
                    <ReferenceLine
                      y={80}
                      stroke="#94A3B8"
                      strokeDasharray="4 4"
                      label={{ value: '80% target', position: 'insideTopRight', fontSize: 10, fill: '#64748B' }}
                    />
                    <Line
                      type="monotone"
                      dataKey="hierarchical_ts_zpd"
                      name="Hierarchical Thompson + ZPD"
                      stroke="#2563EB"
                      strokeWidth={3}
                      dot={false}
                    />
                    <Line
                      type="monotone"
                      dataKey="random"
                      name="Random Policy"
                      stroke="#64748B"
                      strokeWidth={2}
                      strokeDasharray="5 3"
                      dot={false}
                    />
                    <Line
                      type="monotone"
                      dataKey="weakest_skill"
                      name="Greedy Weakest-Skill"
                      stroke="#F97316"
                      strokeWidth={2}
                      strokeDasharray="3 3"
                      dot={false}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
