import { Activity, BookOpen, Cpu, FlaskConical, RefreshCw, RotateCcw, Users } from 'lucide-react';
import type { HealthResponse } from '../types';

export type TabId = 'practice' | 'brief' | 'lab';

interface HeaderProps {
  activeTab: TabId;
  onTabChange: (tab: TabId) => void;
  health: HealthResponse | null;
  healthLoading: boolean;
  onRefreshHealth: () => void;
  resetting: boolean;
  onReset: () => void;
}

const TABS: Array<{ id: TabId; label: string; short: string; icon: typeof BookOpen }> = [
  { id: 'practice', label: '1. Student Practice', short: 'Practice', icon: BookOpen },
  { id: 'brief', label: '2. Drop-In Teacher Brief', short: 'Teacher Brief', icon: Users },
  { id: 'lab', label: '3. Model Lab', short: 'Model Lab', icon: FlaskConical },
];

export function Header({
  activeTab,
  onTabChange,
  health,
  healthLoading,
  onRefreshHealth,
  resetting,
  onReset,
}: HeaderProps) {
  const apiOnline = health?.status === 'ok';
  const llmOnline = health?.llm?.available === true;

  return (
    <header className="sticky top-0 z-30 border-b border-slate-200/90 bg-white/95 backdrop-blur">
      <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-3 px-4 py-2.5 sm:px-6">
        {/* Brand */}
        <div className="flex items-center gap-3">
          <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-gradient-to-br from-[#2563EB] to-[#1D4ED8] text-white shadow-sm ring-1 ring-blue-700/10">
            <span className="text-sm font-bold tracking-tight">OE</span>
          </div>
          <div className="leading-tight">
            <div className="flex items-center gap-2">
              <h1 className="text-sm font-semibold tracking-tight text-slate-900 sm:text-[15px]">
                Open English <span className="font-normal text-slate-400">·</span> Adaptive Learner Intelligence
              </h1>
            </div>
            <p className="hidden text-[11px] text-slate-500 sm:block">
              Hierarchical Bayesian IRT + Cross-Skill Transfer · 4.59M LATAM Events
            </p>
          </div>
        </div>

        {/* Navigation Tabs */}
        <nav className="flex items-center gap-1 rounded-xl border border-slate-200/80 bg-slate-100/75 p-1">
          {TABS.map((tab) => {
            const Icon = tab.icon;
            const active = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => onTabChange(tab.id)}
                className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition-all sm:text-[13px] ${
                  active
                    ? 'bg-white text-[#2563EB] shadow-xs ring-1 ring-slate-200/80'
                    : 'text-slate-600 hover:bg-white/60 hover:text-slate-900'
                }`}
              >
                <Icon className="h-3.5 w-3.5 shrink-0" />
                <span className="hidden md:inline">{tab.label}</span>
                <span className="md:hidden">{tab.short}</span>
              </button>
            );
          })}
        </nav>

        {/* Status Strip */}
        <div className="flex items-center gap-2">
          {/* Backend Health */}
          <div
            title={
              apiOnline
                ? `Backend online · ${health.students} learners · ${health.exercises} exercises`
                : 'Backend API unavailable (start uvicorn on port 8000)'
            }
            className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] font-medium ${
              apiOnline
                ? 'border-emerald-200 bg-emerald-50 text-emerald-700'
                : 'border-rose-200 bg-rose-50 text-rose-700'
            }`}
          >
            <Activity className="h-3 w-3" />
            <span className="hidden xl:inline">{apiOnline ? 'Engine Online' : 'API Offline'}</span>
            <span className={`h-1.5 w-1.5 rounded-full ${apiOnline ? 'bg-emerald-500' : 'bg-rose-500'}`} />
          </div>

          {/* LFM2.5-230M Status (clickable to refresh /api/health) */}
          <button
            type="button"
            onClick={onRefreshHealth}
            disabled={healthLoading}
            title={
              llmOnline
                ? `Local LFM2.5-230M online at ${health?.llm?.url ?? '127.0.0.1:8092'} (${health?.llm?.model ?? 'ready'}). Click to re-check.`
                : `LFM2.5-230M offline (${health?.llm?.url ?? '127.0.0.1:8092'}) — using deterministic fact templates. Start mlx_lm.server and click to re-check.`
            }
            className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] font-medium transition-colors ${
              llmOnline
                ? 'border-blue-200 bg-blue-50 text-blue-700 hover:bg-blue-100'
                : 'border-slate-200 bg-slate-50 text-slate-600 hover:bg-slate-100'
            }`}
          >
            {healthLoading ? (
              <RefreshCw className="h-3 w-3 animate-spin" />
            ) : (
              <Cpu className="h-3 w-3" />
            )}
            <span>{llmOnline ? 'LFM2.5-230M Online' : 'Template Fallback'}</span>
          </button>

          {/* Reset Demo */}
          <button
            type="button"
            onClick={onReset}
            disabled={resetting}
            title="Reset all live practice answers, created cold-start students, and teacher feedback back to initial state"
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-[11px] font-medium text-slate-700 shadow-2xs transition-colors hover:border-slate-300 hover:bg-slate-50 disabled:opacity-50"
          >
            <RotateCcw className={`h-3 w-3 ${resetting ? 'animate-spin' : ''}`} />
            <span className="hidden sm:inline">{resetting ? 'Resetting…' : 'Reset Demo'}</span>
          </button>
        </div>
      </div>
    </header>
  );
}
