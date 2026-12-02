import { useCallback, useEffect, useMemo, useState } from 'react';
import { AlertTriangle, Loader2, RefreshCw } from 'lucide-react';
import { api } from './api';
import { Header, type TabId } from './components/Header';
import type {
  HealthResponse,
  ModelOverviewResponse,
  StudentState,
  StudentSummary,
} from './types';
import { ModelLabView } from './views/ModelLabView';
import { PracticeView } from './views/PracticeView';
import { TeacherBriefView } from './views/TeacherBriefView';

export default function App() {
  const [activeTab, setActiveTab] = useState<TabId>('practice');
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthLoading, setHealthLoading] = useState(false);
  const [students, setStudents] = useState<StudentSummary[]>([]);
  const [selectedStudentId, setSelectedStudentId] = useState<string | null>(null);
  const [overview, setOverview] = useState<ModelOverviewResponse | null>(null);

  const [bootLoading, setBootLoading] = useState(true);
  const [bootError, setBootError] = useState<string | null>(null);
  const [resetting, setResetting] = useState(false);
  const [resetEpoch, setResetEpoch] = useState(0);

  const loadAll = useCallback(async () => {
    setBootLoading(true);
    setBootError(null);
    try {
      const [h, sts, ov] = await Promise.all([
        api.health(),
        api.listStudents(),
        api.modelOverview(),
      ]);
      setHealth(h);
      setStudents(sts);
      setOverview(ov);
      setSelectedStudentId((prev) =>
        prev && sts.some((s) => s.id === prev) ? prev : (sts[0]?.id ?? null),
      );
    } catch (err) {
      setBootError(
        err instanceof Error
          ? err.message
          : 'Could not reach the FastAPI backend on http://127.0.0.1:8000',
      );
    } finally {
      setBootLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadAll();
  }, [loadAll]);

  const handleRefreshHealth = async () => {
    setHealthLoading(true);
    try {
      const h = await api.health();
      setHealth(h);
    } catch {
      setHealth(null);
    } finally {
      setHealthLoading(false);
    }
  };

  const handleRefreshStudents = useCallback(async () => {
    const sts = await api.listStudents();
    setStudents(sts);
  }, []);

  const handleReset = async () => {
    setResetting(true);
    try {
      await api.resetDemo();
      const [h, sts] = await Promise.all([api.health(), api.listStudents()]);
      setHealth(h);
      setStudents(sts);
      setSelectedStudentId(sts[0]?.id ?? null);
      setResetEpoch((n) => n + 1);
    } finally {
      setResetting(false);
    }
  };

  const handleStudentCreated = useCallback((created: StudentState) => {
    const summary: StudentSummary = {
      id: created.id,
      name: created.name,
      l1: created.l1,
      kind: created.kind,
      history: created.history,
      events_absorbed: created.events_absorbed,
      attempts_absorbed: created.attempts_absorbed,
      confidence: created.confidence,
      mean_mastery: created.mean_mastery,
      weakest_skills: created.weakest_skills,
    };
    setStudents((prev) => [summary, ...prev]);
  }, []);

  const handleStudentUpdated = useCallback((updated: StudentSummary) => {
    setStudents((prev) => prev.map((s) => (s.id === updated.id ? updated : s)));
  }, []);

  const skillLabels = useMemo(() => {
    const map: Record<string, string> = {};
    for (const sk of overview?.skills ?? []) {
      map[sk.key] = sk.label;
    }
    return map;
  }, [overview]);

  return (
    <div className="min-h-screen bg-[#F8FAFC] text-[#0F172A]">
      <Header
        activeTab={activeTab}
        onTabChange={setActiveTab}
        health={health}
        healthLoading={healthLoading}
        onRefreshHealth={handleRefreshHealth}
        resetting={resetting}
        onReset={handleReset}
      />

      <main className="mx-auto max-w-[1440px] px-4 py-5 sm:px-6">
        {bootLoading ? (
          <div className="flex h-80 flex-col items-center justify-center gap-3 rounded-xl border border-slate-200 bg-white shadow-2xs">
            <Loader2 className="h-6 w-6 animate-spin text-[#2563EB]" />
            <div className="text-center">
              <p className="text-sm font-semibold text-slate-900">
                Connecting to Adaptive Learner Intelligence Engine…
              </p>
              <p className="mt-0.5 text-xs text-slate-500">
                Loading 36 held-out ES/PT learners, 18-skill population model, and benchmark suite
              </p>
            </div>
          </div>
        ) : bootError ? (
          <div className="mx-auto mt-10 max-w-lg rounded-xl border border-rose-200 bg-white p-6 shadow-xs">
            <div className="flex items-start gap-3">
              <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-rose-600" />
              <div className="flex-1">
                <h2 className="text-sm font-bold text-slate-900">Backend API Not Reachable</h2>
                <p className="mt-1 text-xs leading-relaxed text-slate-600">{bootError}</p>
                <div className="mt-3 rounded-lg bg-slate-900 p-3 font-mono text-[11px] text-slate-100">
                  uv run uvicorn backend.api.main:app --port 8000 --reload
                </div>
                <button
                  type="button"
                  onClick={() => void loadAll()}
                  className="mt-4 inline-flex items-center gap-1.5 rounded-lg bg-[#2563EB] px-3.5 py-2 text-xs font-semibold text-white hover:bg-blue-700"
                >
                  <RefreshCw className="h-3.5 w-3.5" />
                  Retry Connection
                </button>
              </div>
            </div>
          </div>
        ) : (
          <>
            {activeTab === 'practice' && (
              <PracticeView
                key={`practice-${resetEpoch}`}
                students={students}
                selectedStudentId={selectedStudentId}
                onSelectStudent={setSelectedStudentId}
                onStudentCreated={handleStudentCreated}
                onStudentUpdated={handleStudentUpdated}
                skillLabels={skillLabels}
              />
            )}

            {activeTab === 'brief' && (
              <TeacherBriefView
                key={`brief-${resetEpoch}`}
                students={students}
                skills={overview?.skills ?? []}
                llmAvailable={health?.llm?.available ?? null}
                onStudentCreated={handleStudentCreated}
                onRefreshStudents={handleRefreshStudents}
              />
            )}

            {activeTab === 'lab' && <ModelLabView overview={overview} />}
          </>
        )}
      </main>
    </div>
  );
}
