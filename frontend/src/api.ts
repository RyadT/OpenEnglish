import type {
  HealthResponse,
  L1Code,
  ModelOverviewResponse,
  NextExerciseResponse,
  PolicySimResponse,
  RespondResponse,
  SimRequestPayload,
  StudentState,
  StudentSummary,
  TeacherBriefResponse,
  TeacherFeedbackResponse,
} from './types';

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, {
    ...init,
    headers: {
      'Content-Type': 'application/json',
      ...(init?.headers ?? {}),
    },
  });
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (body?.detail) {
        detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail);
      }
    } catch {
      // ignore non-json errors
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => request<HealthResponse>('/api/health'),
  modelOverview: () => request<ModelOverviewResponse>('/api/model/overview'),
  listStudents: () => request<StudentSummary[]>('/api/students'),
  createStudent: (l1: L1Code, name?: string) =>
    request<StudentState>('/api/students', {
      method: 'POST',
      body: JSON.stringify({ l1, name: name?.trim() ? name.trim() : null }),
    }),
  studentState: (sid: string) => request<StudentState>(`/api/students/${encodeURIComponent(sid)}/state`),
  nextExercise: (sid: string, seed?: number) =>
    request<NextExerciseResponse>(`/api/students/${encodeURIComponent(sid)}/next-exercise`, {
      method: 'POST',
      body: JSON.stringify(seed !== undefined ? { seed } : {}),
    }),
  respond: (sid: string, exerciseId: string, choice: number) =>
    request<RespondResponse>(`/api/students/${encodeURIComponent(sid)}/respond`, {
      method: 'POST',
      body: JSON.stringify({ exercise_id: exerciseId, choice }),
    }),
  teacherBrief: (studentIds: string[], useLlm: boolean) =>
    request<TeacherBriefResponse>('/api/teacher/brief', {
      method: 'POST',
      body: JSON.stringify({ student_ids: studentIds, use_llm: useLlm }),
    }),
  teacherFeedback: (
    observations: Array<{
      student_id: string;
      skill: string;
      observation: 'struggled' | 'mastered_in_speech';
    }>,
  ) =>
    request<TeacherFeedbackResponse>('/api/teacher/feedback', {
      method: 'POST',
      body: JSON.stringify({ observations }),
    }),
  runSimulation: (payload: SimRequestPayload) =>
    request<PolicySimResponse>('/api/simulate/bandit', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  resetDemo: () =>
    request<{ status: string; students: number }>('/api/reset', {
      method: 'POST',
    }),
};
