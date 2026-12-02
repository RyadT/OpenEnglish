export type L1Code = 'es' | 'pt';
export type EvidenceSource =
  | 'cohort prior only'
  | 'borrowed from correlated skills'
  | 'direct evidence'
  | 'teacher observation'
  | 'direct + teacher evidence';

export type ExerciseFormat = 'error_spot' | 'fill_blank' | 'mini_dialogue';
export type MasteryBand = 'solid' | 'developing' | 'needs work';

export interface LlmStatus {
  url: string;
  available: boolean | null;
  model: string | null;
  calls: number;
  accepted: number;
  rejected: number;
  fallback_unavailable: number;
}

export interface HealthResponse {
  status: string;
  students: number;
  exercises: number;
  llm: LlmStatus;
}

export interface StudentHistory {
  source: string;
  sessions: number;
  events: number;
  attempts: number;
  errors: number;
  span_days: number;
  history_tag?: 'short' | 'medium' | 'long' | string | null;
}

export interface WeakestSkillRef {
  skill: string;
  label: string;
  mastery: number;
}

export interface StudentSummary {
  id: string;
  name: string;
  l1: L1Code;
  kind: 'real' | 'new';
  history: StudentHistory;
  events_absorbed: number;
  attempts_absorbed: number;
  confidence: string;
  mean_mastery: number;
  weakest_skills: WeakestSkillRef[];
}

export interface SkillRow {
  skill: string;
  label: string;
  mastery: number;
  mastery_ci95: [number, number];
  p_mastered: number;
  band: MasteryBand;
  theta_mean: number;
  theta_sd: number;
  prior: {
    theta_mean: number;
    theta_sd: number;
    mastery: number;
  };
  shrinkage: {
    data_weight: number;
    prior_weight: number;
    evidence_source: EvidenceSource;
    direct_attempts: number;
    direct_errors: number;
    teacher_observations: number;
  };
  forgetting: {
    hours_since_practice: number | null;
    p_error_now: number;
    p_error_right_after_practice: number;
    recall_drop: number;
  };
}

export interface ErrorTrap {
  key: string;
  label: string;
  skill: string;
  skill_label: string;
  attempts: number;
  errors: number;
  expected_errors: number;
  excess_errors: number;
  source: string;
}

export interface LogEntry {
  type: 'exercise' | 'teacher_observation';
  skill: string;
  mastery_before: number;
  mastery_after: number;
  exercise_id?: string;
  format?: ExerciseFormat;
  correct?: boolean;
  p_error_predicted?: number;
  observation?: 'struggled' | 'mastered_in_speech';
}

export interface StudentState extends StudentSummary {
  mastery_target: number;
  skills: SkillRow[];
  error_traps: ErrorTrap[];
  posterior_correlation: number[][];
  recent_log: LogEntry[];
}

export interface ExercisePublic {
  id: string;
  skill: string;
  skill_idx: number;
  format: ExerciseFormat;
  prompt: string;
  options: string[];
  target: string;
  l1_note: string;
  beta: number;
  linked_lexemes: number;
}

export interface SpilloverTarget {
  skill: string;
  variance_reduction: number;
  correlation: number;
}

export interface SkillChoiceRationale {
  exercise_id: string;
  skill: string;
  skill_idx: number;
  score: number;
  p_error_predictive: number;
  p_success_draw: number;
  zpd_score: number;
  need: number;
  info_gain: number;
  theta_draw: number;
  theta_mean: number;
  theta_sd: number;
  mastery_mean: number;
  spillover: SpilloverTarget[];
  candidates_considered: number;
}

export interface FormatChoiceRationale {
  format: ExerciseFormat;
  p_no_recurrence: Record<ExerciseFormat, number>;
  thompson_draws: Record<ExerciseFormat, number>;
  observations: Record<ExerciseFormat, number>;
}

export interface NextExerciseResponse {
  exercise: ExercisePublic;
  rationale: {
    summary: string;
    skill_choice: SkillChoiceRationale;
    format_choice: FormatChoiceRationale;
    chosen_exercise: {
      p_error_predictive: number;
      difficulty_beta: number;
      difficulty_source: string;
      recall_gap_hours: number;
    };
  };
}

export interface SkillDelta {
  skill: string;
  label: string;
  mastery_before: number;
  mastery_after: number;
  delta: number;
  theta_sd_before: number;
  theta_sd_after: number;
  prior_correlation: number;
}

export interface PosteriorChange {
  direct: SkillDelta;
  spillover: SkillDelta[];
  all_skills: Array<{
    skill: string;
    mastery_before: number;
    mastery_after: number;
  }>;
}

export interface RespondResponse {
  correct: boolean;
  answer: number;
  explanation: string;
  l1_note: string;
  predicted_p_error: number;
  laplace_update: {
    prior_mean: number;
    prior_sd: number;
    posterior_mean: number;
    posterior_sd: number;
    tau2: number;
  };
  format_reward: {
    format: ExerciseFormat;
    reward: number;
    meaning: string;
  } | null;
  posterior_change: PosteriorChange;
  student: StudentSummary;
}

export interface BlindSpot {
  skill: string;
  label: string;
  class_excess_error_vs_typical: number;
  students_at_risk: number;
  who: string[];
  mean_mastery: number;
  l1_pattern: string | null;
  warmup: string;
}

export interface StudentBriefCard {
  student_id: string;
  name: string;
  l1: L1Code;
  kind: 'real' | 'new';
  confidence: string;
  events_absorbed: number;
  focus: {
    skill: string;
    label: string;
    mastery: number;
    p_below_typical: number;
    excess_error_vs_typical: number;
    evidence_source: EvidenceSource;
  };
  second_focus: {
    skill: string;
    label: string;
    mastery: number;
  };
  top_trap: ErrorTrap | null;
  tip_template: string;
  tip: string;
  prose_source: 'template' | 'lfm2.5-230m';
}

export interface TeacherBriefResponse {
  headline: string;
  class: {
    size: number;
    l1_mix: { es: number; pt: number };
    known_vs_new: {
      well_or_partially_known: number;
      cold_or_warming: number;
    };
  };
  blind_spots: BlindSpot[];
  cards: StudentBriefCard[];
  prose_source: 'template' | 'lfm2.5-230m' | 'mixed';
  llm: LlmStatus;
  method: string;
}

export interface TeacherFeedbackUpdate {
  student_id: string;
  name: string;
  type: 'teacher_observation';
  skill: string;
  observation: 'struggled' | 'mastered_in_speech';
  mastery_before: number;
  mastery_after: number;
  evidence_model: {
    pseudo_attempts: number;
    pseudo_errors: number;
    note: string;
  };
  posterior_change: PosteriorChange;
}

export interface TeacherFeedbackResponse {
  updates: TeacherFeedbackUpdate[];
}

// ------------------------------------------------------------------ Model Lab / Overview
export type ModelKey =
  | 'global_only'
  | 'individual_only'
  | 'hierarchical_independent'
  | 'hierarchical_correlated';

export interface BucketModelStats {
  auc: number;
  lift_top10: number;
  logloss: number;
  brier: number;
  ece: number;
  rows: number;
  attempts: number;
  error_rate: number;
  mean_pred: number;
}

export interface PairedBootstrapCI {
  logloss_reduction: number;
  logloss_reduction_ci95: [number, number];
  relative_reduction_pct: number;
  relative_reduction_pct_ci95: [number, number];
  p_value_one_sided: number;
}

export interface BucketEntry {
  global_only: BucketModelStats;
  individual_only: BucketModelStats;
  hierarchical_independent: BucketModelStats;
  hierarchical_correlated: BucketModelStats;
  logistic_pfa?: BucketModelStats; // external baseline (PFA-style logistic regression)
  _n_learners: number;
  _paired_bootstrap?: Record<string, PairedBootstrapCI>;
}

export interface SessionIndexPoint {
  session: number | string;
  rows: number;
  global_only: { logloss: number; auc: number };
  individual_only: { logloss: number; auc: number };
  hierarchical_independent: { logloss: number; auc: number };
  hierarchical_correlated: { logloss: number; auc: number };
}

export interface ReliabilityBin {
  pred: number;
  obs: number;
  attempts: number;
}

export interface FlywheelModelMetrics {
  cold_logloss: number;
  cold_logloss_sd: number;
  cold_auc: number;
  cold_auc_sd: number;
  all_logloss: number;
  all_logloss_sd: number;
  all_auc: number;
  all_auc_sd: number;
}

export interface FlywheelSummaryPoint {
  n_learners: number;
  n_seeds: number;
  global_only: FlywheelModelMetrics;
  individual_only: FlywheelModelMetrics;
  hierarchical_independent: FlywheelModelMetrics;
  hierarchical_correlated: FlywheelModelMetrics;
}

export interface PolicyResult {
  policy: 'random' | 'weakest_skill' | 'hierarchical_ts_zpd';
  sessions_to_50pct_mastered_median: number;
  sessions_to_80pct_mastered_median: number;
  sessions_to_80pct_mastered_mean_capped: number;
  frac_skills_mastered_curve: number[];
  mean_true_mastery_curve: number[];
  sessions_to_all_mastered_median: number;
  sessions_to_all_mastered_mean_capped: number;
  share_reaching_all_mastered: number;
  share_practice_on_already_mastered: number;
  mean_success_rate_during_practice: number;
  mean_true_mastery_after_20_sessions: number;
  frac_skills_mastered_after_20_sessions: number;
  paired_mean_sessions_saved_vs_random_all: number;
  paired_mean_sessions_saved_vs_random_80pct: number;
  paired_share_faster_than_random_80pct: number;
}

export interface PolicySimResponse {
  config: {
    n_learners: number;
    n_sessions: number;
    gain_shape: 'zpd' | 'flat';
    transfer: number;
    learn_rate: number;
    engine_knows_learning: boolean;
    mastery_threshold: number;
    seed: number;
  };
  policies: {
    random: PolicyResult;
    weakest_skill: PolicyResult;
    hierarchical_ts_zpd: PolicyResult;
  };
}

export interface FormatBanditSimResponse {
  config: {
    n_rounds: number;
    n_runs: number;
    pt_share: number;
    seed: number;
  };
  checkpoints: number[];
  policies: {
    uniform_random: {
      cumulative_regret: number[];
      final_cumulative_regret: number;
      mean_reward: number;
      last_1000_regret_per_round: number;
    };
    non_contextual_ts: {
      cumulative_regret: number[];
      final_cumulative_regret: number;
      mean_reward: number;
      last_1000_regret_per_round: number;
    };
    contextual_ts: {
      cumulative_regret: number[];
      final_cumulative_regret: number;
      mean_reward: number;
      last_1000_regret_per_round: number;
    };
  };
}

export interface LexemeItem {
  item: number;
  lexeme_id: string;
  surface: string;
  lemma: string;
  skill: string;
  beta: number;
}

export interface ModelOverviewResponse {
  skills: Array<{ key: string; label: string }>;
  mastery_target: number;
  priors: Record<
    L1Code,
    {
      theta_mean: number[];
      mastery: number[];
      learners_in_fit: number;
    }
  >;
  es_minus_pt_mastery: number[];
  prior_sd: number[];
  correlation: number[][];
  forgetting_slope: number[];
  practice_effect: number[];
  hyperparameters: {
    calib: number;
    tau2: number;
    kappa: number;
    corr_shrinkage: number;
    sigma_beta: number;
  };
  population_fit: {
    n_train_learners: number;
    n_train_events: number;
    n_train_attempts: number;
    em_iterations: number;
    fit_seconds: number;
  };
  items: {
    hardest: LexemeItem[];
    easiest: LexemeItem[];
  };
  benchmarks: {
    summary: {
      data: { events: number; learners: number; items: number; skills: number };
      split: { train: number; valid: number; test: number; method: string };
      leakage_checks: Record<string, string | number | boolean>;
      model: { skill_labels: Record<string, string>; em_iterations: number };
    };
    buckets: Record<string, BucketEntry>;
    by_session_index: SessionIndexPoint[];
    reliability: Record<ModelKey, ReliabilityBin[]>;
    temporal_forward: {
      train_events_before_cut: number;
      train_learners_before_cut: number;
      test_learners_arriving_after_cut: number;
      test_events: number;
      ablation: {
        buckets: Record<string, BucketEntry>;
      };
    };
    flywheel: FlywheelSummaryPoint[];
    policy_simulation: Record<string, PolicySimResponse>;
    format_bandit_simulation: FormatBanditSimResponse;
  };
}

export interface SimRequestPayload {
  gain_shape: 'zpd' | 'flat';
  transfer: number;
  n_learners: number;
  n_sessions: number;
  learn_rate?: number;
  engine_knows_learning: boolean;
  seed?: number;
}
