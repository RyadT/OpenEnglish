# Adaptive Learner Intelligence Engine (Open English PoC)

A statistical learner model for 24/7 drop-in live classes: it tracks each learner's recurring
errors across 18 ESL grammar skills, starts useful from the first interaction (cold start) by
borrowing strength from the learner's L1 cohort and from correlated skills, gets measurably
sharper as the platform grows, and drives adaptive practice and the teacher's 30-second pre-class
brief.

- **Phase 1:** statistical engine and a strict zero-leakage benchmark suite (`backend/engine/`,
  `scripts/run_benchmarks.py`).
- **Phase 2:** FastAPI backend (`backend/api/`).
- **Phase 3:** Interactive React + Vite + TypeScript prototype (`frontend/`): Student Adaptive
  Practice, Drop-In Teacher Brief with closed-loop feedback, and the Model Lab ("Smarter Over
  Time") analytics & live policy simulator.

## Prototype Preview

### 1. Adaptive Student Practice
Real held-out learners (or fresh `n=0` ES/PT cold-start students), Thompson/ZPD exercise selection (~72% target success), live Laplace posterior updates with cross-skill spillover, and 18-skill Bayesian shrinkage bars.

![Student Practice](docs/screenshots/student_practice.png)

### 2. Drop-In Teacher Brief (30-Second Pre-Class Cheat Sheet)
Mixed ES/PT drop-in room builder, shared blind spots ranked by excess error probability, 60-second warm-ups, and 1-click teacher observations ("Struggled" / "Mastered in speech") that feed directly back into each learner's posterior.

![Drop-In Teacher Brief](docs/screenshots/teacher_brief.png)

### 3. Model Lab ("Smarter Over Time")
Zero-leakage prequential learning curves on 8,037 held-out learners, 95% paired-bootstrap confidence intervals, the platform flywheel (25 → 28k learners), and an interactive policy simulator.

![Model Lab](docs/screenshots/model_lab.png)

## Data

`data/processed/hlr_en_latam.csv.gz`: Duolingo HLR traces (Settles & Meeder, ACL 2016), filtered
to English learners whose UI language is Spanish or Portuguese (Open English's core markets).
That is 4.59M practice events from 40,371 learners over 2,980 lexemes, mapped to 18 grammar
skills. On first load it is cached to typed Parquet (`backend/engine/data.py`).

The data itself is not committed (about 380 MB raw, licensed CC BY-NC 4.0). The tests, the API and
the UI run without it, from small files in `models/`: the fitted population model, the item table
and the raw events of the 36 held-out demo learners. To rebuild everything from scratch:

1. Download `settles.acl16.learning_traces.13m.csv.gz` from Harvard Dataverse
   (<https://doi.org/10.7910/DVN/N8XJME>) into `data/raw/`.
2. `uv run python scripts/build_hlr_slice.py` writes `data/processed/hlr_en_latam.csv.gz`.
3. `uv run python scripts/run_benchmarks.py` runs the full suite and rewrites `models/` and
   `results/`.

## Model (`backend/engine/`)

For learner *u* practising item *i* of skill *k* after a recall gap of Δt hours, with *n*
attempts and *e* errors:

```
theta_u ~ N(mu_L1(u), Sigma)                                   individual layer, K = 18 skills
logit P(error) = c + beta_i + lam_k log(1+Δt) - gamma_k log(1+N_uk) - theta_uk
e ~ Binomial(n, P(error))
```

| piece | role | estimated by |
|---|---|---|
| `mu_es`, `mu_pt` | L1 cohort prior per skill | EB: posterior means per L1, shrunk to the pooled mean |
| `Sigma` (18×18) | between-learner skill covariance → cross-skill transfer at cold start | EB/EM incl. posterior covariances, inverse-Wishart hyperprior, correlation shrinkage chosen on validation |
| `beta_i` | item (lexeme) difficulty (IRT) | penalised Newton, prior N(0, σβ²), σβ re-estimated (EB) |
| `lam_k` | forgetting slope (HLR-inspired) | penalised Newton, shrunk to the mean slope |
| `gamma_k` | practice effect (N_uk = attempts already made on skill k) | penalised projected Newton, constrained >= 0, *within-learner* (theta absorbs between-learner differences) |
| `c` | calibration intercept | prequential replay of the training pool only |
| `tau2` | session-level overdispersion | validation learners (grid 1–12; interior optimum 4.0) |
| `kappa` | between-session drift: `P += kappa log(1+gap_h) Sigma` | validation learners (selected 0: no gain on this 12-day window) |

- **Global flywheel** (`fit.py`): Laplace-EM over the whole learner pool. The E-step runs
  batched (U, K, K) Newton solves. The M-step for `beta` and `lam` follows the exact
  expected-likelihood gradient `Σ(e - n E_q[σ(η)])`. A plug-in `σ(η(m_u))` would fit
  difficulties to shrunk abilities and over-predict errors by about 10%.
- **Online update** (`learner.py`): each session's evidence on skill *k* is rank-1 in θ. A 1-D
  Laplace step finds the mode and curvature of θ_k. Gaussian conditioning then propagates the
  update to every other skill through `P`, which is the cross-skill spillover. It is O(K²) per
  skill-session, about 50 µs. With n = 0 the posterior is exactly the cohort prior. Predictions
  integrate θ uncertainty with 10-node Gauss–Hermite quadrature.
- **Selector** (`selector.py`): Thompson draw θ̃ ~ N(m, P), then for every candidate item a score
  of `zpd(success̃ ≈ 72.5%) × need(θ̃ below mastery)` plus the cross-skill information gain.
  Each recommendation returns its full rationale. A contextual Thompson bandit picks the
  remediation format, with one Bayesian logistic model per format and the same rank-1 Laplace
  update.

## Zero-leakage protocol (`scripts/run_benchmarks.py`)

- Learners are split by `md5(salt + user_id)`: 70% train (population fit), 10% validation
  (hyper-parameters), 20% test (reported). The script asserts the splits are disjoint.
- Test learners are scored **prequentially, session by session**: every row of a session is
  predicted with the pre-session state, then absorbed. Rows sharing a timestamp never inform each
  other (`tests/test_evaluate.py::test_no_lookahead...` flips future outcomes and checks no
  earlier prediction moves).
- Duolingo's `history_seen/history_correct` are **not** used. They predate the observed window
  and would leak "warm" information into what we call cold start.
- **"Cold start" means cold to the model, not new to English.** HLR traces are review sessions
  of words Duolingo had already taught: at their first observed row, the median learner had
  already seen that word 5 times, last about 4 days earlier. The model sees none of that history,
  so the cold rows measure what the cohort prior does with no data on the learner. How well it
  works for learners who are genuinely new is not tested here.
- Temporal-forward check: the population is fitted on train-learner events before day 6 and
  scored on test learners who first appear after day 6.
- Ablations: `global_only`, `individual_only` (a flat Beta(1,1) prior per learner-skill, no
  pooling: a lower bound, not a serious competitor), `hierarchical_independent` (diagonal Σ),
  `hierarchical_correlated` (full model). Paired Poisson-bootstrap CIs are taken over learners.
- External baseline (`backend/engine/baselines.py`): `logistic_pfa`, a Performance Factors
  Analysis-style logistic regression on item, L1 × skill, forgetting and the learner's past
  right/wrong counts (per skill and overall). It is fitted on train learners, its L2 strength is
  chosen on validation learners, and it is scored with the same session-by-session protocol.

## Reproduce

```bash
uv sync
uv run pytest                                   # 40 tests: engine, leakage, baseline, fit recovery, API (~9 s)
uv run python scripts/run_benchmarks.py         # full suite (~8 min); --quick for a 2-min smoke run
```

Outputs:
- `models/global_model.{npz,json}`: production population layer (train learners only), plus
  hardest/easiest items.
- `models/global_model_independent.*`: the no-transfer ablation.
- `models/demo_learners.json`: real test-split learners for the demo.
- `results/benchmarks/*.json`: ablation, temporal, flywheel, hyper-parameter search, simulations.
- `results/BENCHMARKS.md`: the report.

## Results (held-out test learners, full run 2026-12-03)

Full tables, with 95% paired-bootstrap CIs, are in `results/BENCHMARKS.md`. Metric format is
attempt-level log-loss / ROC-AUC.

| bucket (n = events absorbed + 1) | global_only | individual_only | hier. independent | logistic (PFA) | **hier. correlated** |
|---|---|---|---|---|---|
| first contact (n=1–5) | 0.3288 / 0.579 | 0.6882 / 0.500 | 0.3288 / 0.579 | 0.3302 / 0.576 | **0.3288 / 0.579** |
| cold, after first contact (absorbed 1–14) | 0.3058 / 0.577 | 0.4467 / 0.558 | 0.3039 / 0.600 | 0.3045 / 0.609 | **0.3030 / 0.608** |
| mid (16–50) | 0.3022 / 0.589 | 0.3826 / 0.570 | 0.2993 / 0.616 | 0.2997 / 0.621 | **0.2980 / 0.624** |
| warm (51+) | 0.2968 / 0.602 | 0.3221 / 0.594 | 0.2915 / 0.640 | 0.2914 / 0.641 | **0.2903 / 0.648** |
| all | 0.3027 / 0.595 | 0.3935 / 0.570 | 0.2988 / 0.625 | 0.2991 / 0.625 | **0.2978 / 0.632** |

- **Personalisation:** over all held-out rows the full model lowers log-loss by
  1.6% against the cohort prior alone (95% CI 1.4–1.9%) and raises AUC from
  0.595 to 0.632. The gain grows with history (0.9% early, 2.2% for warm learners).
  The riskiest 10% of attempts error at 1.91× the base rate (prior alone: 1.57×), and ECE is 0.003.
- **Against a standard baseline:** the full model beats a tuned PFA-style logistic regression on
  the learner's past right/wrong counts in every bucket, but narrowly: 0.43% lower log-loss
  overall (95% CI 0.33–0.54%), AUC 0.625 → 0.632, top-10% lift 1.81× → 1.91×. In early
  sessions both rank errors equally well (AUC 0.609 vs 0.608), and the advantage is
  calibration (ECE 0.013 vs 0.004). Without cross-skill transfer the hierarchical model only ties
  the baseline (0.2988 vs 0.2991), so transfer is what puts it ahead (+0.35%, CI
  0.29–0.41%).
- **Cold start:** at first contact every pooled model *is* the cohort prior, so it ties with
  `global_only` (0.329) by construction. The unpooled model (0.688) starts from a flat 50% guess when
  the real error rate is about 10%, so beating it is a low bar. "Cold" here means cold to the
  model; see the protocol section.
- **Temporal-forward:** with everything frozen at day 6 and scored on learners arriving later, the
  ordering is the same (all-rows AUC: prior 0.590, logistic 0.615, full model 0.621).
- **Flywheel:** cold-start AUC rises from 0.525 (25 training learners) through 0.542, 0.565 and 0.576
  to 0.588 (28k). Cold log-loss falls from 0.3348 to 0.3219.
- **For scale:** Settles & Meeder (2016, Table 2) report AUC 0.538 for HLR and 0.542 for Leitner on
  the full dataset. Their setup differs (all language pairs, a time-based split, session recall
  rate as the target, pre-window history counts included), so the numbers are not comparable;
  they show that AUCs in this range are normal when ~90% of answers are correct.
- **Simulation:** it shows the selection policy behaves as designed, not that it beats the
  alternatives. Under the default assumptions Thompson/ZPD reaches 80% of skills mastered in
  10.5 sessions, vs 16.5 for random and 21.0 for weakest-skill, but those assumptions favour
  it: learning gains peak at the success rate it targets, and the engine is given the true
  learning rate. With flat gains the advantage mostly disappears (5.0 vs 5.0 sessions; 49% of
  paired learners faster than random), and the policy still spends 65% of practice on skills that
  are already mastered. Only a live A/B test can show it helps real learners.
- **What the data says about learning:** within the 12-day window, learners barely improve
  (gamma ≈ 0.016 logit per log-attempt), and between-session drift did not help (kappa = 0 was
  selected). At ~90% success, binary outcomes carry little evidence about mastery. That is why
  the population prior, cross-skill transfer and teacher observations (Phase 2) matter.

## API (Phase 2)

```bash
uv run uvicorn backend.api.main:app --port 8000 --reload
```

| endpoint | what it does |
|---|---|
| `GET /api/model/overview` | L1 priors, ES−PT mastery gaps, correlation matrix, forgetting and practice slopes, hardest items, all benchmark, flywheel and simulation results |
| `GET /api/students`, `POST /api/students {l1}` | 36 real held-out learners (replayed from the test split, pseudonymous names), or a fresh cold-start ES/PT learner |
| `GET /api/students/{id}/state` | per skill: mastery with a 95% CI, P(mastered), prior vs posterior and data weight, evidence source (direct / borrowed via correlation / prior only), recall drop since last practice; plus error traps ranked by excess errors over what the model expected |
| `POST /api/students/{id}/next-exercise` | Thompson/ZPD skill choice, then a contextual-bandit format choice, over 54 curated exercises (difficulty linked to fitted HLR lexemes); full rationale |
| `POST /api/students/{id}/respond` | online Laplace update; before/after mastery, direct skill and cross-skill spillover; delayed format-bandit reward |
| `POST /api/teacher/brief {student_ids, use_llm}` | 30-second drop-in brief: shared blind spots ranked by the room's excess error over a typical learner, students at risk (P(below typical) > 0.6), warm-up, one-line cards |
| `POST /api/teacher/feedback {observations}` | 1-click "struggled" / "mastered in speech", fed back as tempered evidence (3 pseudo-attempts) |
| `GET/POST /api/simulate/bandit` | precomputed or live counterfactual policy comparison |

The optional LFM2.5-230M prose layer (`OE_LLM_URL`, default `http://127.0.0.1:8092`) only
rephrases the deterministic template. Its output is rejected, and the template served, when the
server is down, slow, empty or too long, or when the text introduces numbers that are not in the
facts.

## Interactive Prototype (Phase 3)

Run the FastAPI backend and Vite frontend in separate terminals (Vite proxies `/api` to
`http://127.0.0.1:8000`):

```bash
# Terminal 1 — FastAPI backend
uv run uvicorn backend.api.main:app --port 8000 --reload

# Terminal 2 — React + Vite frontend (http://localhost:5173)
cd frontend
npm install
npm run dev
```

To enable optional local LFM2.5-230M prose polishing on Apple Silicon, start `mlx_lm.server` in a
third terminal and click **Template Fallback** in the app header (or toggle it in the Drop-In
Teacher Brief):

```bash
# Terminal 3 (optional) — local LFM2.5-230M prose adapter
mlx_lm.server --model ./LFM2.5-230M-mlx-8bit --port 8092
```

The model weights are not in the repo: point `--model` at your own MLX conversion of LFM2.5-230M.
Without it the app serves the deterministic templates, and nothing else depends on it.

To create a production build of the frontend:

```bash
cd frontend && npm run build
```

Three views are available in the UI:
1. **Student Practice:** test real held-out HLR learners or create $n=0$ cold-start ES/PT learners,
   answer Thompson/ZPD-selected exercises, inspect live Laplace posterior updates + cross-skill
   spillover, format bandit probabilities, 18-skill Bayesian shrinkage bars, and recurring error traps.
2. **Drop-In Teacher Brief:** assemble a mixed ES/PT drop-in class (2–8 students, including cold-start
   drop-ins), view the 30-second pre-class cheat sheet and top 3 shared blind spots, optionally
   polish tips with local LFM2.5-230M, and click **Struggled** / **Mastered in speech** to feed
   teacher observations back into the learners' posteriors live.
3. **Model Lab:** inspect zero-leakage learning curves and paired-bootstrap ablations, the platform
   flywheel (25 → 28,262 learners), ES vs PT cohort priors, the interactive 18×18 correlation
   heatmap, calibration reliability curve, hardest/easiest HLR lexemes, format bandit regret, and
   an interactive counterfactual policy simulator.
