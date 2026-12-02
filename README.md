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
- Temporal-forward check: the population is fitted on train-learner events before day 6 and
  scored on test learners who first appear after day 6.
- Ablations: `global_only`, `individual_only` (Beta(1,1) per learner-skill, no pooling),
  `hierarchical_independent` (diagonal Σ), `hierarchical_correlated` (full model).
  Paired Poisson-bootstrap CIs are taken over learners.

## Reproduce

```bash
uv sync
uv run pytest                                   # 37 tests: engine, leakage, fit recovery, API (~6 s)
uv run python scripts/run_benchmarks.py         # full suite (~8 min); --quick for a 2-min smoke run
```

Outputs:
- `models/global_model.{npz,json}`: production population layer (train learners only), plus
  hardest/easiest items.
- `models/global_model_independent.*`: the no-transfer ablation.
- `models/demo_learners.json`: real test-split learners for the demo.
- `results/benchmarks/*.json`: ablation, temporal, flywheel, hyper-parameter search, simulations.
- `results/BENCHMARKS.md`: the report.

## Results (held-out test learners, full run 2026-12-01)

Full tables, with 95% paired-bootstrap CIs, are in `results/BENCHMARKS.md`. Metric format is
attempt-level log-loss / ROC-AUC.

| bucket (n = events absorbed + 1) | global_only | individual_only | hier. independent | **hier. correlated** |
|---|---|---|---|---|
| first contact (n=1–5) | 0.3288 / 0.579 | 0.6882 / 0.500 | 0.3288 / 0.579 | **0.3288 / 0.579** |
| cold, after first contact (absorbed 1–14) | 0.3058 / 0.577 | 0.4467 / 0.558 | 0.3039 / 0.600 | **0.3030 / 0.608** |
| mid (16–50) | 0.3022 / 0.589 | 0.3826 / 0.570 | 0.2993 / 0.616 | **0.2980 / 0.624** |
| warm (51+) | 0.2968 / 0.601 | 0.3221 / 0.594 | 0.2915 / 0.640 | **0.2903 / 0.648** |
| all | 0.3027 / 0.595 | 0.3935 / 0.570 | 0.2988 / 0.625 | **0.2978 / 0.632** |

- **Cold start:** at first contact the cohort prior halves log-loss compared with no pooling
  (0.329 vs 0.688). From the second session on, the full model beats the prior by 0.9–2.2%.
  Cross-skill transfer adds a further +0.27–0.43% over the diagonal model; every CI excludes 0.
- **Risk ranking:** the riskiest 10% of attempts error at 1.91× the base rate (prior alone: 1.57×).
  ECE is 0.003.
- **Temporal-forward:** with the model frozen at day 6 and scored on learners arriving later, the
  ordering is the same (all-rows AUC 0.590 → 0.621).
- **Flywheel:** cold-start AUC rises from 0.52 (25 training learners) through 0.54, 0.57 and 0.58
  to 0.59 (28k). Cold log-loss falls from 0.3346 to 0.3219.
- **Simulation:** under the default assumptions (ZPD-shaped gains, transfer 0.3), Thompson/ZPD
  reaches 80% of skills mastered in 11 sessions, vs 17 for random and 21 for weakest-skill. It is
  faster than random for 97% of paired learners. Gains shrink, but stay positive, when the learning
  assumptions are removed (see the report).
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
