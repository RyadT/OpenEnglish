# Benchmark report: Adaptive Learner Intelligence Engine

Data: Duolingo HLR traces, English learners with Spanish/Portuguese L1 (4,590,639 events, 40,371 learners).
Split by learner: 28,262 train / 4,072 validation / 8,037 test. Test learners never touch the population fit, tuning or calibration; every row is scored with pre-session state only.

## 1. Ablation on held-out test learners (prequential)

Attempt-level log-loss (lower is better) / ROC-AUC. n = position in the learner's stream as seen by the model. `logistic (PFA)` is an external baseline: a logistic regression on item, L1 x skill, forgetting and the learner's past right/wrong counts per skill and overall (Performance Factors Analysis style, backend/engine/baselines.py), fitted on training learners with its L2 strength chosen on validation learners and scored with the same session-by-session protocol.

| bucket | rows | global_only | individual_only | hier. independent | logistic (PFA) | **hier. correlated** | corr vs global (95% CI) |
|---|---|---|---|---|---|---|---|
| first_session_only | 102,677 | 0.3280 / 0.579 | 0.6931 / 0.500 | 0.3280 / 0.579 | 0.3293 / 0.578 | **0.3280 / 0.579** | +0.00% [-0.00, +0.01] |
| cold_n1_5 | 109,320 | 0.3288 / 0.579 | 0.6882 / 0.500 | 0.3288 / 0.579 | 0.3302 / 0.576 | **0.3288 / 0.579** | -0.00% [-0.02, +0.02] |
| cold_n6_15 | 46,291 | 0.3022 / 0.577 | 0.4333 / 0.559 | 0.3002 / 0.601 | 0.3005 / 0.610 | **0.2992 / 0.610** | +0.99% [+0.77, +1.23] |
| cold_after_first_contact | 52,934 | 0.3058 / 0.577 | 0.4467 / 0.558 | 0.3039 / 0.600 | 0.3045 / 0.609 | **0.3030 / 0.608** | +0.89% [+0.69, +1.12] |
| mid_n16_50 | 129,877 | 0.3022 / 0.589 | 0.3826 / 0.570 | 0.2993 / 0.616 | 0.2997 / 0.621 | **0.2980 / 0.624** | +1.38% [+1.11, +1.67] |
| warm_n51_plus | 634,503 | 0.2968 / 0.602 | 0.3221 / 0.594 | 0.2915 / 0.640 | 0.2914 / 0.641 | **0.2903 / 0.648** | +2.20% [+1.87, +2.59] |
| all | 919,991 | 0.3027 / 0.595 | 0.3935 / 0.570 | 0.2988 / 0.625 | 0.2991 / 0.625 | **0.2978 / 0.632** | +1.63% [+1.41, +1.88] |

Why n=1-5 shows identical pooled models: the model scores a whole session with pre-session state and first sessions average ~8 rows, so almost every row in that bucket is a first-session row where every pooled model *is* the L1 cohort prior and ties with global_only by construction. individual_only uses a flat Beta(1,1) prior, i.e. it starts from a 50% error guess when the real rate is about 10%: it is a no-pooling lower bound, not a serious competitor. `cold_after_first_contact` (1 <= absorbed events <= 14) isolates the rows where personalisation can act.

"Cold" means cold to the model, not new to English: HLR traces are review sessions of words Duolingo had already taught, so these learners have history the model never sees (pre-window counts are deliberately not used). How the cohort prior works for genuinely new learners is not tested here.

Error lift in the top-10% riskiest attempts (all test rows): global_only 1.57x, individual_only 1.22x, hierarchical_independent 1.84x, logistic_pfa 1.81x, hierarchical_correlated 1.91x


Cross-skill transfer (correlated vs independent), paired bootstrap over learners:

| bucket | log-loss reduction | 95% CI | AUC indep -> corr |
|---|---|---|---|
| cold_n1_5 | -0.00% | [-0.02, +0.01] | 0.5786 -> 0.5787 |
| cold_n6_15 | +0.31% | [+0.20, +0.43] | 0.6009 -> 0.6102 |
| cold_after_first_contact | +0.27% | [+0.16, +0.38] | 0.5995 -> 0.6081 |
| mid_n16_50 | +0.42% | [+0.29, +0.56] | 0.6162 -> 0.6240 |
| warm_n51_plus | +0.43% | [+0.35, +0.51] | 0.6395 -> 0.6475 |
| all | +0.35% | [+0.29, +0.41] | 0.6253 -> 0.6323 |

Calibration (ECE, adaptive bins) on all test rows: global_only 0.0044, individual_only 0.1202, hierarchical_independent 0.0021, logistic_pfa 0.0042, hierarchical_correlated 0.0030

Hierarchical correlated vs the logistic (PFA) baseline, paired bootstrap over learners:

| bucket | log-loss reduction | 95% CI | AUC logistic -> corr | top-10% lift logistic -> corr |
|---|---|---|---|---|
| cold_n1_5 | +0.41% | [+0.30, +0.52] | 0.5757 -> 0.5787 | 1.45x -> 1.48x |
| cold_after_first_contact | +0.48% | [+0.27, +0.70] | 0.6088 -> 0.6081 | 1.67x -> 1.66x |
| mid_n16_50 | +0.55% | [+0.40, +0.71] | 0.6207 -> 0.6240 | 1.79x -> 1.84x |
| warm_n51_plus | +0.40% | [+0.25, +0.57] | 0.6405 -> 0.6475 | 1.94x -> 2.07x |
| all | +0.43% | [+0.33, +0.54] | 0.6246 -> 0.6323 | 1.81x -> 1.91x |

For scale: Settles & Meeder (2016, Table 2) report AUC 0.538 for HLR and 0.542 for Leitner on the full HLR dataset. Their setup differs (all language pairs, a time-based 90/10 split, session recall rate as the target, and the pre-window history counts left out here), so the numbers are not directly comparable; they mainly show that AUCs in this range are normal for this data, where about 90% of answers are correct.

## 2. Temporal-forward robustness (model frozen at day 6, learners arriving afterwards)

| bucket | rows | global_only | individual_only | hier. independent | logistic (PFA) | **hier. correlated** |
|---|---|---|---|---|---|---|
| cold_n1_5 | 36,270 | 0.3309 / 0.574 | 0.6894 / 0.501 | 0.3308 / 0.574 | 0.3316 / 0.571 | 0.3309 / 0.573 |
| cold_after_first_contact | 17,034 | 0.3035 / 0.582 | 0.4416 / 0.569 | 0.3017 / 0.604 | 0.3019 / 0.610 | 0.3009 / 0.611 |
| mid_n16_50 | 33,858 | 0.3055 / 0.583 | 0.3793 / 0.572 | 0.3028 / 0.610 | 0.3035 / 0.612 | 0.3017 / 0.616 |
| warm_n51_plus | 83,196 | 0.2870 / 0.603 | 0.3143 / 0.600 | 0.2819 / 0.640 | 0.2812 / 0.645 | 0.2804 / 0.649 |
| all | 168,513 | 0.3040 / 0.590 | 0.4405 / 0.565 | 0.3011 / 0.615 | 0.3011 / 0.615 | 0.3002 / 0.621 |

## 3. Platform flywheel: cold-start (n <= 10) on a fixed test cohort as the training pool grows

| training learners | global_only | hier. independent | **hier. correlated** | corr AUC |
|---|---|---|---|---|
| 25 (5 seeds) | 0.3369 | 0.3348 | **0.3348** ± 0.0039 | 0.5250 |
| 100 (5 seeds) | 0.3296 | 0.3279 | **0.3282** ± 0.0015 | 0.5421 |
| 500 (3 seeds) | 0.3260 | 0.3248 | **0.3246** ± 0.0004 | 0.5653 |
| 2,000 (2 seeds) | 0.3256 | 0.3234 | **0.3232** ± <0.0001 | 0.5762 |
| 10,000 (1 seed) | 0.3230 | 0.3224 | **0.3222** | 0.5852 |
| 28,262 (1 seed) | 0.3226 | 0.3221 | **0.3219** | 0.5877 |
| (individual_only, no pooling) | 0.6275 | | | |

± is the standard deviation across seeds (random draws of the training pool); single-seed rows have none.

## 4. Counterfactual policy simulation (real-data-calibrated)

Learners drawn from the fitted N(mu_L1, Sigma); real item difficulties, forgetting slopes and calibration. Learning dynamics are an explicit assumption (see backend/engine/simulate.py).

| scenario | policy | sessions to 50% skills mastered | to 80% | all mastered (median, cap=61) | reached all | skills mastered @ session 20 | practice on already-mastered (before finishing) | paired: faster than random (80%) |
|---|---|---|---|---|---|---|---|---|
| default (ZPD gains, transfer 0.3) | random | 8.0 | 16.5 | 40.0 | 78% | 85% | 72% | 0% |
| default (ZPD gains, transfer 0.3) | weakest_skill | 11.0 | 21.0 | 44.5 | 73% | 71% | 60% | 15% |
| default (ZPD gains, transfer 0.3) | hierarchical_ts_zpd | 6.0 | 10.5 | 21.0 | 97% | 95% | 65% | 97% |
| ZPD gains, no transfer | random | 61.0 | 61.0 | 61.0 | 0% | 19% | 21% | 0% |
| ZPD gains, no transfer | weakest_skill | 61.0 | 61.0 | 61.0 | 0% | 14% | 15% | 1% |
| ZPD gains, no transfer | hierarchical_ts_zpd | 61.0 | 61.0 | 61.0 | 3% | 24% | 23% | 15% |
| flat gains, transfer 0.3 | random | 3.0 | 5.0 | 9.5 | 100% | 100% | 65% | 0% |
| flat gains, transfer 0.3 | weakest_skill | 4.0 | 6.0 | 10.5 | 100% | 99% | 60% | 16% |
| flat gains, transfer 0.3 | hierarchical_ts_zpd | 3.0 | 5.0 | 8.0 | 100% | 100% | 58% | 49% |
| flat gains, no transfer | random | 19.0 | 49.5 | 61.0 | 20% | 51% | 54% | 0% |
| flat gains, no transfer | weakest_skill | 27.5 | 57.5 | 61.0 | 23% | 42% | 48% | 17% |
| flat gains, no transfer | hierarchical_ts_zpd | 20.0 | 44.0 | 61.0 | 30% | 50% | 45% | 46% |
| default, engine unaware of learning | random | 8.0 | 16.5 | 40.0 | 78% | 85% | 72% | 0% |
| default, engine unaware of learning | weakest_skill | 11.0 | 21.0 | 44.5 | 73% | 71% | 60% | 15% |
| default, engine unaware of learning | hierarchical_ts_zpd | 6.0 | 12.0 | 25.5 | 97% | 92% | 65% | 84% |

How to read this: the simulation shows the policy behaves as designed, not that it beats the alternatives. The default scenario (10.5 sessions to master 80% of skills vs 16.5 for random) assumes learning gains peak at the same ~72.5% success rate the policy targets, and gives the engine the true learning rate. With flat gains the advantage mostly disappears: 5.0 vs 5.0 sessions to 80% mastered (8.0 vs 9.5 to master every skill), and 49% of paired learners finish faster than random. Under the default assumptions the policy still spends 65% of practice on skills that are already mastered (random 72%, weakest-skill 60%). Without cross-skill transfer, no policy's median learner reaches 80% mastered within 60 sessions, so those rows say little. Only a live A/B test can show whether the policy helps real learners.

Remediation-format bandit (synthetic format effects; real L1/skill/mastery context mix):

| policy | mean reward (no recurrence) | cumulative regret | regret/round, last 1000 |
|---|---|---|---|
| uniform_random | 0.621 | 435.6 | 0.1094 |
| non_contextual_ts | 0.683 | 174.9 | 0.0392 |
| contextual_ts | 0.711 | 67.2 | 0.0078 |

## 5. Selected hyper-parameters (validation learners only)

- full Sigma: correlation shrinkage alpha=0.3, session overdispersion tau2=4.0, drift kappa=0.0
- diagonal Sigma: tau2=2.0, kappa=0.01
- tau2 grid 1-12 and correlation-shrinkage grid 0-0.5; selected values are interior unless noted in hyperparameter_search.json
- global_only has its own calibration intercept (fitted on the training pool), since it carries no practice term
