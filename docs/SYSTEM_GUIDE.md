# Adaptive Learner Intelligence Engine — Top-to-Bottom Guide

> **Who this document is for:** Anyone who wants to understand the entire Open English Adaptive Learner Intelligence Engine from raw data to live classroom recommendations. Every section pairs **plain-English intuition** (readable without a statistics background) with the **exact mathematics** and links directly to the source files that implement it.

---

## Table of Contents

1. [The Big Picture](#1-the-big-picture)
2. [The Data](#2-the-data)
3. [The Core Statistical Model](#3-the-core-statistical-model)
4. [Offline Training: Learning from 28,000+ Students (Laplace-EM)](#4-offline-training-learning-from-28000-students-laplace-em)
5. [Online Updates: Updating One Student in 50 Microseconds](#5-online-updates-updating-one-student-in-50-microseconds)
6. [Adaptive Question & Format Selection](#6-adaptive-question--format-selection)
7. [Product Layer: Drop-In Teacher Brief, Feedback Loop & Guarded LLM](#7-product-layer-drop-in-teacher-brief-feedback-loop--guarded-llm)
8. [Zero-Leakage Evaluation, Benchmarks & Honest Limitations](#8-zero-leakage-evaluation-benchmarks--honest-limitations)
9. [Plain-English Glossary & Codebase Map](#9-plain-english-glossary--codebase-map)

---

## 1. The Big Picture

### The Problem We Are Solving
On an ESL platform like **Open English** (which serves Spanish and Portuguese speakers across Latin America and offers 24/7 drop-in live group classes), two hard problems show up immediately:

1. **Cold Start:** When a brand-new student logs in — or drops into a live class with a teacher they have never met — we have almost no history on them. Starting from a blank slate ("assume 50/50 on everything") wastes precious practice and class time.
2. **Noisy, Sparse Evidence:** Even active learners only practice a few grammar topics at a time, and they get roughly 90% of exercises right. A single right or wrong click carries very little signal on its own.

### How the System Solves It
The engine splits intelligence into **two cooperating layers**:

- **A Population Layer (learned offline across tens of thousands of learners):** Learns what typical Spanish vs. Portuguese speakers struggle with, how hard each individual English word/question is, how fast memories fade over time, and a map of which grammar skills tend to rise and fall together.
- **An Individual Layer (updated live in real time for each student):** Starts a new student at their language group's starting profile, then smoothly bends that profile toward the student's own answers — and even lets a single answer on one skill inform correlated skills we haven't tested yet.

```mermaid
flowchart TD
    Data["Duolingo HLR Data (4.59M events, 40k ES/PT learners)"] --> Offline["Offline Fit: Laplace-EM (fit.py)"]
    Offline --> Pop["Population Layer: L1 Priors (mu), Skill Map (Sigma), Item Difficulty (beta), Forgetting (lambda)"]

    Pop --> Cold["New Student Cold Start: N(mu_L1, Sigma)"]
    Cold --> State["Per-Student Posterior State: N(m, P) (learner.py)"]

    State --> Sel["Adaptive Selector: Thompson + 72.5% ZPD + Info Gain (selector.py)"]
    Sel --> Bandit["Contextual Format Bandit: error_spot / fill_blank / mini_dialogue"]
    Bandit --> Practice["Student Answers Curated Exercise (54-item bank)"]
    Practice --> Update["Online Rank-1 Laplace Update + Cross-Skill Spillover (~50 us)"]
    Update --> State

    State --> Brief["30-Second Drop-In Teacher Brief (2-8 students) (brief.py)"]
    Brief --> LLM["Optional Guarded Local LLM (LFM2.5-230M) Prose Polisher (llm.py)"]
    Brief --> Feedback["Teacher 1-Click Feedback: Struggled / Mastered in Speech"]
    Feedback --> Update
```

---

## 2. The Data

### 2.1 Training Dataset (Duolingo HLR Traces)
We build and validate the model on real longitudinal language-learning data from the **Duolingo Half-Life Regression (HLR)** dataset (Settles & Meeder, ACL 2016), processed by [build_hlr_slice.py](../scripts/build_hlr_slice.py) and loaded in [data.py](../backend/engine/data.py).

We filter the raw 12.85M-row dataset down to Open English's exact core demographic: **people learning English whose interface language (L1) is Spanish or Portuguese**.

| Property | Value |
|---|---|
| Raw dataset span | 11.91 days (`2013-02-28` to `2013-03-12`) |
| Filtered LATAM slice | **4,590,639** practice events (35.7% of raw data) |
| Unique learners | **40,371** (`31,734` Spanish L1 / 78.6%; `8,637` Portuguese L1 / 21.4%) |
| Unique English lexemes (items) | **2,980** word/morphological forms |
| Overall attempt error rate | **9.61%** (Spanish L1), **9.27%** (Portuguese L1) — ~90.5% accuracy |
| Median learner activity | 3 sessions, 35 rows, 7 distinct skills (`28,448` learners have 2+ sessions) |

#### What Each Row Contains (and What We Deliberately Throw Away)
One row represents a learner practicing one specific English lexeme during a single session:
- `user_id` & `l1`: Who the learner is and whether their native language is Spanish (`es`) or Portuguese (`pt`).
- `timestamp`: Exact time of the session (all rows sharing a `(user_id, timestamp)` happened simultaneously in the same session).
- `lexeme_id` & `lexeme_string`: The English word and its grammatical form (e.g., `went/go<vblex><past>`).
- `delta`: Seconds since this learner last practiced this word (converted to hours $\Delta t$).
- `session_seen` ($n$) and `session_correct` ($c$): How many times the word appeared in that session and how many were answered correctly. Errors are $e = n - c$.

> **Three critical data facts:**
> 1. **No difficulty labels exist in the data.** Duolingo does *not* provide question difficulty scores — our model learns every item's difficulty purely from student pass/fail behavior.
> 2. **We intentionally ignore Duolingo's `history_seen` and `history_correct` columns.** Those columns summarize activity from *before* the 12-day observation window. Using them would cheat on cold-start evaluation by leaking "warm" past performance into a supposedly brand-new student.
> 3. **"Cold start" means cold to the model, not new to English.** HLR traces are review sessions of words Duolingo had already taught: at their first observed row, the median learner had already seen that word 5 times, last about 4 days earlier. Our cold rows therefore measure what the cohort prior does with no data on the learner. How well it works for learners who are genuinely new is not tested.

### 2.2 Mapping 2,980 Words into 18 ESL Grammar Skills
Every lexeme in Duolingo carries an Apertium linguistic tag (e.g., `<pr>` for preposition, `<vblex><past>` for past-tense verb). [build_hlr_slice.py](../scripts/build_hlr_slice.py#L25-L97) deterministically maps all 2,980 lexemes into **$K = 18$ ESL grammar skills** ([skills.py](../backend/engine/skills.py)), which also group into 4 broader families used by the format bandit:

| Skill Family | Skills ($K = 18$ total) |
|---|---|
| **Function words** | `articles`, `conjunctions`, `prepositions`, `determiners_quantifiers` |
| **Pronouns & determiners** | `subject_pronouns`, `object_pronouns`, `possessive_determiners`, `question_relative_words` |
| **Verbs** | `be_verb`, `auxiliaries_modals`, `present_verbs`, `third_person_verbs`, `past_tense_verbs`, `verb_infinitives_gerunds` |
| **Vocabulary & nouns** | `core_nouns`, `plural_nouns`, `modifiers_adj_adv`, `other_vocab` |

### 2.3 Curated Practice Bank (Live Prototype)
For the interactive student experience, [exercise_bank.py](../backend/api/exercise_bank.py) provides **54 curated Open English exercises** (18 skills × 3 remediation formats: `error_spot`, `fill_blank`, `mini_dialogue`), each targeting a classic Spanish/Portuguese-to-English interference error (for instance, *"I have 25 years"* or *"It depends of the weather"*).

Each exercise names its target English word (e.g., `am`, `on`, `went`). At startup, `link_bank()` matches that `(skill, target_word)` to the corresponding lexeme(s) in our fitted HLR model so the exercise inherits a **data-estimated difficulty** $\beta_i$ (defaulting to $\beta = 0$, the skill mean, if the word isn't in the HLR vocabulary).

---

## 3. The Core Statistical Model

### 3.1 Intuition First: How Do You Predict Whether a Student Will Miss a Question?
Imagine trying to predict the chance that a student misses a specific English exercise right now. Intuitively, five forces push that chance up or down:

1. **The student's own skill** — stronger grammar ability pushes errors *down*.
2. **The question's intrinsic difficulty** — a tricky idiom or irregular form pushes errors *up*; an easy Spanish/Portuguese cognate like *international* or *vehicle* pushes errors *down*.
3. **Time since last practice (forgetting)** — the longer it has been since the student saw this item, the rustier they are, pushing errors *up*.
4. **Amount of prior practice** — having already practiced this skill repeatedly gradually pushes errors *down*.
5. **Global baseline calibration** — a small overall offset that aligns the model's average predicted error rate with reality.

To combine these five forces cleanly into a probability between 0% and 100%, we add them together on an unconstrained number line called the **log-odds (logit)** scale, and then pass that sum through the **sigmoid** S-curve:

$$\sigma(x) = \frac{1}{1 + e^{-x}}$$

- When the log-odds sum is very negative (e.g., $-3$), $\sigma(-3) \approx 4.7\%$ error chance (very easy).
- When the sum is $0$, $\sigma(0) = 50\%$ error chance (coin flip).
- When the sum is positive (e.g., $+2$), $\sigma(+2) \approx 88\%$ error chance (very hard).

### 3.2 The Exact Hierarchical Generative Model
Implemented in [model.py](../backend/engine/model.py).

**Layer 1 — Population prior over a student's 18 latent skills:**

$$\boldsymbol{\theta}_u \sim \mathcal{N}\!\left(\boldsymbol{\mu}_{\text{L1}(u)},\, \boldsymbol{\Sigma}\right), \qquad \boldsymbol{\theta}_u \in \mathbb{R}^{18}$$

**Layer 2 — Outcome likelihood for learner $u$ practicing item $i$ (of skill $k = \text{skill}(i)$) after $\Delta t$ hours, with $N_{uk}$ prior attempts on skill $k$:**

$$\eta_{u,i} = \underbrace{c}_{\text{calibration}} + \underbrace{\beta_i}_{\text{item difficulty}} + \underbrace{\lambda_k \log(1 + \Delta t)}_{\text{forgetting}} - \underbrace{\gamma_k \log(1 + N_{uk})}_{\text{practice gain}} - \underbrace{\theta_{u,k}}_{\text{learner ability}}$$

$$p_{u,i} = P(\text{error}) = \sigma(\eta_{u,i}), \qquad e \sim \text{Binomial}(n, p_{u,i})$$

We often group the "known" item/time/practice terms into a single **offset** $a_{u,i}$:

$$a_{u,i} = c + \beta_i + \lambda_k \log(1 + \Delta t) - \gamma_k \log(1 + N_{uk}), \qquad \eta_{u,i} = a_{u,i} - \theta_{u,k}$$

### 3.3 What Each Parameter Means (With Real Fitted Values)

| Symbol | Name | Plain-English Meaning | What Our Fitted Model Found |
|---|---|---|---|
| $\theta_{u,k}$ | Learner ability | Student $u$'s hidden skill level on skill $k$ (higher = better). | Varies across learners; starts at cohort prior and updates per session. |
| $\boldsymbol{\mu}_{\text{es}}, \boldsymbol{\mu}_{\text{pt}}$ | L1 cohort priors | Average starting skill profile for Spanish vs. Portuguese speakers. | Real linguistic gaps emerge: ES starts **5.4 pp lower** on `auxiliaries_modals` (75.7% vs. 81.1%) and 2.7 pp lower on `object_pronouns`, while PT starts 1.9 pp lower on `possessive_determiners`. |
| $\boldsymbol{\Sigma}$ | Skill covariance ($18 \times 18$) | How spread out abilities are and which skills move together across learners. | Strong natural clusters: `be_verb` ↔ `subject_pronouns` ($r = 0.63$), `articles` ↔ `core_nouns` ($r = 0.63$), vs. weak links like `past_tense_verbs` ↔ `determiners_quantifiers` ($r = 0.13$). |
| $\beta_i$ | Item difficulty (IRT) | How hard lexeme $i$ is relative to the average word in its skill (higher = harder). | Hardest: `down` (preposition, $+1.09$), `themselves` ($+0.87$). Easiest: Spanish/Portuguese cognates like `vehicle` ($-2.18$), `universe` ($-2.18$), `international` ($-2.13$). |
| $\lambda_k$ | Forgetting slope | How fast skill $k$ decays as hours $\Delta t$ pass (log curve = fast initial drop, then slower fade). | Mean $\bar{\lambda} \approx 0.042$ logit per unit $\log(1+\Delta t)$. |
| $\gamma_k$ | Practice gain | Within-learner improvement per $\log(1 + N_{uk})$ prior attempts on skill $k$ (constrained $\gamma_k \ge 0$). | Mean $\bar{\gamma} \approx 0.018$ — learners improve very slowly over a 12-day window. |
| $c$ | Calibration intercept | Small population offset ensuring predicted error rates match observed reality. | $c = -0.1136$ (fitted on training pool only). |
| $\tau^2$ | Session overdispersion | Dampens bursty within-session errors so one bad/distracted session doesn't overreact. | Tuned on validation: $\tau^2 = 4.0$. |
| $\kappa$ | Between-session drift | Re-inflates uncertainty $\mathbf{P}$ over long absences. | Tuned on validation: $\kappa = 0.0$ (no extra gain on a 12-day span). |

### 3.4 Defining "Mastery" & Accounting for Uncertainty (Gauss–Hermite Quadrature)
**Intuition:** Saying "a student's latent ability is $\theta = 1.4$" means nothing to a teacher or student. So we translate $\theta$ into a human-friendly **Mastery score** between 0% and 100%: *"What is the chance this student answers an average question ($\beta = 0$) on skill $k$ correctly, one full day ($\Delta t = 24$ h) after practicing it?"*

There is one subtle catch. We don't know a student's *exact* $\theta_{u,k}$ — we have a bell curve of plausible values $\mathcal{N}(m_{u,k}, P_{kk})$. Because the sigmoid curve is curved rather than a straight line, plugging in just the center $m_{u,k}$ is slightly optimistic when error rates are small (5–10%). Instead, we average the sigmoid across the whole bell curve of uncertainty!

**Math ([model.py](../backend/engine/model.py#L43-L57), `#L127-L132`):**
Let a student's effective mean (including accumulated practice) be $m^{\text{eff}}_{u,k} = m_{u,k} + \gamma_k \log(1 + N_{uk})$, and let $\bar{\eta} = c + \lambda_k \log(1 + 24) - m^{\text{eff}}_{u,k}$ with variance $v = P_{kk}$. We compute the exact expected error rate using **10-node Gauss–Hermite quadrature** (10 weighted sample points $(x_q, w_q)$ across the standard normal bell curve):

$$\mathbb{E}_{\eta \sim \mathcal{N}(\bar{\eta}, v)}\!\left[\sigma(\eta)\right] \approx \sum_{q=1}^{10} w_q \, \sigma\!\left(\bar{\eta} + \sqrt{v}\, x_q\right)$$

$$\text{Mastery}_{u,k} = 1 - \mathbb{E}\!\left[\sigma(\eta)\right]$$

*(Why 10-node quadrature instead of the common probit shortcut? In the 5–10% error tail where Duolingo lives, the probit approximation over-predicts errors by 2–5%, hurting calibration. Ten weighted evaluations take microseconds and make calibration nearly exact: $\text{ECE} = 0.003$.)*

---

## 4. Offline Training: Learning from 28,000+ Students (Laplace-EM)

### 4.1 Intuition: Solving the Chicken-and-Egg Problem
Remember that **neither student abilities nor question difficulties are given to us**. If a student misses a word, was the student weak or was the word hard?

We solve this using **Laplace Expectation–Maximization (Laplace-EM)** in [fit.py](../backend/engine/fit.py) on the 70% training split (28,262 learners). Picture an alternating two-step dance repeated up to 25 times until nothing changes:

1. **Step A (Update the World — M-step):** Pretend our current estimates of every student's 18 skills are right. Now ask:
   - Which words did *even strong students* keep missing? Push those words' difficulties $\beta_i$ **up**.
   - How much did longer gaps $\Delta t$ hurt accuracy? Update forgetting slopes $\lambda_k$.
   - How much did repeated practice help *within* the same student? Update practice slopes $\gamma_k$.
2. **Step B (Update Every Student — E-step):** Now pretend those word difficulties and slopes are right, and re-estimate every single training student's 18-skill bell curve $\mathcal{N}(\mathbf{m}_u, \mathbf{V}_u)$.
3. **Step C (Update the Group Priors & Skill Map):** Average the students by native language to update $\boldsymbol{\mu}_{\text{es}}$ and $\boldsymbol{\mu}_{\text{pt}}$, and measure how students' deviations across skills move together to update the $18 \times 18$ skill covariance matrix $\boldsymbol{\Sigma}$.

Repeat Steps A → B → C until convergence!

### 4.2 The Exact EM Equations

#### E-Step: Per-Learner Laplace Posterior $\mathcal{N}(\mathbf{m}_u, \mathbf{V}_u)$
Holding population parameters $(\boldsymbol{\mu}, \boldsymbol{\Sigma}, \boldsymbol{\beta}, \boldsymbol{\lambda}, \boldsymbol{\gamma})$ fixed, each training learner $u$ is conditionally independent. We find the mode $\mathbf{m}_u$ of learner $u$'s log-posterior:

$$\log p(\boldsymbol{\theta}_u \mid \mathbf{y}_u) = \sum_{r \in \mathcal{R}_u} \Big[e_r \log \sigma(a_r - \theta_{u,k_r}) + (n_r - e_r)\log(1 - \sigma(a_r - \theta_{u,k_r}))\Big] - \frac{1}{2}(\boldsymbol{\theta}_u - \boldsymbol{\mu}_{\text{L1}(u)})^T \boldsymbol{\Sigma}^{-1} (\boldsymbol{\theta}_u - \boldsymbol{\mu}_{\text{L1}(u)}) + \text{const}$$

Because each row touches only one skill $k$, the likelihood's second derivative (Hessian) is purely diagonal across skills! Let $p_r = \sigma(a_r - \theta_{u,k_r})$. For each skill $k$:

$$G_{u,k} = \sum_{r \in \mathcal{R}_{u,k}} (n_r p_r - e_r), \qquad H_{u,k} = \sum_{r \in \mathcal{R}_{u,k}} n_r p_r (1 - p_r)$$

Newton's method updates all $U$ learners simultaneously in batched $(U, 18, 18)$ linear solves:

$$\mathbf{A}_u = \boldsymbol{\Sigma}^{-1} + \operatorname{diag}(\mathbf{H}_u), \qquad \boldsymbol{\theta}_u \leftarrow \boldsymbol{\theta}_u + \operatorname{clip}\!\left(\mathbf{A}_u^{-1}\!\left(\mathbf{G}_u - \boldsymbol{\Sigma}^{-1}(\boldsymbol{\theta}_u - \boldsymbol{\mu}_{\text{L1}(u)})\right),\, [-2, 2]\right)$$

At convergence, $\mathbf{m}_u = \boldsymbol{\theta}_u$ and the local Gaussian covariance approximation is $\mathbf{V}_u = \mathbf{A}_u^{-1}$.

#### M-Step: Cohort Means, Covariance $\boldsymbol{\Sigma}$, and Item/Slope Parameters

1. **L1 Cohort Means $\boldsymbol{\mu}_\ell$** (shrunk toward the pooled mean $\bar{\boldsymbol{\theta}} = \frac{1}{U}\sum_u \mathbf{m}_u$ with $n_0 = 20$ pseudo-learners so tiny cohorts stay stable):
   $$\boldsymbol{\mu}_\ell = \frac{\sum_{u:\,\text{L1}(u)=\ell} \mathbf{m}_u + n_0 \bar{\boldsymbol{\theta}}}{U_\ell + n_0}$$

2. **Between-Learner Skill Covariance $\boldsymbol{\Sigma}$** (Empirical Bayes with Inverse-Wishart hyperprior $\nu_0 = K + 2 = 20$, $s_0 = 0.5$):
   $$\mathbf{S} = \sum_{u=1}^{U} \left[(\mathbf{m}_u - \boldsymbol{\mu}_{\text{L1}(u)})(\mathbf{m}_u - \boldsymbol{\mu}_{\text{L1}(u)})^T + \mathbf{V}_u\right], \qquad \boldsymbol{\Sigma} = \frac{\mathbf{S} + \nu_0 s_0 \mathbf{I}}{U + \nu_0}$$

   > **Why the $+\mathbf{V}_u$ term matters (plain English):** Most students never practiced all 18 skills. For a skill a student never touched, their estimate $\mathbf{m}_{u,k}$ sits close to the group mean $\mu_k$ — making $(\mathbf{m}_u - \boldsymbol{\mu})$ look artificially small — while their uncertainty $\mathbf{V}_{u,kk}$ stays large. Adding $\mathbf{V}_u$ uses the exact identity $\mathbb{E}[(\boldsymbol{\theta}-\boldsymbol{\mu})(\boldsymbol{\theta}-\boldsymbol{\mu})^T] = (\mathbf{m}-\boldsymbol{\mu})(\mathbf{m}-\boldsymbol{\mu})^T + \mathbf{V}$ so missing skills don't shrink or distort $\boldsymbol{\Sigma}$.

3. **Item Difficulties $\beta_i$** (penalized Newton with Empirical Bayes prior $\beta_i \sim \mathcal{N}(0, \sigma_\beta^2)$):
   Instead of plugging in a student's point estimate $m_{u,k}$ (which over-predicts errors by ~10% because difficulties get fit to shrunk abilities), we ascend the exact *expected* complete-data log-likelihood using posterior-predictive probabilities $\bar{p}_r = \mathbb{E}_q[\sigma(\eta_r)]$ computed via `expected_sigmoid(..., V_{u,kk})`:
   $$g_i = \sum_{r:\,\text{item}(r)=i} (e_r - n_r \bar{p}_r) - \frac{\beta_i}{\sigma_\beta^2}, \qquad h_i = \sum_{r:\,\text{item}(r)=i} n_r \bar{p}_r(1 - \bar{p}_r) + \frac{1}{\sigma_\beta^2}$$
   $$\beta_i \leftarrow \beta_i + \operatorname{clip}\!\left(\frac{g_i}{h_i},\, [-2, 2]\right), \qquad \sigma_\beta^2 \leftarrow \operatorname{clip}\!\left(\frac{1}{I}\sum_{i=1}^{I}\left(\beta_i^2 + \frac{1}{h_i}\right),\, [0.05, 4.0]\right)$$
   *(Plain English: rare words seen only a few times get gently pulled toward $\beta = 0$, the skill average, instead of getting wild noisy difficulty scores.)*

4. **Forgetting Slopes $\lambda_k$ and Practice Slopes $\gamma_k$:**
   Both use penalized Newton steps with the same expected-likelihood probabilities $\bar{p}_r$, shrunk toward their cross-skill means ($\bar{\lambda}$ with prior SD $0.15$, and $\bar{\gamma}$ with prior SD $0.10$). Practice slopes use **projected Newton** ($\gamma_k \leftarrow \max(\gamma_k + \Delta_k, 0)$) so practicing more can never artificially lower displayed mastery (a raw negative slope on a skill like prepositions is a curriculum confound where harder items unlock later in Duolingo).

### 4.3 Post-Fit Regularization & Calibration
After EM finishes on the training split:

- **Correlation Shrinkage** ([model.py](../backend/engine/model.py#L118-L125)): Convert $\boldsymbol{\Sigma}$ to standard deviations $d_k = \sqrt{\Sigma_{kk}}$ and correlation matrix $R_{jk} = \Sigma_{jk} / (d_j d_k)$, then pull off-diagonal correlations toward zero by $\alpha \in [0, 1]$ while keeping every skill's variance untouched:
  $$\mathbf{R}_{\text{shrunk}} = (1 - \alpha)\mathbf{R} + \alpha \mathbf{I}, \qquad \boldsymbol{\Sigma}_{\text{shrunk}} = \operatorname{diag}(\mathbf{d})\, \mathbf{R}_{\text{shrunk}}\, \operatorname{diag}(\mathbf{d})$$
  Validation tuning chose **$\alpha = 0.3$** — keeping 70% of the empirical cross-skill correlation while preventing overconfident transfer.
- **Calibration Intercept $c$** ([fit.py](../backend/engine/fit.py#L219-L253)): Replay up to 6,000 *training-pool* learners sequentially through the online filter to get prequential probabilities $p_r$, then find the logit shift $d$ that zeroes total residual errors $\sum_r (e_r - n_r \sigma(\text{logit}(p_r) + d)) = 0$ and add it to $c$. Because this touches only training learners, it introduces zero test leakage.

---

## 5. Online Updates: Updating One Student in 50 Microseconds

Every live student carries their **own personal state** $\mathcal{N}(\mathbf{m}, \mathbf{P})$ in [learner.py](../backend/engine/learner.py):
- $\mathbf{m} \in \mathbb{R}^{18}$: Our current best estimate of *this student's* ability on all 18 skills.
- $\mathbf{P} \in \mathbb{R}^{18 \times 18}$: *This student's* personal uncertainty matrix — diagonals $P_{kk}$ say how unsure we are about skill $k$, and off-diagonals $P_{jk}$ say how linked our remaining uncertainties on skills $j$ and $k$ still are.

### 5.1 Cold Start ($n = 0$ events)
Before a brand-new student answers anything, we initialize them directly from the population layer:

$$\mathbf{m} = \boldsymbol{\mu}_{\text{L1}}, \qquad \mathbf{P} = \boldsymbol{\Sigma}$$

Instead of guessing 50/50, we start from what a typical Spanish or Portuguese speaker struggles with. At this point every pooled model *is* the cohort prior, so on first-session rows it ties with the population-only model (`0.329` log-loss). That is far better than a model with no pooling, which starts from a flat 50% guess (`0.688`), but that is a weak bar when the real error rate is about 10%. Personalisation pays off from the second session on (§8.3).

### 5.2 Optional Time Drift Between Sessions
If time $\Delta t_{\text{gap}}$ (in hours) passes between sessions and $\kappa > 0$, we re-inflate uncertainty before predicting:

$$\mathbf{P} \leftarrow \mathbf{P} + \kappa \log(1 + \Delta t_{\text{gap}}) \boldsymbol{\Sigma}$$

*(Intuition: if a student disappears for a month, we become less certain their skills haven't shifted. On our 12-day Duolingo dataset, validation selected $\kappa = 0.0$ because short-term decay was already captured by $\lambda_k \log(1 + \Delta t)$.)*

### 5.3 Absorbing a Session: 3 Fast Steps per Practiced Skill
Suppose a student completes a session touching skill $k$ (with offsets $a_r$, attempts $n_r$, and errors $e_r$). Because all those rows depend on $\boldsymbol{\theta}$ *only through the single number* $\theta_k$, we never have to invert an $18 \times 18$ matrix!

#### Step 1 — 1-D Laplace Update on Skill $k$
Using just the current marginal bell curve $\theta_k \sim \mathcal{N}(m_k, P_{kk})$, run 4 steps of 1-D Newton's method (`laplace_scalar`) to find the updated mode $\theta_k^*$ and variance $s^2$:

$$g(t) = \sum_r \big(n_r \sigma(a_r - t) - e_r\big) - \frac{t - m_k}{P_{kk}}, \qquad h(t) = \sum_r n_r \sigma(a_r - t)\big(1 - \sigma(a_r - t)\big) + \frac{1}{P_{kk}}$$

$$t \leftarrow t + \operatorname{clip}\!\left(\frac{g(t)}{h(t)},\, [-3, 3]\right), \qquad \theta_k^* = t_{\text{final}}, \qquad s^2 = \frac{1}{h(\theta_k^*)}$$

- **Intuition:** Notice the term $(n_r \sigma(a_r - t) - e_r)$ is *"expected errors minus actual errors."* If you miss an **easy** item ($\sigma$ was small, $e = 1$), that surprise is big and pulls $\theta_k$ down hard. If you miss a **brutally hard** item ($\sigma$ was already large), the surprise is small and $\theta_k$ barely budges!

#### Step 2 — Session Overdispersion Tempering ($\tau^2 = 4.0$)
**Intuition:** Real students get tired, distracted, or rush through a session. If a learner misses 4 questions in one noisy minute, treating those as 4 completely independent proofs of low ability causes wild mood swings in their score.

**Math (`temper`):** The raw Laplace step above acts like adding a Gaussian pseudo-measurement of $\theta_k$ with precision (inverse variance) $w = \max\!\left(\frac{1}{s^2} - \frac{1}{P_{kk}},\, 0\right)$. Adding session-noise variance $\tau^2$ reduces that measurement's precision to $w_{\text{eff}} = \frac{w}{1 + w\tau^2}$:

$$\text{shrink} = \frac{1}{1 + w\tau^2}, \qquad s_{\text{new}}^2 = \frac{1}{\frac{1}{P_{kk}} + w \cdot \text{shrink}}$$

$$\theta_{\text{new}}^* = s_{\text{new}}^2 \left[\frac{m_k}{P_{kk}} + \left(\frac{\theta_k^*}{s^2} - \frac{m_k}{P_{kk}}\right) \cdot \text{shrink}\right]$$

#### Step 3 — Cross-Skill Spillover (Exact Gaussian Conditioning)
**Intuition:** Now that our belief about skill $k$ moved from $m_k$ to $\theta_{\text{new}}^*$ (and its uncertainty shrank from $P_{kk}$ to $s_{\text{new}}^2$), we propagate that information to every other skill $j$ in proportion to how correlated skills $j$ and $k$ are in *this student's* matrix $\mathbf{P}$:

$$\mathbf{m}_{\text{new}} = \mathbf{m} + \frac{\mathbf{P}_{:,k}}{P_{kk}} \left(\theta_{\text{new}}^* - m_k\right)$$

$$\mathbf{P}_{\text{new}} = \mathbf{P} - \frac{\mathbf{P}_{:,k}\mathbf{P}_{k,:}}{P_{kk}^2} \left(P_{kk} - s_{\text{new}}^2\right)$$

> **Why this is so clean (and safe):**
> 1. **It's a soft diagnostic nudge, not fake practice.** The slope $P_{jk}/P_{kk}$ only gently updates strongly correlated skills (and never increments the other skill's practice counter $N_j$).
> 2. **Exceptions self-correct.** If a student is unexpectedly great at `be_verb` but weak at `subject_pronouns`, `subject_pronouns` still keeps wider variance $P_{jj}$ than directly tested skills, gets probed directly, and once observed, direct evidence overrides the borrowed estimate while shrinking $P_{jk}$ so future `be_verb` answers stop moving it.
> 3. **Blazingly fast:** Every update is $O(K^2)$ with $K = 18$ — about **50 microseconds** on a single CPU core.

### 5.4 Transparent "Shrinkage" Weight (Prior vs. Student Data)
For every skill, [store.py](../backend/api/store.py#L201-L218) reports how much of the student's current estimate comes from their own evidence vs. the population prior:

$$\text{data\_weight}_k = \operatorname{clip}\!\left(1 - \frac{P_{kk}}{\Sigma_{kk}},\, 0,\, 1\right), \qquad \text{prior\_weight}_k = 1 - \text{data\_weight}_k$$

And labels the exact evidence source for teachers and students: `cohort prior only`, `borrowed from correlated skills`, `direct evidence`, `teacher observation`, or `direct + teacher evidence`.

---

## 6. Adaptive Question & Format Selection

### 6.1 Why We Do *Not* Just Drill the Student's Lowest-Scoring Skill
At first glance, "always serve the skill with the lowest score" sounds obvious. In our counterfactual simulation, greedy weakest-skill selection was **never faster than random** in any scenario (21 sessions vs. 16.5 for random to master 80% of skills under the default assumptions). The simulation rests on assumed learning dynamics (§8.4), but the reasons are general:
- It hammers frustrating items where the student keeps failing (bad for both learning and retention).
- It gets stuck on noisy early misses instead of exploring uncertain skills.
- It ignores which items teach the engine the most about *other* correlated skills.

### 6.2 Step 1: Choosing *What* to Practice (Thompson Sampling + ZPD + Info Gain)
Implemented in `ExerciseSelector` ([selector.py](../backend/engine/selector.py#L71-L161)). On every decision:

1. **Thompson Sampling Draw (Automatic Exploration vs. Exploitation):**
   Take one random draw from the student's current 18-skill bell curve using Cholesky factorization ($\mathbf{P} = \mathbf{L}\mathbf{L}^T$):
   $$\tilde{\boldsymbol{\theta}} = \mathbf{m} + \mathbf{L}\mathbf{z}, \qquad \mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$$
   *Intuition:* Skills we're unsure about have wide error bars, so $\tilde{\theta}_k$ bounces around more and naturally gets explored; skills we're confident about barely move, so we exploit what we know.

2. **Predict Success Probability for Every Candidate Item $i$:**
   $$\tilde{p}_i = 1 - \sigma(a_i - \tilde{\theta}_k)$$
   Because $a_i$ includes item difficulty $\beta_i$ and recall gap $\Delta t$, the same 72.5% target automatically maps to *easier* items for a beginner and *harder* (or staler) items for an advanced learner.

3. **Zone of Proximal Development (ZPD) Sweet-Spot Score:**
   Score every candidate item through a bell curve peaking at **72.5% success** ($\tau_{\text{zpd}} = 0.725$, width $w_{\text{zpd}} = 0.12$):
   $$\text{zpd}(i) = \exp\!\left(-\frac{(\tilde{p}_i - 0.725)^2}{2 \times 0.12^2}\right)$$
   *Intuition:* ~72.5% is the sweet spot of "desirable difficulty" — hard enough to stretch the learner, winnable enough to keep them motivated, *and* statistically rich in information (binary information $p(1-p)$ is tiny at 98% accuracy, but strong near 72%).

4. **Mastery Need Score:**
   Compute the sampled 24-hour mastery $\tilde{M}_k = 1 - \sigma(c + \lambda_k \log(1+24) - \tilde{\theta}^{\text{eff}}_k)$ against the mastery threshold $M^*$ ($0.90$ in the live API, $0.95$ in simulation), with ramp span $0.10$:
   $$\text{need}(k) = \begin{cases} 0.03 & \text{if } \tilde{M}_k \ge M^* \\ 0.05 + 0.95 \cdot \min\!\left(\dfrac{M^* - \tilde{M}_k}{0.10},\, 1\right) & \text{if } \tilde{M}_k < M^* \end{cases}$$
   *Intuition:* Prevents wasting time on an already-mastered skill just because one super-hard item happens to sit at 72%.

5. **Cross-Skill Information Gain:**
   How much total uncertainty across *all 18 skills* (the trace of $\mathbf{P}$) will shrink if we observe the student on item $i$? With Fisher weight $w_i = \tilde{p}_i(1 - \tilde{p}_i)$:
   $$\text{info}(i) = \sum_{j=1}^{18} \Delta P_{jj} = \frac{w_i \, \|\mathbf{P}_{:,k}\|_2^2}{1 + w_i P_{kk}}$$
   *Intuition:* A "hub" skill strongly correlated with many other skills (large $\|\mathbf{P}_{:,k}\|_2^2$) yields extra diagnostic value at cold start!

6. **Final Item Score:**
   $$\text{score}(i) = \text{zpd}(i) \cdot \text{need}(k) + 0.5 \cdot \frac{\text{info}(i)}{\operatorname{tr}(\boldsymbol{\Sigma})}$$
   We pick the candidate with the highest score ($\arg\max_i \text{score}(i)$) and return the full breakdown (ZPD, need, info gain, and top 3 spillover skills) as a transparent rationale.

### 6.3 Step 2: Choosing *How* to Practice (Contextual Format Bandit)
Different learners respond better to different remediation styles (`error_spot`, `fill_blank`, `mini_dialogue`). Once the target skill $k$ is chosen in [store.py](../backend/api/store.py#L300-L306), `FormatBandit` ([selector.py](../backend/engine/selector.py#L165-L211)) picks the exercise format using **contextual Thompson sampling**.

- **Context vector** $\mathbf{x} \in \mathbb{R}^6$:
  $$\mathbf{x} = \big[1,\; \mathbb{I}(\text{L1}=\text{pt}),\; \mathbb{I}(\text{mastery} < 0.85),\; \mathbb{I}(\text{pronouns\_det}),\; \mathbb{I}(\text{verbs}),\; \mathbb{I}(\text{vocab})\big]$$
  *(with `function_words` as the baseline family).*
- **Per-format Bayesian logistic model:** Each format $f \in \{0, 1, 2\}$ maintains a Gaussian posterior $\mathbf{w}_f \sim \mathcal{N}(\mathbf{m}_f, \mathbf{S}_f)$ predicting the probability that the error **does not recur** on the student's *next* attempt at that skill: $P(\text{no recurrence} \mid f, \mathbf{x}) = \sigma(\mathbf{x}^T \mathbf{w}_f)$.
- **Selection:** For each format $f$, draw $z_f \sim \mathcal{N}(\mathbf{x}^T \mathbf{m}_f,\, \mathbf{x}^T \mathbf{S}_f \mathbf{x})$ and pick $\arg\max_f \sigma(z_f)$.
- **Delayed reward update:** When the student later encounters skill $k$ again, `reward = 1` if they get it right (no recurrence) and `0` if they miss it again. We update the chosen format's $(\mathbf{m}_f, \mathbf{S}_f)$ using the exact same rank-1 Laplace + Gaussian conditioning equations along the context direction $\mathbf{x}$:
  $$\mathbf{m}_f \leftarrow \mathbf{m}_f + \frac{\mathbf{S}_f \mathbf{x}}{v}(t^* - \mu_z), \qquad \mathbf{S}_f \leftarrow \mathbf{S}_f - \frac{(\mathbf{S}_f \mathbf{x})(\mathbf{S}_f \mathbf{x})^T}{v^2}(v - s^2)$$
  where $\mu_z = \mathbf{x}^T \mathbf{m}_f$ and $v = \mathbf{x}^T \mathbf{S}_f \mathbf{x}$. The bandit is shared across all students so the platform learns globally which format works best for each L1 and grammar family.

---

## 7. Product Layer: Drop-In Teacher Brief, Feedback Loop & Guarded LLM

In Open English's 24/7 drop-in live classes, a teacher often meets 2–8 mixed Spanish/Portuguese students seconds before class begins. The engine turns raw posteriors into a **30-second pre-class cheat sheet** ([brief.py](../backend/api/brief.py)).

### 7.1 Ranking Shared Blind Spots & At-Risk Students
Rather than just listing raw scores, we compare every student against a **typical learner** $\boldsymbol{\theta}_{\text{typical}}$ (the learner-weighted average of $\boldsymbol{\mu}_{\text{es}}$ and $\boldsymbol{\mu}_{\text{pt}}$):

1. **Probability a student is below typical on skill $k$:**
   $$P(\text{below typical}_{u,k}) = \Phi\!\left(\frac{\theta_{\text{typical},k} - m^{\text{eff}}_{u,k}}{\sqrt{P_{u,kk}}}\right)$$
   where $\Phi$ is the standard normal CDF. Any student with $P(\text{below typical}) > 0.60$ is flagged **at risk** on skill $k$.

2. **Excess error probability (forgetting-aware):**
   $$\text{Excess}_{u,k} = P\!\left(\text{error}_{u,k} \text{ at current gap } \Delta t_{u,k}\right) - P\!\left(\text{error}_{\text{typical},k} \text{ at } 24\text{ h}\right)$$
   The room's **Top 3 Shared Blind Spots** are the 3 skills with the highest mean $\text{Excess}_{u,k}$ across the students in the room — paired with whether the blind spot is concentrated in Spanish or Portuguese speakers (`|mean_es - mean_pt| > 0.02`) and a ready-to-run 60-second classroom warm-up.

3. **Recurring Error Traps ([store.py](../backend/api/store.py#L233-L242)):**
   Per student, specific words are ranked by **excess errors** ($\sum e - \sum n \cdot \hat{p}$), surfacing personal sticking points rather than words that happen to be hard for everyone.

### 7.2 Closed-Loop 1-Click Teacher Feedback
Live speech reveals things multiple-choice clicks miss. After class, a teacher can click **Struggled** or **Mastered in speech** on any student-skill pair ([store.py](../backend/api/store.py#L376-L397)):
- **Struggled** = $2$ errors out of $3$ pseudo-attempts on an average item ($\beta = 0$, $\Delta t = 1$ h).
- **Mastered in speech** = $0$ errors out of $3$ pseudo-attempts.
- Fed straight into `update_session` — tempered by $\tau^2 = 4.0$, propagated to correlated skills through $\mathbf{P}$, and with `count_practice = False` (observing someone speak diagnoses their ability; it isn't a vocabulary drill).

### 7.3 Guarded Optional Local LLM (`LFM2.5-230M`)
Implemented in [llm.py](../backend/api/llm.py). An optional tiny local model (`LFM2.5-230M-mlx-8bit` on Apple Silicon) can polish the teacher brief's template tips into warmer 1–2 sentence coaching notes. Crucially:
- **Never on the statistical critical path:** Every number, ranking, and warm-up is computed deterministically first.
- **Strict hallucination guard:** If the LLM server is offline, times out (> 8 s), outputs empty/too-long text, or **introduces any number not present in the source facts**, its output is silently rejected and the deterministic template is served instead.

---

## 8. Zero-Leakage Evaluation, Benchmarks & Honest Limitations

### 8.1 Strict Zero-Leakage Protocol
Evaluated in [evaluate.py](../backend/engine/evaluate.py) and [run_benchmarks.py](../scripts/run_benchmarks.py):

1. **Learner-Level Split (Never Row-Level):** Each learner is hashed deterministically via `md5("oe-split-v1:" + user_id) % 100`:
   - **70% Train** (`28,262` learners): Population EM fit + calibration intercept.
   - **10% Validation** (`4,072` learners): Grid search over $(\alpha, \tau^2, \kappa)$.
   - **20% Test** (`8,037` learners; `919,991` rows): Untouched until final scoring.
2. **Prequential (Predict-Then-Absorb) Scoring:** For each test learner in chronological order, every row in a session is predicted using *only* the state from **before** that session, and only then are the session's outcomes absorbed. Rows sharing a timestamp never inform each other (enforced by automated tests in [test_evaluate.py](../tests/test_evaluate.py) that flip future outcomes and assert earlier predictions do not change by a single bit).
3. **Temporal-Forward Check:** Freeze the entire population fit at **Day 6** of the dataset and evaluate strictly on held-out test learners who *first appear after Day 6*.

### 8.2 Evaluation Metrics ([metrics.py](../backend/engine/metrics.py))
All metrics are computed at the exact **attempt level** (each row contributes $e$ error attempts and $n - e$ correct attempts):

- **Log-Loss (lower is better):** Measures both ranking accuracy and probability honesty (severely punishes confident wrong predictions):
  $$\text{LogLoss} = -\frac{1}{\sum_r n_r} \sum_r \Big[e_r \log p_r + (n_r - e_r)\log(1 - p_r)\Big]$$
- **Weighted ROC-AUC (higher is better; 0.5 = random):** Probability that a randomly chosen actual error receives a higher predicted risk score than a randomly chosen correct attempt.
- **Top-10% Risk Lift:** Error rate inside the 10% of attempts the model flags as riskiest, divided by the overall base error rate (directly measures how useful the model's flags are to a teacher or review queue).
- **Adaptive ECE (Expected Calibration Error, lower is better):** Splits attempts into 20 equal-mass probability bins and measures the average gap between predicted error rate and actual error rate.
- **Paired Poisson Bootstrap (95% CIs):** Resamples *learners* (not rows, preserving within-learner correlation) 1,000 times to compute 95% confidence intervals on differences between models.

### 8.3 Key Benchmark Results ([BENCHMARKS.md](../results/BENCHMARKS.md))

#### Held-Out Test Ablation (Attempt Log-Loss / ROC-AUC)
Comparing 5 models: **Global Only** (L1 prior + difficulty + forgetting, never personalizes), **Individual Only** (unpooled, flat Beta(1,1) prior per learner-skill: a lower bound, not a serious competitor), **Hierarchical Independent** (personalizes, but diagonal $\boldsymbol{\Sigma}$ = zero cross-skill transfer), **Logistic (PFA)** (external baseline: a Performance Factors Analysis-style logistic regression on item, L1 × skill, forgetting and the learner's past right/wrong counts, in [baselines.py](../backend/engine/baselines.py)), and **Hierarchical Correlated** (full model).

| History Bucket ($n$ = absorbed events + 1) | Global Only | Individual Only | Hier. Independent | Logistic (PFA) | **Hier. Correlated** | Correlated vs. Global (95% CI) |
|---|---|---|---|---|---|---|
| First contact ($n = 1\text{–}5$) | `0.3288 / 0.579` | `0.6882 / 0.500` | `0.3288 / 0.579` | `0.3302 / 0.576` | **`0.3288 / 0.579`** | `0.00% [-0.02, +0.02]` *(pure prior)* |
| Cold, after 1st session (1–14 absorbed) | `0.3058 / 0.577` | `0.4467 / 0.558` | `0.3039 / 0.600` | `0.3045 / 0.609` | **`0.3030 / 0.608`** | **`+0.89% [+0.69, +1.12]`** |
| Mid ($n = 16\text{–}50$) | `0.3022 / 0.589` | `0.3826 / 0.570` | `0.2993 / 0.616` | `0.2997 / 0.621` | **`0.2980 / 0.624`** | **`+1.38% [+1.11, +1.67]`** |
| Warm ($n = 51+$) | `0.2968 / 0.602` | `0.3221 / 0.594` | `0.2915 / 0.640` | `0.2914 / 0.641` | **`0.2903 / 0.648`** | **`+2.20% [+1.87, +2.59]`** |
| **All test rows (`919,991`)** | `0.3027 / 0.595` | `0.3935 / 0.570` | `0.2988 / 0.625` | `0.2991 / 0.625` | **`0.2978 / 0.632`** | **`+1.63% [+1.41, +1.88]`** |

- **Against a standard baseline (`correlated` vs. `logistic (PFA)`):** the full model wins in every bucket, but narrowly: `0.43%` lower log-loss overall (95% CI `[0.33%, 0.54%]`), AUC `0.625 → 0.632`, top-10% lift `1.81× → 1.91×`. In early sessions both rank errors equally well (AUC `0.609` vs. `0.608`) and the advantage is calibration (ECE `0.013` vs. `0.004`). Without cross-skill transfer the hierarchical model only ties the baseline (`0.2988` vs. `0.2991`).
- **Cross-skill transfer (`correlated` vs. `independent`):** Adds `+0.27%` to `+0.43%` further log-loss reduction across every post-first-contact bucket (`+0.35%` overall, 95% CI `[+0.29%, +0.41%]`, AUC `0.625 → 0.632`).
- **Risk lift & calibration:** Top-10% riskiest attempts error at **1.91×** the base rate (vs. `1.57×` prior-only and `1.22×` individual-only). Calibration ECE is **0.0030**.
- **Temporal-forward check (frozen at Day 6):** Same ordering (`all` AUC: prior `0.590`, logistic `0.615`, full model `0.621`).
- **Platform flywheel (cold-start $n \le 10$ as training pool grows):**
  - 25 learners → AUC `0.525`, log-loss `0.3348`
  - 500 learners → AUC `0.565`, log-loss `0.3246`
  - 28,262 learners → AUC **`0.588`**, log-loss **`0.3219`** (vs. `0.6275` unpooled).
- **Counterfactual policy simulation ([simulate.py](../backend/engine/simulate.py)):** Under default dynamics (ZPD-shaped learning gains, transfer `0.3`), Thompson/ZPD reaches 80% of skills mastered in `10.5` sessions vs. `16.5` for random and `21.0` for weakest-skill. Those assumptions favour the policy; with flat gains it is `5.0` vs. `5.0` (see §8.4).
- **For scale:** Settles & Meeder (2016, Table 2) report AUC `0.538` for HLR and `0.542` for Leitner on the full dataset. Their setup differs (all language pairs, a time-based split, session recall rate as the target, pre-window history counts included), so the numbers are not comparable; they show that AUCs in this range are normal when ~90% of answers are correct.
- **Format bandit simulation:** Contextual Thompson sampling cuts cumulative regret from `435.6` (uniform random) and `174.9` (non-contextual) down to **`67.2`** (`0.0078` regret/round in the final 1,000 rounds).

### 8.4 Honest Empirical Caveats
Being upfront about what the data *can* and *cannot* prove is core to this design:
1. **Binary outcomes at ~90% accuracy carry weak per-click signal.** Over Duolingo's 12-day window, measured within-learner improvement is tiny ($\gamma \approx 0.016$) and between-session drift didn't help ($\kappa = 0$). That is *why* pooling across L1 cohorts, borrowing across correlated skills, modeling item difficulty, and capturing rich teacher observations matter so much.
2. **The simulation shows the policy behaves as designed, not that it beats the alternatives.** Offline logs cannot show what would have happened under a different exercise selector or remediation format, so the simulated learning dynamics (`gain_shape`, `transfer`, `learn_rate`, `engine_knows_learning`) are assumptions, swept in [BENCHMARKS.md](../results/BENCHMARKS.md#4-counterfactual-policy-simulation-real-data-calibrated). The headline (10.5 sessions to master 80% of skills vs. 16.5 for random) assumes learning gains peak at the same ~72.5% success rate the policy targets, and gives the engine the true learning rate. With flat gains the advantage mostly disappears: 5.0 vs. 5.0 sessions to 80% mastered (8.0 vs. 9.5 to master every skill), and only 49% of paired learners finish faster than random. The policy also still spends 65% of practice on skills that are already mastered (random 72%, weakest-skill 60%). Only a live A/B test can show whether it helps real learners.
3. **Teacher evidence weight is a prior assumption.** Treating a teacher's 1-click observation as 3 tempered pseudo-attempts is a principled starting prior until real live-class teacher reliability data is collected and calibrated.
4. **"Cold start" is cold to the model, not new to English** (see the data facts in §2): these learners already had Duolingo history the model does not see.

---

## 9. Plain-English Glossary & Codebase Map

| Term | Plain-English Translation | Where It Lives |
|---|---|---|
| **Hierarchical Bayesian Model** | Two-level statistical model: learn the "group pattern" across all students, then customize a personal profile for each student that starts at the group pattern and adapts to their answers. | [model.py](../backend/engine/model.py) |
| **Empirical Bayes / Shrinkage** | Let the data decide how strongly to pull noisy estimates (like rare words or brand-new students) back toward the group average. | [fit.py](../backend/engine/fit.py) |
| **Item Response Theory (IRT)** | Separates "hard question" ($\beta_i$) from "weak student" ($\theta_u$) using only pass/fail outcomes. | [fit.py](../backend/engine/fit.py#L113-L120) |
| **Laplace Approximation / Laplace-EM** | Approximates a complicated probability curve with a clean bell curve (Gaussian) at its peak so updates stay fast and closed-form. | [fit.py](../backend/engine/fit.py), [learner.py](../backend/engine/learner.py) |
| **Gauss–Hermite Quadrature** | Evaluates a curved function at 10 smart weighted points across a bell curve to get an accurate average probability without Monte Carlo noise. | [model.py](../backend/engine/model.py#L43-L57) |
| **Session Overdispersion ($\tau^2$)** | Extra noise buffer acknowledging that a student's mistakes inside one session are clustered (e.g., distraction), preventing overreaction. | [learner.py](../backend/engine/learner.py#L46-L55) |
| **Gaussian Conditioning (Cross-Skill Spillover)** | Standard bell-curve math that lets an answer on skill A gently update our belief about correlated skill B through matrix $\mathbf{P}$. | [learner.py](../backend/engine/learner.py#L58-L65) |
| **Thompson Sampling + ZPD** | Draw a plausible skill profile from the student's uncertainty, then pick an exercise near the ~72.5% "sweet spot" of challenge that also teaches the model the most. | [selector.py](../backend/engine/selector.py#L71-L161) |
| **Contextual Bandit** | Learns on the fly which exercise *format* prevents error recurrence best given the student's L1, skill family, and mastery. | [selector.py](../backend/engine/selector.py#L175-L211) |
| **Prequential Evaluation** | Strict time-ordered testing: always predict first, record the score, and only then reveal the answer to update the model (zero lookahead). | [evaluate.py](../backend/engine/evaluate.py) |
| **Teacher Brief & Guarded LLM** | Aggregates 2–8 students into a 30-second cheat sheet with 1-click closed-loop feedback and a strictly fact-checked local prose polisher. | [brief.py](../backend/api/brief.py), [llm.py](../backend/api/llm.py) |
