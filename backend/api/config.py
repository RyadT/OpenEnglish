"""API configuration (paths, product constants). Override the LLM endpoint with OE_LLM_URL."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models" / "global_model"
PRIOR_ONLY_MODEL_PATH = ROOT / "models" / "global_model_prior_only"
DEMO_LEARNERS_PATH = ROOT / "models" / "demo_learners.json"
# Small committed artifacts written by scripts/run_benchmarks.py, so the API runs from a fresh clone
# without the (gitignored, ~0.5 GB) HLR data: the item table and the demo learners' raw events.
ITEMS_TABLE_PATH = ROOT / "models" / "items.parquet"
DEMO_EVENTS_PATH = ROOT / "models" / "demo_learner_events.parquet"
RESULTS_DIR = ROOT / "results" / "benchmarks"

# Optional prose layer: local LFM2.5-230M behind mlx_lm.server (OpenAI-compatible). Never on the
# statistical critical path; every call has a deterministic template fallback.
LLM_URL = os.environ.get("OE_LLM_URL", "http://127.0.0.1:8092")
LLM_TIMEOUT_S = float(os.environ.get("OE_LLM_TIMEOUT", "8"))
LLM_SAMPLING = {"temperature": 0.1, "top_k": 50, "repetition_penalty": 1.05, "max_tokens": 90}

# Product constants
MASTERY_TARGET = 0.90  # P(correct on an average item one day after practice) counted as "solid" (~top 5% of learner-skills)
DEVELOPING_FLOOR = 0.80
AT_RISK_PROB = 0.6  # brief: P(below the typical learner on a skill) above which a student is flagged
DEFAULT_GAP_H = 72.0  # recall gap assumed for a word the learner has never been seen practising
EXERCISE_CLOCK_STEP_H = 1.0 / 60.0  # each answered exercise advances the learner's clock by a minute
RECENT_EXERCISE_WINDOW = 6  # don't re-serve one of the last N exercises
# A teacher's post-class observation counts as this many attempts on an average item of the skill
# (an explicit prior assumption - there is no data on teacher-observation reliability yet).
TEACHER_EVIDENCE_ATTEMPTS = 3.0
TEACHER_STRUGGLED_ERRORS = 2.0
SIM_MAX_LEARNERS = 100
