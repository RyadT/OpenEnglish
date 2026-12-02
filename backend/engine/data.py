"""Data layer: load the Open English LATAM slice of the Duolingo HLR traces into compact,
integer-coded numpy arrays sorted by (user, timestamp), plus deterministic user splits.

One row = one (learner, lexeme) practice event inside a session; ``session_seen`` attempts were
made, ``session_seen - session_correct`` of them were errors. All rows that share a
(user, timestamp) belong to the same session and are treated as simultaneous: the evaluation
always scores a whole session with the learner state from *before* that session.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .skills import L1_INDEX, SKILL_INDEX

ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = ROOT / "data" / "processed" / "hlr_en_latam.csv.gz"
RAW_PATH = ROOT / "data" / "raw" / "settles.acl16.learning_traces.13m.csv.gz"
PARQUET_PATH = ROOT / "data" / "processed" / "hlr_en_latam.parquet"
ITEMS_PATH = ROOT / "data" / "processed" / "hlr_items.parquet"
USERS_PATH = ROOT / "data" / "processed" / "hlr_users.parquet"


def repair_item_labels(items: pd.DataFrame) -> pd.DataFrame:
    """Fill display labels for wildcard-surface lexemes such as ``<*sf>/meeting<n><*numb>``, which
    the slice builder left with an empty surface/lemma (their skill mapping is correct). Labels only;
    no modelling input changes. Uses the raw HLR file when available."""
    items = items.copy()
    items["surface_wildcard"] = False
    missing = items["lemma"].eq("") | items["surface"].eq("")
    if not missing.any() or not RAW_PATH.exists():
        return items
    need = set(items.loc[missing, "lexeme_id"])
    found: dict[str, str] = {}
    for chunk in pd.read_csv(RAW_PATH, usecols=["lexeme_id", "lexeme_string"], dtype="string", chunksize=2_000_000):
        sub = chunk[chunk["lexeme_id"].isin(need)].drop_duplicates("lexeme_id")
        found.update(zip(sub["lexeme_id"], sub["lexeme_string"]))
        need -= set(sub["lexeme_id"])
        if not need:
            break
    for idx in np.flatnonzero(missing.to_numpy()):
        lex = found.get(items.at[idx, "lexeme_id"])
        if lex is None:
            continue
        lemma = lex.split("/", 1)[1].split("<", 1)[0] if "/" in lex else lex.split("<", 1)[0]
        items.at[idx, "lemma"] = lemma
        items.at[idx, "surface"] = lemma
        items.at[idx, "surface_wildcard"] = lex.startswith("<*sf>")
    return items


def build_parquet_cache(force: bool = False) -> None:
    """Convert the CSV slice once into typed Parquet files (events, items, users)."""
    if PARQUET_PATH.exists() and ITEMS_PATH.exists() and USERS_PATH.exists() and not force:
        return
    df = pd.read_csv(
        CSV_PATH,
        dtype={
            "timestamp": "int64",
            "delta": "int64",
            "user_id": "string",
            "l1": "string",
            "lexeme_id": "string",
            "surface": "string",
            "lemma": "string",
            "skill": "string",
            "history_seen": "int32",
            "history_correct": "int32",
            "session_seen": "int16",
            "session_correct": "int16",
            "p_recall": "float32",
        },
        keep_default_na=False,
    )
    items = (
        df[["lexeme_id", "surface", "lemma", "skill"]]
        .drop_duplicates("lexeme_id")
        .sort_values(["skill", "lexeme_id"])
        .reset_index(drop=True)
    )
    items["skill_idx"] = items["skill"].map(SKILL_INDEX).astype("int8")
    items = repair_item_labels(items)
    item_idx = pd.Series(np.arange(len(items), dtype=np.int32), index=items["lexeme_id"])

    users = df[["user_id", "l1"]].drop_duplicates("user_id").sort_values("user_id").reset_index(drop=True)
    users["l1_idx"] = users["l1"].map(L1_INDEX).astype("int8")
    user_idx = pd.Series(np.arange(len(users), dtype=np.int32), index=users["user_id"])

    ev = pd.DataFrame(
        {
            "user": user_idx.loc[df["user_id"]].to_numpy(),
            "item": item_idx.loc[df["lexeme_id"]].to_numpy(),
            "ts": df["timestamp"].to_numpy(),
            "delta_s": df["delta"].to_numpy(),
            "n": df["session_seen"].to_numpy(),
            "c": df["session_correct"].to_numpy(),
            "hist_seen": df["history_seen"].to_numpy(),
            "hist_correct": df["history_correct"].to_numpy(),
        }
    )
    # Stable sort keeps the original within-session row order.
    ev = ev.sort_values(["user", "ts"], kind="stable").reset_index(drop=True)
    ev.to_parquet(PARQUET_PATH, index=False)
    items.to_parquet(ITEMS_PATH, index=False)
    users.to_parquet(USERS_PATH, index=False)


@dataclass
class Events:
    """Column arrays for a set of events sorted by (user, ts). ``user`` indexes the global user table."""

    user: np.ndarray  # int32
    item: np.ndarray  # int32
    skill: np.ndarray  # int8
    l1: np.ndarray  # int8 (L1 of the row's user)
    ts: np.ndarray  # int64 unix seconds
    delta_h: np.ndarray  # float64 hours since this learner last practised this item
    n: np.ndarray  # float64 attempts in session
    e: np.ndarray  # float64 errors in session

    def __len__(self) -> int:
        return int(self.user.shape[0])

    def take(self, idx: np.ndarray) -> "Events":
        return Events(**{k: getattr(self, k)[idx] for k in self.__dataclass_fields__})

    def user_slices(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(unique users, start offsets, end offsets); requires rows sorted by user."""
        if len(self) == 0:
            z = np.zeros(0, dtype=np.int64)
            return z.astype(np.int32), z, z
        change = np.flatnonzero(np.diff(self.user)) + 1
        starts = np.concatenate([[0], change])
        ends = np.concatenate([change, [len(self)]])
        return self.user[starts], starts, ends

    def session_ids(self) -> np.ndarray:
        """Running session id: a new session starts whenever (user, ts) changes."""
        if len(self) == 0:
            return np.zeros(0, dtype=np.int64)
        new = np.ones(len(self), dtype=bool)
        new[1:] = (self.user[1:] != self.user[:-1]) | (self.ts[1:] != self.ts[:-1])
        return np.cumsum(new) - 1


@dataclass
class Dataset:
    events: Events
    items: pd.DataFrame  # lexeme_id, surface, lemma, skill, skill_idx (row index = item idx)
    users: pd.DataFrame  # user_id, l1, l1_idx (row index = user idx)
    item_skill: np.ndarray = field(init=False)
    user_l1: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.item_skill = self.items["skill_idx"].to_numpy().astype(np.int64)
        self.user_l1 = self.users["l1_idx"].to_numpy().astype(np.int64)

    @property
    def n_items(self) -> int:
        return len(self.items)

    @property
    def n_users(self) -> int:
        return len(self.users)

    def subset_users(self, user_mask: np.ndarray) -> Events:
        """Events of the users where ``user_mask[user]`` is True (keeps sort order)."""
        return self.events.take(np.flatnonzero(user_mask[self.events.user]))


def load_dataset() -> Dataset:
    build_parquet_cache()
    ev = pd.read_parquet(PARQUET_PATH)
    items = pd.read_parquet(ITEMS_PATH)
    users = pd.read_parquet(USERS_PATH)
    item = ev["item"].to_numpy().astype(np.int32)
    user = ev["user"].to_numpy().astype(np.int32)
    skill = items["skill_idx"].to_numpy()[item].astype(np.int8)
    l1 = users["l1_idx"].to_numpy()[user].astype(np.int8)
    n = ev["n"].to_numpy().astype(np.float64)
    c = ev["c"].to_numpy().astype(np.float64)
    events = Events(
        user=user,
        item=item,
        skill=skill,
        l1=l1,
        ts=ev["ts"].to_numpy().astype(np.int64),
        delta_h=ev["delta_s"].to_numpy().astype(np.float64) / 3600.0,
        n=n,
        e=n - c,
    )
    return Dataset(events=events, items=items, users=users)


def user_bucket(user_id: str) -> int:
    """Deterministic 0..99 bucket from a salted hash of the raw user id."""
    h = hashlib.md5(("oe-split-v1:" + user_id).encode()).hexdigest()
    return int(h[:8], 16) % 100


def split_users(users: pd.DataFrame, test_pct: int = 20, valid_pct: int = 10) -> np.ndarray:
    """Return per-user split labels: 0 = train (global fit), 1 = valid (hyper-param tuning), 2 = test.

    Splitting is by learner, so no event of a test learner ever reaches the global model
    (priors, covariance, item difficulties, forgetting slopes) or hyper-parameter tuning.
    """
    b = np.array([user_bucket(u) for u in users["user_id"].to_numpy()])
    out = np.zeros(len(b), dtype=np.int8)
    out[b < test_pct] = 2
    out[(b >= test_pct) & (b < test_pct + valid_pct)] = 1
    return out
