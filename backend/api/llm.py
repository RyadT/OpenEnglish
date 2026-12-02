"""Optional prose adapter for the local LFM2.5-230M model (mlx_lm.server, OpenAI-compatible).

The model only rephrases a deterministic, fact-complete template into a friendlier 1-2 sentence
tip. It never sees raw learner data, never decides anything, and its output is rejected (template
used instead) if the server is down, slow, empty, too long, or introduces numbers that are not in
the facts it was given.
"""

from __future__ import annotations

import json
import re
import time

import httpx

from .config import LLM_SAMPLING, LLM_TIMEOUT_S, LLM_URL

SYSTEM_PROMPT = (
    "You help an English teacher who is about to teach a drop-in group class. "
    "Rewrite the draft coaching tip as one or two short, warm, practical sentences addressed to the teacher. "
    "Use only the facts provided. Do not add numbers, names, or claims that are not in the facts. "
    "Reply with the tip only."
)

_NUM = re.compile(r"\d+(?:[.,]\d+)?")


class ProseAdapter:
    def __init__(self, base_url: str = LLM_URL, timeout_s: float = LLM_TIMEOUT_S, transport: httpx.AsyncBaseTransport | None = None):
        self.base_url = base_url.rstrip("/")
        self.transport = transport  # injectable for tests
        self.timeout_s = timeout_s
        self._available: bool | None = None
        self._checked_at = 0.0
        self._model_id: str | None = None
        self.stats = {"calls": 0, "accepted": 0, "rejected": 0, "fallback_unavailable": 0}

    async def available(self, force: bool = False) -> bool:
        if not force and self._available is not None:
            ttl = 30.0 if self._available else 5.0
            if time.time() - self._checked_at < ttl:
                return self._available
        try:
            async with httpx.AsyncClient(timeout=1.5, transport=self.transport) as client:
                r = await client.get(f"{self.base_url}/v1/models")
                r.raise_for_status()
                data = r.json().get("data") or []
                self._model_id = data[0]["id"] if data else None
                self._available = True
        except Exception:
            self._available = False
        self._checked_at = time.time()
        return self._available

    def status(self) -> dict:
        return {"url": self.base_url, "available": self._available, "model": self._model_id, **self.stats}

    @staticmethod
    def _accept(text: str, facts: dict, draft: str, max_words: int) -> str | None:
        text = (text or "").strip().strip('"').strip()
        text = re.sub(r"\s+", " ", text)
        if not text or "<|" in text or len(text.split()) > max_words or len(text.split()) < 4:
            return None
        allowed = set(_NUM.findall(json.dumps(facts) + " " + draft))
        if any(n not in allowed for n in _NUM.findall(text)):
            return None  # hallucinated number guard
        return text

    async def polish(self, facts: dict, draft: str, max_words: int = 45) -> tuple[str, str]:
        """Return (text, source) where source is 'lfm2.5-230m' or 'template'."""
        if not await self.available():
            self.stats["fallback_unavailable"] += 1
            return draft, "template"
        self.stats["calls"] += 1
        payload = {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Facts: {json.dumps(facts, ensure_ascii=False)}\nDraft tip: {draft}"},
            ],
            **LLM_SAMPLING,
        }
        if self._model_id:
            payload["model"] = self._model_id
        try:
            async with httpx.AsyncClient(timeout=self.timeout_s, transport=self.transport) as client:
                r = await client.post(f"{self.base_url}/v1/chat/completions", json=payload)
                r.raise_for_status()
                text = r.json()["choices"][0]["message"]["content"]
        except Exception:
            self.stats["rejected"] += 1
            return draft, "template"
        ok = self._accept(text, facts, draft, max_words)
        if ok is None:
            self.stats["rejected"] += 1
            return draft, "template"
        self.stats["accepted"] += 1
        return ok, "lfm2.5-230m"

    async def polish_many(self, jobs: list[tuple]) -> list[tuple[str, str]]:
        # mlx_lm.server handles one request at a time; run sequentially to keep latency predictable.
        out = []
        for job in jobs:
            if len(job) == 3:
                facts, draft, max_words = job
                out.append(await self.polish(facts, draft, max_words=max_words))
            else:
                facts, draft = job
                out.append(await self.polish(facts, draft))
        return out

