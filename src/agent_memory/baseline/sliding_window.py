"""Baseline 1: a plain sliding window over the last N turns of a user's conversation history.

No embeddings, no extraction, no notion of sessions. Retrieval ignores the query and returns
the whole window, most recent turn first, which is what an agent that simply replays recent
history into its prompt has available.
"""

from __future__ import annotations

from collections import deque
from typing import Any


class SlidingWindowMemory:
    name = "sliding_window"

    def __init__(self, n: int = 20) -> None:
        self.n = n
        self._windows: dict[tuple[str, str], deque[dict[str, Any]]] = {}

    def write(self, tenant_id: str, user_id: str, role: str, text: str, ts: float) -> None:
        self._windows.setdefault((tenant_id, user_id), deque(maxlen=self.n)).append({"role": role, "text": text, "ts": ts})

    def search(self, tenant_id: str, user_id: str, query: str, k: int = 5) -> list[dict[str, Any]]:
        win = self._windows.get((tenant_id, user_id), ())
        return [{"text": t["text"], "ts": t["ts"], "role": t["role"], "score": None} for t in reversed(win)]

    def storage_bytes(self, tenant_id: str | None = None, user_id: str | None = None) -> int:
        return sum(
            len(t["text"].encode())
            for (tid, uid), win in self._windows.items()
            if (tenant_id is None or tid == tenant_id) and (user_id is None or uid == user_id)
            for t in win
        )
